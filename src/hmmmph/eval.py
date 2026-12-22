"""Evaluation and benchmarking metrics for motif instance calling (HMMMPH vs. Fi-NeMo).

Computes metrics beyond aggregate hits/seqlet ratios:
- TFModisco seqlet recall (motif-matched, strand-matched, and any-motif) + localization offset
- Attribution reconstruction R^2 and Pearson correlation (projected CWM and hypothetical)
- Empirical called-hit CWM similarity against TFModisco templates
- Overlapping-hit / self-fragmentation diagnostics
- Length-stratified summaries (short L <= 5, medium 6..10, long > 10)
- Null attribution generators (zero/tiny-noise and shuffled-attribution controls)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from hmmmph.types import (
    Annotation,
    AttributionBatch,
    AttributionMap,
    Motif,
    SeqletInterval,
    unpack_bases_2bit_1d,
)

try:
    import numba as _numba

    _njit_eval = _numba.njit(cache=True, nogil=True)
    _USE_NUMBA_EVAL = True
except ImportError:

    def _njit_eval(fn):
        return fn

    _USE_NUMBA_EVAL = False


def _eval_batch_nonoverlap_scalar(
    attributions: np.ndarray,
    packed_bases: np.ndarray,
    seq_hit_offsets: np.ndarray,
    seq_skip_recon: np.ndarray,
    h_start: np.ndarray,
    h_end: np.ndarray,
    h_motif: np.ndarray,
    h_is_rc: np.ndarray,
    h_alpha: np.ndarray,
    m_lengths: np.ndarray,
    m_proj_fwd: np.ndarray,
    m_proj_rc: np.ndarray,
    m_hyp_fwd: np.ndarray,
    m_hyp_rc: np.ndarray,
    m_np_sq: np.ndarray,
    m_nh_sq: np.ndarray,
    refit_alpha: bool,
    compute_recon: bool,
    compute_cwm: bool,
    sum_proj: np.ndarray,
    sum_hyp: np.ndarray,
    counts: np.ndarray,
    seq_r2_proj: np.ndarray,
    seq_r2_hyp: np.ndarray,
    seq_has_tp: np.ndarray,
    seq_has_th: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Compiled single-pass reconstruction + empirical Hit CWM accumulator."""
    n_seqs = attributions.shape[0]
    N = attributions.shape[2]
    base_buf = np.empty(N, dtype=np.uint8)
    obs_buf = np.empty(N, dtype=np.float64)

    sse_proj = 0.0
    sst_proj = 0.0
    dot_proj = 0.0
    nrm_hat_proj = 0.0
    sse_hyp = 0.0
    sst_hyp = 0.0
    dot_hyp = 0.0
    nrm_hat_hyp = 0.0

    for seq_i in range(n_seqs):
        hs0 = seq_hit_offsets[seq_i]
        hs1 = seq_hit_offsets[seq_i + 1]
        skip_rec = seq_skip_recon[seq_i] != 0
        if hs0 == hs1 and (not compute_recon or skip_rec):
            continue

        unpack_bases_2bit_1d(packed_bases[seq_i], N, base_buf)
        seq_attr = attributions[seq_i]

        t_p = 0.0
        t_h = 0.0
        if compute_recon and not skip_rec:
            for pos in range(N):
                v0 = float(seq_attr[0, pos])
                v1 = float(seq_attr[1, pos])
                v2 = float(seq_attr[2, pos])
                v3 = float(seq_attr[3, pos])
                t_h += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
                b = base_buf[pos]
                if b == 0:
                    ov = v0
                elif b == 1:
                    ov = v1
                elif b == 2:
                    ov = v2
                else:
                    ov = v3
                obs_buf[pos] = ov
                t_p += ov * ov
        else:
            for pos in range(N):
                obs_buf[pos] = float(seq_attr[base_buf[pos], pos])

        if compute_cwm:
            for hi in range(hs0, hs1):
                s = h_start[hi]
                m = h_motif[hi]
                L = m_lengths[m]
                is_rc = h_is_rc[hi] != 0
                counts[m] += 1
                if is_rc:
                    for j in range(L):
                        p = s + (L - 1 - j)
                        b_rc = 3 - base_buf[p]
                        sum_proj[m, b_rc, j] += obs_buf[p]
                        sum_hyp[m, 0, j] += float(seq_attr[3, p])
                        sum_hyp[m, 1, j] += float(seq_attr[2, p])
                        sum_hyp[m, 2, j] += float(seq_attr[1, p])
                        sum_hyp[m, 3, j] += float(seq_attr[0, p])
                else:
                    for j in range(L):
                        p = s + j
                        b = base_buf[p]
                        sum_proj[m, b, j] += obs_buf[p]
                        sum_hyp[m, 0, j] += float(seq_attr[0, p])
                        sum_hyp[m, 1, j] += float(seq_attr[1, p])
                        sum_hyp[m, 2, j] += float(seq_attr[2, p])
                        sum_hyp[m, 3, j] += float(seq_attr[3, p])

        if not compute_recon or skip_rec:
            continue

        sst_proj += t_p
        sst_hyp += t_h
        if hs0 == hs1:
            sse_proj += t_p
            sse_hyp += t_h
            if t_p > 0.0:
                seq_has_tp[seq_i] = 1
                seq_r2_proj[seq_i] = 0.0
            if t_h > 0.0:
                seq_has_th[seq_i] = 1
                seq_r2_hyp[seq_i] = 0.0
            continue

        seq_dot_p = 0.0
        seq_nrm_p = 0.0
        seq_dot_h = 0.0
        seq_nrm_h = 0.0

        for hi in range(hs0, hs1):
            s = h_start[hi]
            m = h_motif[hi]
            L = m_lengths[m]
            is_rc = h_is_rc[hi] != 0
            alpha = h_alpha[hi]

            rhs_p = 0.0
            rhs_h = 0.0
            if is_rc:
                for j in range(L):
                    p = s + j
                    b = base_buf[p]
                    rhs_p += obs_buf[p] * m_proj_rc[m, b, j]
                    rhs_h += (
                        float(seq_attr[0, p]) * m_hyp_rc[m, 0, j]
                        + float(seq_attr[1, p]) * m_hyp_rc[m, 1, j]
                        + float(seq_attr[2, p]) * m_hyp_rc[m, 2, j]
                        + float(seq_attr[3, p]) * m_hyp_rc[m, 3, j]
                    )
            else:
                for j in range(L):
                    p = s + j
                    b = base_buf[p]
                    rhs_p += obs_buf[p] * m_proj_fwd[m, b, j]
                    rhs_h += (
                        float(seq_attr[0, p]) * m_hyp_fwd[m, 0, j]
                        + float(seq_attr[1, p]) * m_hyp_fwd[m, 1, j]
                        + float(seq_attr[2, p]) * m_hyp_fwd[m, 2, j]
                        + float(seq_attr[3, p]) * m_hyp_fwd[m, 3, j]
                    )

            np_sq = m_np_sq[m]
            nh_sq = m_nh_sq[m]
            if refit_alpha:
                cp = rhs_p / (np_sq + 1e-12)
                if cp < 0.0:
                    cp = 0.0
                ch = rhs_h / (nh_sq + 1e-12)
                if ch < 0.0:
                    ch = 0.0
            else:
                cp = alpha
                ch = alpha

            seq_dot_p += cp * rhs_p
            seq_nrm_p += cp * cp * np_sq
            seq_dot_h += ch * rhs_h
            seq_nrm_h += ch * ch * nh_sq

        e_p = t_p - 2.0 * seq_dot_p + seq_nrm_p
        if e_p < 0.0:
            e_p = 0.0
        e_h = t_h - 2.0 * seq_dot_h + seq_nrm_h
        if e_h < 0.0:
            e_h = 0.0

        sse_proj += e_p
        dot_proj += seq_dot_p
        nrm_hat_proj += seq_nrm_p
        if t_p > 0.0:
            seq_has_tp[seq_i] = 1
            seq_r2_proj[seq_i] = 1.0 - e_p / t_p

        sse_hyp += e_h
        dot_hyp += seq_dot_h
        nrm_hat_hyp += seq_nrm_h
        if t_h > 0.0:
            seq_has_th[seq_i] = 1
            seq_r2_hyp[seq_i] = 1.0 - e_h / t_h

    return (
        sse_proj,
        sst_proj,
        dot_proj,
        nrm_hat_proj,
        sse_hyp,
        sst_hyp,
        dot_hyp,
        nrm_hat_hyp,
    )


_eval_batch_nonoverlap_numba = _njit_eval(_eval_batch_nonoverlap_scalar)


def _length_bucket(length: int) -> str:
    if length <= 5:
        return "short"
    if length <= 10:
        return "medium"
    return "long"


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return float("nan")
    return float(np.sum(a * b) / (na * nb))


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel() - float(np.mean(a))
    bf = b.ravel() - float(np.mean(b))
    return _cosine_similarity(af, bf)


def _overlap_bp(s1: int, e1: int, s2: int, e2: int) -> int:
    return max(0, min(e1, e2) - max(s1, s2))


@dataclass(frozen=True)
class PerMotifEval:
    motif_name: str
    length: int
    length_bucket: str
    n_hits: int
    n_seqlets: int
    hits_per_seqlet: float
    seqlet_recall: float
    strand_recall: float
    any_motif_recall: float
    median_center_offset: float
    cwm_cos_proj: float
    cwm_cos_hyp: float
    mean_alpha: float


@dataclass(frozen=True)
class SeqletRecallSummary:
    total_seqlets: int
    matched_motif: int
    matched_strand: int
    matched_any: int
    recall: float
    strand_recall: float
    any_motif_recall: float
    median_center_offset: float
    per_motif_seqlets: dict[str, int]
    per_motif_recall: dict[str, float]
    per_motif_strand_recall: dict[str, float]
    per_motif_any_recall: dict[str, float]
    per_motif_center_offset: dict[str, float]


@dataclass(frozen=True)
class ReconstructionSummary:
    global_r2_proj: float
    median_seq_r2_proj: float
    global_corr_proj: float
    global_r2_hyp: float
    median_seq_r2_hyp: float
    global_corr_hyp: float


@dataclass(frozen=True)
class CWMSimilaritySummary:
    macro_cos_proj: float
    weighted_cos_proj: float
    macro_cos_hyp: float
    weighted_cos_hyp: float
    per_motif_cos_proj: dict[str, float]
    per_motif_cos_hyp: dict[str, float]
    empirical_hit_cwms_proj: dict[str, np.ndarray] | None = None


@dataclass(frozen=True)
class FragmentationSummary:
    total_hits: int
    overlapping_pairs_total: int
    overlapping_pairs_same_motif: int
    frac_hits_overlapping: float
    tight_same_motif_pairs: int


@dataclass(frozen=True)
class BucketSummary:
    n_motifs: int
    n_hits: int
    n_seqlets: int
    hits_per_seqlet: float
    seqlet_recall: float
    strand_recall: float
    weighted_cwm_cos_proj: float
    weighted_cwm_cos_hyp: float


@dataclass(frozen=True)
class EvalReport:
    total_hits: int
    n_sequences: int
    hits_per_seq: float
    hits_per_kb: float
    seqlet_recall: SeqletRecallSummary
    reconstruction: ReconstructionSummary
    cwm_similarity: CWMSimilaritySummary
    fragmentation: FragmentationSummary
    by_length_bucket: dict[str, BucketSummary]
    per_motif: list[PerMotifEval]


def evaluate_seqlet_recall(
    hits_by_seq: dict[str, list[Annotation]],
    seqlets: list[SeqletInterval],
    *,
    min_overlap_frac: float = 0.5,
) -> SeqletRecallSummary:
    """Measure TFModisco seqlet recall and localization accuracy.

    A seqlet ``[s, e)`` is counted as recalled if at least one hit in the same
    sequence overlaps it by at least ``min_overlap_frac * min(seqlet_len, hit_len)``
    base pairs (minimum 1 bp).
    """
    matched_motif = 0
    matched_strand = 0
    matched_any = 0
    all_offsets: list[float] = []

    pm_total: dict[str, int] = defaultdict(int)
    pm_motif: dict[str, int] = defaultdict(int)
    pm_strand: dict[str, int] = defaultdict(int)
    pm_any: dict[str, int] = defaultdict(int)
    pm_offsets: dict[str, list[float]] = defaultdict(list)

    for sq in seqlets:
        pm_total[sq.motif_name] += 1
        seq_hits = hits_by_seq.get(sq.sequence_id, [])
        if not seq_hits:
            continue

        sq_len = sq.end - sq.start
        sq_center = 0.5 * (sq.start + sq.end)
        got_any = False
        got_motif = False
        got_strand = False
        best_offset: float | None = None

        for h in seq_hits:
            ov = _overlap_bp(sq.start, sq.end, h.start, h.end)
            if ov <= 0:
                continue
            min_len = min(sq_len, h.end - h.start)
            req = max(1, int(np.ceil(min_overlap_frac * min_len)))
            if ov < req:
                continue

            got_any = True
            if h.motif_name == sq.motif_name:
                got_motif = True
                offset = abs(0.5 * (h.start + h.end) - sq_center)
                if best_offset is None or offset < best_offset:
                    best_offset = offset
                if h.strand == sq.strand:
                    got_strand = True

        if got_any:
            matched_any += 1
            pm_any[sq.motif_name] += 1
        if got_motif:
            matched_motif += 1
            pm_motif[sq.motif_name] += 1
            if best_offset is not None:
                all_offsets.append(best_offset)
                pm_offsets[sq.motif_name].append(best_offset)
        if got_strand:
            matched_strand += 1
            pm_strand[sq.motif_name] += 1

    total = len(seqlets)
    per_motif_recall = {
        m: pm_motif[m] / cnt if cnt else float("nan") for m, cnt in pm_total.items()
    }
    per_motif_strand = {
        m: pm_strand[m] / cnt if cnt else float("nan") for m, cnt in pm_total.items()
    }
    per_motif_any = {m: pm_any[m] / cnt if cnt else float("nan") for m, cnt in pm_total.items()}
    per_motif_offset = {
        m: float(np.median(pm_offsets[m])) if pm_offsets[m] else float("nan")
        for m in pm_total
    }

    return SeqletRecallSummary(
        total_seqlets=total,
        matched_motif=matched_motif,
        matched_strand=matched_strand,
        matched_any=matched_any,
        recall=matched_motif / total if total else float("nan"),
        strand_recall=matched_strand / total if total else float("nan"),
        any_motif_recall=matched_any / total if total else float("nan"),
        median_center_offset=float(np.median(all_offsets)) if all_offsets else float("nan"),
        per_motif_seqlets=dict(pm_total),
        per_motif_recall=per_motif_recall,
        per_motif_strand_recall=per_motif_strand,
        per_motif_any_recall=per_motif_any,
        per_motif_center_offset=per_motif_offset,
    )


def _oriented_template(motif: Motif, strand: str, projected: bool) -> np.ndarray:
    base = motif.cwm_contrib if projected else motif.mean_hyp_contrib
    if strand == "-":
        return base[::-1, ::-1]
    return base


def _aligned_window_coords(
    hit: Annotation,
    template_len: int,
    seq_len: int,
) -> tuple[int, int] | None:
    """Return ``(start, end)`` of length ``template_len`` centered on *hit*, or None if OOB."""
    hit_len = hit.end - hit.start
    if hit_len == template_len:
        start, end = hit.start, hit.end
    else:
        center = (hit.start + hit.end) // 2
        start = center - template_len // 2
        end = start + template_len
    if start < 0 or end > seq_len:
        return None
    return start, end


def _reconstruct_sequence(
    target: np.ndarray,
    hits: list[Annotation],
    motif_map: dict[str, Motif],
    *,
    projected: bool,
    refit_alpha: bool,
) -> np.ndarray:
    """Reconstruct a (4, N) attribution map from placed motif templates."""
    N = target.shape[1]
    placed: list[tuple[int, int, np.ndarray, float]] = []
    for h in hits:
        motif = motif_map.get(h.motif_name)
        if motif is None:
            continue
        coords = _aligned_window_coords(h, motif.length, N)
        if coords is None:
            continue
        tmpl = _oriented_template(motif, h.strand, projected=projected)
        placed.append((coords[0], coords[1], tmpl, float(h.alpha)))

    recon = np.zeros_like(target, dtype=np.float64)
    if not placed:
        return recon

    if not refit_alpha:
        for s, e, tmpl, alpha in placed:
            recon[:, s:e] += alpha * tmpl
        return recon

    # Solve small M x M linear least-squares Gram system for apples-to-apples R^2
    M = len(placed)
    gram = np.zeros((M, M), dtype=np.float64)
    rhs = np.zeros(M, dtype=np.float64)
    for i, (si, ei, ti, _) in enumerate(placed):
        rhs[i] = float(np.sum(target[:, si:ei] * ti))
        gram[i, i] = float(np.sum(ti * ti)) + 1e-12
        for j in range(i + 1, M):
            sj, ej, tj, _ = placed[j]
            os = max(si, sj)
            oe = min(ei, ej)
            if oe > os:
                dot = float(np.sum(ti[:, os - si : oe - si] * tj[:, os - sj : oe - sj]))
                gram[i, j] = dot
                gram[j, i] = dot
    coeffs = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    coeffs = np.maximum(coeffs, 0.0)
    for (s, e, tmpl, _), c in zip(placed, coeffs):
        recon[:, s:e] += float(c) * tmpl
    return recon


def _iter_eval_sequences(
    attr_maps: list[AttributionMap] | AttributionBatch,
    sequence_ids: list[str] | None,
):
    """Yield ``(seq_id, hyp_4xN, base_idx_N)`` for either a batch or list of maps."""
    if isinstance(attr_maps, AttributionBatch):
        seq_ids = (
            sequence_ids
            if sequence_ids is not None
            else (attr_maps.sequence_ids or [str(i) for i in range(attr_maps.n_sequences)])
        )
        base_buf = np.empty(attr_maps.seq_len, dtype=np.uint8)
        for i, seq_id in enumerate(seq_ids):
            unpack_bases_2bit_1d(attr_maps.packed_bases[i], attr_maps.seq_len, base_buf)
            yield seq_id, attr_maps.attributions[i], base_buf
    else:
        seq_ids = (
            sequence_ids if sequence_ids is not None else [str(i) for i in range(len(attr_maps))]
        )
        for seq_id, am in zip(seq_ids, attr_maps):
            yield seq_id, am.attributions, am.base_indices()


def _evaluate_recon_and_cwms(
    hits_by_seq: dict[str, list[Annotation]],
    attr_maps: list[AttributionMap] | AttributionBatch,
    motifs: list[Motif],
    *,
    sequence_ids: list[str] | None = None,
    refit_alpha: bool = False,
    compute_recon: bool = True,
    compute_cwm: bool = True,
) -> tuple[ReconstructionSummary | None, CWMSimilaritySummary | None]:
    """Single-pass reconstruction R^2 + empirical Hit CWM similarity evaluator.

    Uses a compiled Numba kernel directly over 2-bit packed DNA + ``float32``
    attributions when *attr_maps* is an :class:`AttributionBatch`, falling back
    to the exact Gram-matrix solver whenever hits overlap.
    """
    motif_map = {m.name: m for m in motifs if m.strand == "+"}
    if not motif_map:
        motif_map = {m.name: m for m in motifs}

    # Fast compiled Numba path for AttributionBatch
    if isinstance(attr_maps, AttributionBatch) and _USE_NUMBA_EVAL:
        seq_ids = (
            sequence_ids
            if sequence_ids is not None
            else (attr_maps.sequence_ids or [str(i) for i in range(attr_maps.n_sequences)])
        )
        n_seqs = attr_maps.n_sequences
        N = attr_maps.seq_len
        motif_names = list(motif_map.keys())
        name_to_midx = {name: i for i, name in enumerate(motif_names)}
        M = len(motif_names)
        max_L = max((motif_map[n].length for n in motif_names), default=1)

        m_lengths = np.zeros(M, dtype=np.int64)
        m_proj_fwd = np.zeros((M, 4, max_L), dtype=np.float64)
        m_proj_rc = np.zeros((M, 4, max_L), dtype=np.float64)
        m_hyp_fwd = np.zeros((M, 4, max_L), dtype=np.float64)
        m_hyp_rc = np.zeros((M, 4, max_L), dtype=np.float64)
        m_np_sq = np.zeros(M, dtype=np.float64)
        m_nh_sq = np.zeros(M, dtype=np.float64)
        for i, name in enumerate(motif_names):
            m = motif_map[name]
            L = m.length
            m_lengths[i] = L
            fp = np.asarray(m.cwm_contrib, dtype=np.float64)
            fh = np.asarray(m.mean_hyp_contrib, dtype=np.float64)
            m_proj_fwd[i, :, :L] = fp
            m_proj_rc[i, :, :L] = fp[::-1, ::-1]
            m_hyp_fwd[i, :, :L] = fh
            m_hyp_rc[i, :, :L] = fh[::-1, ::-1]
            m_np_sq[i] = float(np.sum(fp * fp))
            m_nh_sq[i] = float(np.sum(fh * fh))

        # Flatten valid hits into CSR arrays; flag any sequence with overlapping hits
        seq_hit_offsets = np.zeros(n_seqs + 1, dtype=np.int64)
        seq_skip_recon = np.zeros(n_seqs, dtype=np.uint8)
        h_starts: list[int] = []
        h_ends: list[int] = []
        h_motifs: list[int] = []
        h_is_rcs: list[int] = []
        h_alphas: list[float] = []
        overlap_seqs: list[tuple[int, str, list[Annotation]]] = []

        for i, sid in enumerate(seq_ids):
            hits = hits_by_seq.get(sid)
            if hits:
                seq_placed: list[tuple[int, int, int, int, float]] = []
                prev_end = -1
                sorted_ok = True
                for h in hits:
                    mi = name_to_midx.get(h.motif_name)
                    if mi is None:
                        continue
                    L = int(m_lengths[mi])
                    coords = _aligned_window_coords(h, L, N)
                    if coords is None:
                        continue
                    s, e = coords
                    if s < prev_end:
                        sorted_ok = False
                    prev_end = e
                    seq_placed.append((s, e, mi, 1 if h.strand == "-" else 0, float(h.alpha)))
                if seq_placed:
                    if not sorted_ok:
                        sp = sorted(seq_placed, key=lambda x: (x[0], x[1]))
                        if any(sp[k][0] < sp[k - 1][1] for k in range(1, len(sp))):
                            seq_skip_recon[i] = 1
                            overlap_seqs.append((i, sid, hits))
                    for s, e, mi, is_rc, al in seq_placed:
                        h_starts.append(s)
                        h_ends.append(e)
                        h_motifs.append(mi)
                        h_is_rcs.append(is_rc)
                        h_alphas.append(al)
            seq_hit_offsets[i + 1] = len(h_starts)

        sum_proj_arr = np.zeros((M, 4, max_L), dtype=np.float64)
        sum_hyp_arr = np.zeros((M, 4, max_L), dtype=np.float64)
        counts_arr = np.zeros(M, dtype=np.int64)
        seq_r2_proj_arr = np.zeros(n_seqs, dtype=np.float64)
        seq_r2_hyp_arr = np.zeros(n_seqs, dtype=np.float64)
        seq_has_tp = np.zeros(n_seqs, dtype=np.uint8)
        seq_has_th = np.zeros(n_seqs, dtype=np.uint8)

        (
            sse_proj,
            sst_proj,
            dot_proj,
            nrm_hat_proj,
            sse_hyp,
            sst_hyp,
            dot_hyp,
            nrm_hat_hyp,
        ) = _eval_batch_nonoverlap_numba(
            attr_maps.attributions,
            attr_maps.packed_bases,
            seq_hit_offsets,
            seq_skip_recon,
            np.asarray(h_starts, dtype=np.int64),
            np.asarray(h_ends, dtype=np.int64),
            np.asarray(h_motifs, dtype=np.int64),
            np.asarray(h_is_rcs, dtype=np.uint8),
            np.asarray(h_alphas, dtype=np.float64),
            m_lengths,
            m_proj_fwd,
            m_proj_rc,
            m_hyp_fwd,
            m_hyp_rc,
            m_np_sq,
            m_nh_sq,
            refit_alpha,
            compute_recon,
            compute_cwm,
            sum_proj_arr,
            sum_hyp_arr,
            counts_arr,
            seq_r2_proj_arr,
            seq_r2_hyp_arr,
            seq_has_tp,
            seq_has_th,
        )

        # Handle any overlapping-hit sequences with exact Gram solver
        if compute_recon and overlap_seqs:
            pos_idx = np.arange(N, dtype=np.intp)
            base_buf = np.empty(N, dtype=np.uint8)
            for i, _, hits in overlap_seqs:
                unpack_bases_2bit_1d(attr_maps.packed_bases[i], N, base_buf)
                hyp_f64 = attr_maps.attributions[i].astype(np.float64, copy=False)
                proj = np.zeros_like(hyp_f64)
                proj[base_buf, pos_idx] = hyp_f64[base_buf, pos_idx]
                recon_p = _reconstruct_sequence(
                    proj, hits, motif_map, projected=True, refit_alpha=refit_alpha
                )
                recon_h = _reconstruct_sequence(
                    hyp_f64, hits, motif_map, projected=False, refit_alpha=refit_alpha
                )
                t_p = float(np.sum(proj * proj))
                e_p = float(np.sum((proj - recon_p) ** 2))
                sst_proj += t_p
                sse_proj += e_p
                dot_proj += float(np.sum(proj * recon_p))
                nrm_hat_proj += float(np.sum(recon_p * recon_p))
                if t_p > 0.0:
                    seq_has_tp[i] = 1
                    seq_r2_proj_arr[i] = 1.0 - e_p / t_p

                t_h = float(np.sum(hyp_f64 * hyp_f64))
                e_h = float(np.sum((hyp_f64 - recon_h) ** 2))
                sst_hyp += t_h
                sse_hyp += e_h
                dot_hyp += float(np.sum(hyp_f64 * recon_h))
                nrm_hat_hyp += float(np.sum(recon_h * recon_h))
                if t_h > 0.0:
                    seq_has_th[i] = 1
                    seq_r2_hyp_arr[i] = 1.0 - e_h / t_h

        recon_summary: ReconstructionSummary | None = None
        if compute_recon:
            r2_p = 1.0 - sse_proj / sst_proj if sst_proj > 0.0 else float("nan")
            r2_h = 1.0 - sse_hyp / sst_hyp if sst_hyp > 0.0 else float("nan")
            corr_p = (
                dot_proj / np.sqrt(sst_proj * nrm_hat_proj)
                if sst_proj > 0.0 and nrm_hat_proj > 0.0
                else 0.0
            )
            corr_h = (
                dot_hyp / np.sqrt(sst_hyp * nrm_hat_hyp)
                if sst_hyp > 0.0 and nrm_hat_hyp > 0.0
                else 0.0
            )
            valid_p = seq_r2_proj_arr[seq_has_tp != 0]
            valid_h = seq_r2_hyp_arr[seq_has_th != 0]
            recon_summary = ReconstructionSummary(
                global_r2_proj=float(r2_p),
                median_seq_r2_proj=float(np.median(valid_p)) if valid_p.size else float("nan"),
                global_corr_proj=float(corr_p),
                global_r2_hyp=float(r2_h),
                median_seq_r2_hyp=float(np.median(valid_h)) if valid_h.size else float("nan"),
                global_corr_hyp=float(corr_h),
            )

        cwm_summary: CWMSimilaritySummary | None = None
        if compute_cwm:
            per_cos_proj: dict[str, float] = {}
            per_cos_hyp: dict[str, float] = {}
            emp_proj: dict[str, np.ndarray] = {}
            vals_p: list[float] = []
            vals_h: list[float] = []
            w_p_num = 0.0
            w_p_den = 0.0
            w_h_num = 0.0
            w_h_den = 0.0

            for i, name in enumerate(motif_names):
                cnt = int(counts_arr[i])
                if cnt == 0:
                    per_cos_proj[name] = float("nan")
                    per_cos_hyp[name] = float("nan")
                    continue
                L = int(m_lengths[i])
                motif = motif_map[name]
                mean_p = sum_proj_arr[i, :, :L] / cnt
                mean_h = sum_hyp_arr[i, :, :L] / cnt
                emp_proj[name] = mean_p
                cp = _cosine_similarity(mean_p, motif.cwm_contrib)
                ch = _cosine_similarity(mean_h, motif.mean_hyp_contrib)
                per_cos_proj[name] = cp
                per_cos_hyp[name] = ch
                if np.isfinite(cp):
                    vals_p.append(cp)
                    w_p_num += cnt * cp
                    w_p_den += cnt
                if np.isfinite(ch):
                    vals_h.append(ch)
                    w_h_num += cnt * ch
                    w_h_den += cnt

            cwm_summary = CWMSimilaritySummary(
                macro_cos_proj=float(np.mean(vals_p)) if vals_p else float("nan"),
                weighted_cos_proj=w_p_num / w_p_den if w_p_den > 0.0 else float("nan"),
                macro_cos_hyp=float(np.mean(vals_h)) if vals_h else float("nan"),
                weighted_cos_hyp=w_h_num / w_h_den if w_h_den > 0.0 else float("nan"),
                per_motif_cos_proj=per_cos_proj,
                per_motif_cos_hyp=per_cos_hyp,
                empirical_hit_cwms_proj=emp_proj,
            )

        return recon_summary, cwm_summary

    # Pre-cache oriented templates, squared norms, and column index arrays per motif
    motif_cache: dict[
        str,
        tuple[
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
            float,
            np.ndarray,
        ],
    ] = {}
    for name, m in motif_map.items():
        fp = np.ascontiguousarray(m.cwm_contrib, dtype=np.float64)
        rp = np.ascontiguousarray(fp[::-1, ::-1], dtype=np.float64)
        fh = np.ascontiguousarray(m.mean_hyp_contrib, dtype=np.float64)
        rh = np.ascontiguousarray(fh[::-1, ::-1], dtype=np.float64)
        motif_cache[name] = (
            m.length,
            fp,
            rp,
            fh,
            rh,
            float(np.sum(fp * fp)),
            float(np.sum(fh * fh)),
            np.arange(m.length, dtype=np.intp),
        )

    sse_proj = 0.0
    sst_proj = 0.0
    dot_proj = 0.0
    nrm_hat_proj = 0.0
    seq_r2_proj: list[float] = []

    sse_hyp = 0.0
    sst_hyp = 0.0
    dot_hyp = 0.0
    nrm_hat_hyp = 0.0
    seq_r2_hyp: list[float] = []

    sum_proj: dict[str, np.ndarray] = {}
    sum_hyp: dict[str, np.ndarray] = {}
    counts: dict[str, int] = defaultdict(int)
    pos_arange_cache: dict[int, np.ndarray] = {}

    for seq_id, hyp_raw, base_idx in _iter_eval_sequences(attr_maps, sequence_ids):
        hits = hits_by_seq.get(seq_id, [])
        N = int(hyp_raw.shape[1])
        if not hits and not compute_recon:
            continue

        pos_idx = pos_arange_cache.get(N)
        if pos_idx is None:
            pos_idx = np.arange(N, dtype=np.intp)
            pos_arange_cache[N] = pos_idx

        obs = hyp_raw[base_idx, pos_idx].astype(np.float64, copy=False)

        # Resolve placed hits once for both recon and CWM accumulation
        placed: list[tuple[int, int, str, str, float]] = []
        has_overlap = False
        prev_end = -1
        is_sorted = True
        for h in hits:
            entry = motif_cache.get(h.motif_name)
            if entry is None:
                continue
            L = entry[0]
            coords = _aligned_window_coords(h, L, N)
            if coords is None:
                continue
            s, e = coords
            if s < prev_end:
                is_sorted = False
            prev_end = e
            placed.append((s, e, h.motif_name, h.strand, float(h.alpha)))

        if compute_cwm and placed:
            for s, e, mname, strand, _ in placed:
                L, _, _, _, _, _, _, cols_L = motif_cache[mname]
                if mname not in sum_proj:
                    sum_proj[mname] = np.zeros((4, L), dtype=np.float64)
                    sum_hyp[mname] = np.zeros((4, L), dtype=np.float64)
                b_win = base_idx[s:e]
                obs_win = obs[s:e]
                hyp_win = hyp_raw[:, s:e]
                if strand == "-":
                    b_rc = 3 - b_win[::-1]
                    sum_proj[mname][b_rc, cols_L] += obs_win[::-1]
                    sum_hyp[mname] += hyp_win[::-1, ::-1]
                else:
                    sum_proj[mname][b_win, cols_L] += obs_win
                    sum_hyp[mname] += hyp_win
                counts[mname] += 1

        if not compute_recon:
            continue

        t_p = float(np.dot(obs, obs))
        # Cast to float64 slice-wise or via dot for exact float64 norm
        hyp_f64 = hyp_raw.astype(np.float64, copy=False)
        t_h = float(np.sum(hyp_f64 * hyp_f64))
        sst_proj += t_p
        sst_hyp += t_h

        if not placed:
            sse_proj += t_p
            sse_hyp += t_h
            if t_p > 0.0:
                seq_r2_proj.append(0.0)
            if t_h > 0.0:
                seq_r2_hyp.append(0.0)
            continue

        # Detect whether any placed windows overlap
        if not is_sorted:
            placed_sorted = sorted(placed, key=lambda x: (x[0], x[1]))
            has_overlap = any(
                placed_sorted[k][0] < placed_sorted[k - 1][1]
                for k in range(1, len(placed_sorted))
            )
        else:
            has_overlap = False

        if not has_overlap:
            # Exact closed-form reconstruction for non-overlapping placements
            seq_dot_p = 0.0
            seq_nrm_p = 0.0
            seq_dot_h = 0.0
            seq_nrm_h = 0.0
            for s, e, mname, strand, alpha in placed:
                _, fp, rp, fh, rh, np_sq, nh_sq, cols_L = motif_cache[mname]
                tp = rp if strand == "-" else fp
                th = rh if strand == "-" else fh

                rhs_p = float(np.dot(obs[s:e], tp[base_idx[s:e], cols_L]))
                cp = max(0.0, rhs_p / (np_sq + 1e-12)) if refit_alpha else alpha
                seq_dot_p += cp * rhs_p
                seq_nrm_p += cp * cp * np_sq

                rhs_h = float(np.sum(hyp_f64[:, s:e] * th))
                ch = max(0.0, rhs_h / (nh_sq + 1e-12)) if refit_alpha else alpha
                seq_dot_h += ch * rhs_h
                seq_nrm_h += ch * ch * nh_sq

            e_p = max(0.0, t_p - 2.0 * seq_dot_p + seq_nrm_p)
            e_h = max(0.0, t_h - 2.0 * seq_dot_h + seq_nrm_h)
            sse_proj += e_p
            dot_proj += seq_dot_p
            nrm_hat_proj += seq_nrm_p
            if t_p > 0.0:
                seq_r2_proj.append(1.0 - e_p / t_p)

            sse_hyp += e_h
            dot_hyp += seq_dot_h
            nrm_hat_hyp += seq_nrm_h
            if t_h > 0.0:
                seq_r2_hyp.append(1.0 - e_h / t_h)
        else:
            proj = np.zeros_like(hyp_f64)
            proj[base_idx, pos_idx] = obs
            recon_p = _reconstruct_sequence(
                proj, hits, motif_map, projected=True, refit_alpha=refit_alpha
            )
            recon_h = _reconstruct_sequence(
                hyp_f64, hits, motif_map, projected=False, refit_alpha=refit_alpha
            )
            e_p = float(np.sum((proj - recon_p) ** 2))
            sse_proj += e_p
            dot_proj += float(np.sum(proj * recon_p))
            nrm_hat_proj += float(np.sum(recon_p * recon_p))
            if t_p > 0.0:
                seq_r2_proj.append(1.0 - e_p / t_p)

            e_h = float(np.sum((hyp_f64 - recon_h) ** 2))
            sse_hyp += e_h
            dot_hyp += float(np.sum(hyp_f64 * recon_h))
            nrm_hat_hyp += float(np.sum(recon_h * recon_h))
            if t_h > 0.0:
                seq_r2_hyp.append(1.0 - e_h / t_h)

    recon_summary: ReconstructionSummary | None = None
    if compute_recon:
        r2_p = 1.0 - sse_proj / sst_proj if sst_proj > 0.0 else float("nan")
        r2_h = 1.0 - sse_hyp / sst_hyp if sst_hyp > 0.0 else float("nan")
        corr_p = (
            dot_proj / np.sqrt(sst_proj * nrm_hat_proj)
            if sst_proj > 0.0 and nrm_hat_proj > 0.0
            else 0.0
        )
        corr_h = (
            dot_hyp / np.sqrt(sst_hyp * nrm_hat_hyp)
            if sst_hyp > 0.0 and nrm_hat_hyp > 0.0
            else 0.0
        )
        recon_summary = ReconstructionSummary(
            global_r2_proj=float(r2_p),
            median_seq_r2_proj=float(np.median(seq_r2_proj)) if seq_r2_proj else float("nan"),
            global_corr_proj=float(corr_p),
            global_r2_hyp=float(r2_h),
            median_seq_r2_hyp=float(np.median(seq_r2_hyp)) if seq_r2_hyp else float("nan"),
            global_corr_hyp=float(corr_h),
        )

    cwm_summary: CWMSimilaritySummary | None = None
    if compute_cwm:
        per_cos_proj: dict[str, float] = {}
        per_cos_hyp: dict[str, float] = {}
        emp_proj: dict[str, np.ndarray] = {}
        vals_p: list[float] = []
        vals_h: list[float] = []
        w_p_num = 0.0
        w_p_den = 0.0
        w_h_num = 0.0
        w_h_den = 0.0

        for name, motif in motif_map.items():
            cnt = counts.get(name, 0)
            if cnt == 0:
                per_cos_proj[name] = float("nan")
                per_cos_hyp[name] = float("nan")
                continue
            mean_p = sum_proj[name] / cnt
            mean_h = sum_hyp[name] / cnt
            emp_proj[name] = mean_p
            cp = _cosine_similarity(mean_p, motif.cwm_contrib)
            ch = _cosine_similarity(mean_h, motif.mean_hyp_contrib)
            per_cos_proj[name] = cp
            per_cos_hyp[name] = ch
            if np.isfinite(cp):
                vals_p.append(cp)
                w_p_num += cnt * cp
                w_p_den += cnt
            if np.isfinite(ch):
                vals_h.append(ch)
                w_h_num += cnt * ch
                w_h_den += cnt

        cwm_summary = CWMSimilaritySummary(
            macro_cos_proj=float(np.mean(vals_p)) if vals_p else float("nan"),
            weighted_cos_proj=w_p_num / w_p_den if w_p_den > 0.0 else float("nan"),
            macro_cos_hyp=float(np.mean(vals_h)) if vals_h else float("nan"),
            weighted_cos_hyp=w_h_num / w_h_den if w_h_den > 0.0 else float("nan"),
            per_motif_cos_proj=per_cos_proj,
            per_motif_cos_hyp=per_cos_hyp,
            empirical_hit_cwms_proj=emp_proj,
        )

    return recon_summary, cwm_summary


def evaluate_reconstruction(
    hits_by_seq: dict[str, list[Annotation]],
    attr_maps: list[AttributionMap] | AttributionBatch,
    motifs: list[Motif],
    *,
    sequence_ids: list[str] | None = None,
    refit_alpha: bool = False,
) -> ReconstructionSummary:
    """Compute projected and hypothetical attribution reconstruction R^2 and correlation."""
    recon, _ = _evaluate_recon_and_cwms(
        hits_by_seq,
        attr_maps,
        motifs,
        sequence_ids=sequence_ids,
        refit_alpha=refit_alpha,
        compute_recon=True,
        compute_cwm=False,
    )
    assert recon is not None
    return recon


def evaluate_cwm_similarity(
    hits_by_seq: dict[str, list[Annotation]],
    attr_maps: list[AttributionMap] | AttributionBatch,
    motifs: list[Motif],
    *,
    sequence_ids: list[str] | None = None,
) -> CWMSimilaritySummary:
    """Compute cosine similarity between empirical called-hit CWMs and TFModisco templates."""
    _, cwm = _evaluate_recon_and_cwms(
        hits_by_seq,
        attr_maps,
        motifs,
        sequence_ids=sequence_ids,
        compute_recon=False,
        compute_cwm=True,
    )
    assert cwm is not None
    return cwm


def evaluate_fragmentation(
    hits_by_seq: dict[str, list[Annotation]],
    *,
    tight_gap_bp: int = 2,
) -> FragmentationSummary:
    """Measure overlapping-hit pairs and tight same-motif clusters (fragmentation)."""
    total_hits = 0
    ov_total = 0
    ov_same = 0
    tight_same = 0
    overlapping_hit_count = 0

    for hits in hits_by_seq.values():
        n = len(hits)
        total_hits += n
        if n <= 1:
            continue
        sorted_hits = sorted(hits, key=lambda h: (h.start, h.end))
        has_ov = [False] * n
        for i in range(n):
            hi = sorted_hits[i]
            for j in range(i + 1, n):
                hj = sorted_hits[j]
                if hj.start > hi.end + tight_gap_bp:
                    break
                if hj.start < hi.end:
                    ov_total += 1
                    has_ov[i] = True
                    has_ov[j] = True
                    if hi.motif_name == hj.motif_name:
                        ov_same += 1
                if hi.motif_name == hj.motif_name and hj.start <= hi.end + tight_gap_bp:
                    tight_same += 1
        overlapping_hit_count += sum(has_ov)

    return FragmentationSummary(
        total_hits=total_hits,
        overlapping_pairs_total=ov_total,
        overlapping_pairs_same_motif=ov_same,
        frac_hits_overlapping=overlapping_hit_count / total_hits if total_hits else 0.0,
        tight_same_motif_pairs=tight_same,
    )


def make_null_attr_maps(
    attr_maps: list[AttributionMap],
    *,
    mode: str = "zero",
    noise_frac: float = 1e-4,
    seed: int = 0,
) -> list[AttributionMap]:
    """Build null-attribution maps preserving exact DNA sequences for FPR testing.

    Parameters
    ----------
    mode:
        - ``"zero"``: replace attributions with zero-mean tiny noise scaled by
          ``noise_frac * rms`` (or exact zeros when ``noise_frac == 0.0``),
          directly testing for sequence-only FIMO overcalling.
        - ``"shuffled"``: pair each DNA sequence with a randomly selected and
          circularly shifted attribution track from another sequence, preserving
          marginal attribution distributions while breaking sequence-attribution
          alignment.
    """
    if mode not in ("zero", "shuffled"):
        raise ValueError(f"mode must be 'zero' or 'shuffled'; got {mode!r}")
    if not attr_maps:
        return []

    rng = np.random.default_rng(seed)
    if mode == "zero":
        if noise_frac <= 0.0:
            return [
                AttributionMap(
                    sequence=am.sequence,
                    attributions=np.zeros_like(am.attributions, dtype=np.float64),
                )
                for am in attr_maps
            ]
        sq_sum = sum(float((am.attributions**2).sum()) for am in attr_maps)
        n_elem = sum(am.attributions.size for am in attr_maps)
        rms = float(np.sqrt(sq_sum / max(n_elem, 1)))
        scale = rms * noise_frac
        out: list[AttributionMap] = []
        for am in attr_maps:
            noise = rng.standard_normal(am.attributions.shape) * scale
            noise -= noise.mean(axis=0, keepdims=True)
            out.append(AttributionMap(sequence=am.sequence, attributions=noise))
        return out

    # mode == "shuffled"
    n = len(attr_maps)
    perm = rng.permutation(n)
    if n > 1 and np.any(perm == np.arange(n)):
        perm = np.roll(np.arange(n), 1)
    out = []
    for i, am in enumerate(attr_maps):
        donor = attr_maps[int(perm[i])].attributions
        if donor.shape[1] != am.length:
            donor = am.attributions
        shift = int(rng.integers(max(1, am.length // 4), max(2, am.length)))
        shifted = np.roll(donor, shift=shift, axis=1).copy()
        out.append(AttributionMap(sequence=am.sequence, attributions=shifted))
    return out


def evaluate_annotations(
    hits_by_seq: dict[str, list[Annotation]],
    attr_maps: list[AttributionMap] | AttributionBatch,
    motifs: list[Motif],
    seqlets: list[SeqletInterval] | None = None,
    *,
    sequence_ids: list[str] | None = None,
    min_overlap_frac: float = 0.5,
    refit_alpha: bool = False,
) -> EvalReport:
    """Run the full Phase 3 evaluation suite on a set of motif calls."""
    fwd_motifs = [m for m in motifs if m.strand == "+"] or list(motifs)
    if isinstance(attr_maps, AttributionBatch):
        seq_ids = (
            sequence_ids
            if sequence_ids is not None
            else (attr_maps.sequence_ids or [str(i) for i in range(attr_maps.n_sequences)])
        )
        n_seqs = attr_maps.n_sequences
        total_bp = n_seqs * attr_maps.seq_len
    else:
        seq_ids = (
            sequence_ids if sequence_ids is not None else [str(i) for i in range(len(attr_maps))]
        )
        n_seqs = len(attr_maps)
        total_bp = sum(am.length for am in attr_maps)

    # Filter hits to the evaluated sequence IDs
    seq_id_set = set(seq_ids)
    filtered_hits = {sid: hits_by_seq.get(sid, []) for sid in seq_ids}
    total_hits = sum(len(v) for v in filtered_hits.values())

    seqlets_in_scope = (
        [sq for sq in seqlets if sq.sequence_id in seq_id_set] if seqlets is not None else []
    )

    recall = evaluate_seqlet_recall(
        filtered_hits, seqlets_in_scope, min_overlap_frac=min_overlap_frac
    )
    recon, cwm_sim = _evaluate_recon_and_cwms(
        filtered_hits,
        attr_maps,
        fwd_motifs,
        sequence_ids=seq_ids,
        refit_alpha=refit_alpha,
        compute_recon=True,
        compute_cwm=True,
    )
    assert recon is not None and cwm_sim is not None
    frag = evaluate_fragmentation(filtered_hits)

    # Per-motif table + length-bucket summaries
    hits_per_motif: dict[str, list[float]] = defaultdict(list)
    for anns in filtered_hits.values():
        for a in anns:
            hits_per_motif[a.motif_name].append(a.alpha)

    per_motif_rows: list[PerMotifEval] = []
    bucket_acc: dict[str, dict[str, float]] = {
        b: dict(
            n_motifs=0,
            n_hits=0,
            n_seqlets=0,
            rec_num=0.0,
            str_num=0.0,
            cp_num=0.0,
            cp_den=0.0,
            ch_num=0.0,
            ch_den=0.0,
        )
        for b in ("short", "medium", "long")
    }

    for m in fwd_motifs:
        alphas = hits_per_motif.get(m.name, [])
        n_hits = len(alphas)
        n_sq = recall.per_motif_seqlets.get(m.name, 0)
        bkt = _length_bucket(m.length)
        r_val = recall.per_motif_recall.get(m.name, float("nan"))
        sr_val = recall.per_motif_strand_recall.get(m.name, float("nan"))
        ar_val = recall.per_motif_any_recall.get(m.name, float("nan"))
        off_val = recall.per_motif_center_offset.get(m.name, float("nan"))
        cp = cwm_sim.per_motif_cos_proj.get(m.name, float("nan"))
        ch = cwm_sim.per_motif_cos_hyp.get(m.name, float("nan"))
        hs = n_hits / n_sq if n_sq > 0 else (float("inf") if n_hits else 0.0)

        per_motif_rows.append(
            PerMotifEval(
                motif_name=m.name,
                length=m.length,
                length_bucket=bkt,
                n_hits=n_hits,
                n_seqlets=n_sq,
                hits_per_seqlet=hs,
                seqlet_recall=r_val,
                strand_recall=sr_val,
                any_motif_recall=ar_val,
                median_center_offset=off_val,
                cwm_cos_proj=cp,
                cwm_cos_hyp=ch,
                mean_alpha=float(np.mean(alphas)) if alphas else float("nan"),
            )
        )

        acc = bucket_acc[bkt]
        acc["n_motifs"] += 1
        acc["n_hits"] += n_hits
        acc["n_seqlets"] += n_sq
        if n_sq > 0 and np.isfinite(r_val):
            acc["rec_num"] += r_val * n_sq
        if n_sq > 0 and np.isfinite(sr_val):
            acc["str_num"] += sr_val * n_sq
        if n_hits > 0 and np.isfinite(cp):
            acc["cp_num"] += cp * n_hits
            acc["cp_den"] += n_hits
        if n_hits > 0 and np.isfinite(ch):
            acc["ch_num"] += ch * n_hits
            acc["ch_den"] += n_hits

    by_bucket: dict[str, BucketSummary] = {}
    for bkt, acc in bucket_acc.items():
        n_sq = int(acc["n_seqlets"])
        n_h = int(acc["n_hits"])
        by_bucket[bkt] = BucketSummary(
            n_motifs=int(acc["n_motifs"]),
            n_hits=n_h,
            n_seqlets=n_sq,
            hits_per_seqlet=n_h / n_sq if n_sq > 0 else (float("inf") if n_h else 0.0),
            seqlet_recall=acc["rec_num"] / n_sq if n_sq > 0 else float("nan"),
            strand_recall=acc["str_num"] / n_sq if n_sq > 0 else float("nan"),
            weighted_cwm_cos_proj=(
                acc["cp_num"] / acc["cp_den"] if acc["cp_den"] > 0 else float("nan")
            ),
            weighted_cwm_cos_hyp=(
                acc["ch_num"] / acc["ch_den"] if acc["ch_den"] > 0 else float("nan")
            ),
        )

    return EvalReport(
        total_hits=total_hits,
        n_sequences=n_seqs,
        hits_per_seq=total_hits / n_seqs if n_seqs else 0.0,
        hits_per_kb=1000.0 * total_hits / total_bp if total_bp else 0.0,
        seqlet_recall=recall,
        reconstruction=recon,
        cwm_similarity=cwm_sim,
        fragmentation=frag,
        by_length_bucket=by_bucket,
        per_motif=per_motif_rows,
    )
