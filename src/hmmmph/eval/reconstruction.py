"""Single-pass compiled attribution reconstruction R^2 and empirical Hit CWM similarity."""

from __future__ import annotations

import numba
import numpy as np

from hmmmph.eval.types import (
    CWMSimilaritySummary,
    ReconstructionSummary,
    _cosine_similarity,
    _resolve_seq_ids,
)
from hmmmph.types import (
    Annotation,
    AttributionBatch,
    AttributionMap,
    Motif,
    pack_bases_2bit,
    unpack_bases_2bit_1d,
)


@numba.njit(cache=True, nogil=True)
def _eval_batch_nonoverlap(
    attributions: np.ndarray,
    packed_bases: np.ndarray,
    seq_lens: np.ndarray,
    seq_hit_offsets: np.ndarray,
    seq_skip_recon: np.ndarray,
    h_start: np.ndarray,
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
    max_N = attributions.shape[2]
    base_buf = np.empty(max_N, dtype=np.uint8)
    obs_buf = np.empty(max_N, dtype=np.float64)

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

        N = seq_lens[seq_i]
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

            mp = m_proj_rc[m] if is_rc else m_proj_fwd[m]
            mh = m_hyp_rc[m] if is_rc else m_hyp_fwd[m]
            rhs_p = 0.0
            rhs_h = 0.0
            for j in range(L):
                p = s + j
                rhs_p += obs_buf[p] * mp[base_buf[p], j]
                rhs_h += (
                    float(seq_attr[0, p]) * mh[0, j]
                    + float(seq_attr[1, p]) * mh[1, j]
                    + float(seq_attr[2, p]) * mh[2, j]
                    + float(seq_attr[3, p]) * mh[3, j]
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
    """Reconstruct a ``(4, N)`` attribution map from placed motif templates."""
    N = target.shape[1]
    placed: list[tuple[int, int, np.ndarray, float]] = []
    for h in hits:
        motif = motif_map.get(h.motif_name)
        if motif is None:
            continue
        coords = _aligned_window_coords(h, motif.length, N)
        if coords is None:
            continue
        base = motif.cwm_contrib if projected else motif.mean_hyp_contrib
        tmpl = base[::-1, ::-1] if h.strand == "-" else base
        placed.append((coords[0], coords[1], tmpl, float(h.alpha)))

    recon = np.zeros_like(target, dtype=np.float64)
    if not placed:
        return recon

    if not refit_alpha:
        for s, e, tmpl, alpha in placed:
            recon[:, s:e] += alpha * tmpl
        return recon

    # Solve small M x M linear least-squares Gram system for overlapping hits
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
    try:
        coeffs = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    except np.linalg.LinAlgError:
        ridge = 1e-6 * max(1.0, float(np.max(np.diag(gram))))
        coeffs = np.linalg.solve(gram + ridge * np.eye(M, dtype=np.float64), rhs)
    coeffs = np.maximum(coeffs, 0.0)
    for (s, e, tmpl, _), c in zip(placed, coeffs):
        recon[:, s:e] += float(c) * tmpl
    return recon


def _as_eval_arrays(
    attr_maps: list[AttributionMap] | AttributionBatch,
    sequence_ids: list[str] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Normalize either an :class:`AttributionBatch` or list of maps to contiguous arrays."""
    seq_ids = _resolve_seq_ids(attr_maps, sequence_ids)
    if isinstance(attr_maps, AttributionBatch):
        seq_lens = np.full(attr_maps.n_sequences, attr_maps.seq_len, dtype=np.int64)
        if attr_maps.is_projected_scalar:
            n_s = attr_maps.n_sequences
            L = attr_maps.seq_len
            attr_4 = np.zeros((n_s, 4, L), dtype=attr_maps.attributions.dtype)
            if n_s > 0 and L > 0:
                bases = attr_maps.base_indices
                rows = np.arange(n_s, dtype=np.int64)[:, None]
                cols = np.arange(L, dtype=np.int64)[None, :]
                attr_4[rows, bases, cols] = attr_maps.attributions
            return attr_4, attr_maps.packed_bases, seq_lens, seq_ids
        return attr_maps.attributions, attr_maps.packed_bases, seq_lens, seq_ids

    n_seqs = len(attr_maps)
    if n_seqs == 0:
        return (
            np.zeros((0, 4, 0), dtype=np.float64),
            np.zeros((0, 0), dtype=np.uint8),
            np.zeros(0, dtype=np.int64),
            seq_ids,
        )

    seq_lens = np.array([am.length for am in attr_maps], dtype=np.int64)
    max_N = int(np.max(seq_lens))
    attributions = np.zeros((n_seqs, 4, max_N), dtype=np.float64)
    bases = np.zeros((n_seqs, max_N), dtype=np.uint8)
    for i, am in enumerate(attr_maps):
        L = am.length
        attributions[i, :, :L] = am.attributions
        bases[i, :L] = am.base_indices()
    return attributions, pack_bases_2bit(bases), seq_lens, seq_ids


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

    Runs the compiled Numba kernel over 2-bit packed DNA + contiguous attribution
    arrays for both :class:`AttributionBatch` and ``list[AttributionMap]`` inputs,
    falling back to the exact Gram-matrix solver on any sequence with overlapping hits.
    """
    motif_map = {m.name: m for m in motifs if m.strand == "+"}
    if not motif_map:
        motif_map = {m.name: m for m in motifs}

    attributions, packed_bases, seq_lens, seq_ids = _as_eval_arrays(attr_maps, sequence_ids)
    n_seqs = attributions.shape[0]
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

    # Flatten valid hits into CSR arrays; flag sequences with overlapping hits
    seq_hit_offsets = np.zeros(n_seqs + 1, dtype=np.int64)
    seq_skip_recon = np.zeros(n_seqs, dtype=np.uint8)
    h_starts: list[int] = []
    h_motifs: list[int] = []
    h_is_rcs: list[int] = []
    h_alphas: list[float] = []
    overlap_seqs: list[tuple[int, list[Annotation]]] = []

    for i, sid in enumerate(seq_ids):
        hits = hits_by_seq.get(sid)
        if hits:
            N_i = int(seq_lens[i])
            seq_placed: list[tuple[int, int, int, int, float]] = []
            prev_end = -1
            sorted_ok = True
            for h in hits:
                mi = name_to_midx.get(h.motif_name)
                if mi is None:
                    continue
                L = int(m_lengths[mi])
                coords = _aligned_window_coords(h, L, N_i)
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
                        overlap_seqs.append((i, hits))
                for s, _e, mi, is_rc, al in seq_placed:
                    h_starts.append(s)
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
    ) = _eval_batch_nonoverlap(
        attributions,
        packed_bases,
        seq_lens,
        seq_hit_offsets,
        seq_skip_recon,
        np.asarray(h_starts, dtype=np.int64),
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

    # Exact Gram-matrix solver for any sequences with overlapping hits
    if compute_recon and overlap_seqs:
        max_N = attributions.shape[2]
        base_buf = np.empty(max_N, dtype=np.uint8)
        for i, hits in overlap_seqs:
            N_i = int(seq_lens[i])
            unpack_bases_2bit_1d(packed_bases[i], N_i, base_buf)
            hyp_f64 = attributions[i, :, :N_i].astype(np.float64, copy=False)
            proj = np.zeros_like(hyp_f64)
            pos_idx = np.arange(N_i, dtype=np.intp)
            proj[base_buf[:N_i], pos_idx] = hyp_f64[base_buf[:N_i], pos_idx]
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
            dot_hyp / np.sqrt(sst_hyp * nrm_hat_hyp) if sst_hyp > 0.0 and nrm_hat_hyp > 0.0 else 0.0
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


def evaluate_reconstruction(
    hits_by_seq: dict[str, list[Annotation]],
    attr_maps: list[AttributionMap] | AttributionBatch,
    motifs: list[Motif],
    *,
    sequence_ids: list[str] | None = None,
    refit_alpha: bool = False,
) -> ReconstructionSummary:
    """Compute attribution reconstruction R^2 and correlation (projected & hypothetical)."""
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
    """Compare empirical average called-hit CWMs against TFModisco templates."""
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
