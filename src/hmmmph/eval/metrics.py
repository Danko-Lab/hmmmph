"""Seqlet recall, hit fragmentation, and null-attribution FPR control generators."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from hmmmph.eval.types import FragmentationSummary, SeqletRecallSummary, _overlap_bp
from hmmmph.types import Annotation, AttributionMap, SeqletInterval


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
        m: float(np.median(pm_offsets[m])) if pm_offsets[m] else float("nan") for m in pm_total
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
