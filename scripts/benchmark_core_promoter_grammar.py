"""Core promoter positional & spacing grammar benchmark on K562 PRO-cap: hmmmph vs. Fi-NeMo.

Evaluates motif calls on K562 PRO-cap (``ENCSR220XSM``, profile & count heads)
against two orthogonal biological ground-truth anchors:
  1. Experimental 1-bp stranded PRO-cap 5'-end TSS signal
     (``ENCSR220XSM_K562_{pl,mn}.bigWig``): exact motif-to-TSS signed distance
     distributions, canonical window precision (TATA [-35,-25], Inr [-2,+2],
     YY1 [-2,+8], ETS [-45,-5], NFY [-110,-45], SP1 [-110,-25], NRF1 [-90,-15],
     CREB [-90,-25]), matched-top-N canonical precision, and Venn exclusive-hit
     (``shared`` vs. ``hmmmph_only`` vs. ``finemo_only``) 1-bp stranded metaplots.
  2. Independent GENCODE v49 annotated transcript TSSs
     (``gencode.v49.annotation.gff3.gz``): canonical promoter positioning
     completely independent of PRO-cap sequencing.
  3. Core-promoter pair spacing grammar (``TATA -> Inr`` canonical 25–35 bp
     spacing) and within-motif self-fragmentation / adjacent-duplicate rate.

Example
-------
    uv run python scripts/benchmark_core_promoter_grammar.py \
        --hmmmph-dir /scratch/users/ayhe/encode_grammar_bench/orthogonal_bench/hmmmph_hits \
        --output-dir /scratch/users/ayhe/encode_grammar_bench/orthogonal_bench/results_promoter \
        --workers 8
"""

from __future__ import annotations

import argparse
import bisect
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scripts.benchmark_orthogonal_chipseq import (
    HitRecord,
    IntervalIndex,
    _load_finemo_genomic_hits,
    _load_hmmmph_genomic_hits,
    _load_regions_npz_intervals,
    _partition_hits,
)

from hmmmph.io.annotations import _open_text

# Core promoter motifs on K562 PRO-cap profile head (ENCSR220XSM_profile):
# restricted to bp-positioned core promoter elements (TATA, CA_Inr, TA_Inr, YY1).
# Coordinates are (hit_mid - tss_pos) oriented 5'->3' along transcription strand
# (negative = upstream of TSS, 0 = at TSS, positive = downstream of TSS).
PROFILE_CORE_MOTIFS: list[tuple[str, str, int, int, int, int]] = [
    ("TATA", "pos_pattern_12", -36, -24, -33, -27),
    ("CA_Inr", "pos_pattern_1", -3, 3, -1, 1),
    ("TA_Inr", "pos_pattern_27", -3, 3, -1, 1),
    ("YY1", "pos_pattern_10", -4, 10, -1, 6),
]

COUNT_CORE_MOTIFS: list[tuple[str, str, int, int, int, int]] = [
    ("SP1", "pos_pattern_0", -115, -20, -85, -35),
    ("ETS", "pos_pattern_1", -50, -5, -35, -10),
    ("NFY", "pos_pattern_3", -115, -40, -95, -55),
    ("NRF1", "pos_pattern_4", -100, -10, -75, -25),
    ("CREB", "pos_pattern_6", -100, -20, -80, -35),
    ("YY1", "pos_pattern_9", -4, 10, -1, 6),
]


def _load_gencode_tss(gff3_path: Path) -> dict[tuple[str, str], np.ndarray]:
    """Extract unique sorted annotated TSS positions per ``(chrom, strand)`` from GENCODE GFF3."""
    by_cs: dict[tuple[str, str], set[int]] = defaultdict(set)
    with _open_text(gff3_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 9 or parts[2] != "transcript":
                continue
            attrs = parts[8]
            if (
                "transcript_type=protein_coding" not in attrs
                and "transcript_type=lncRNA" not in attrs
            ):
                continue
            chrom = parts[0]
            strand = parts[6]
            if strand == "+":
                tss = int(parts[3]) - 1  # 0-based
            elif strand == "-":
                tss = int(parts[4]) - 1
            else:
                continue
            by_cs[(chrom, strand)].add(tss)
    return {k: np.array(sorted(v), dtype=np.int64) for k, v in by_cs.items()}


def _extract_procap_windows(
    bw_pl: Path,
    bw_mn: Path,
    hits: list[HitRecord],
    *,
    half_width: int = 120,
    n_jobs: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(same_mat, opp_mat, valid_idx)`` 5'->3' oriented PRO-cap 5'-end signal matrices."""
    width = 2 * half_width + 1
    if not hits:
        empty = np.zeros((0, width), dtype=np.float32)
        return empty, empty, np.zeros(0, dtype=np.int64)

    from figwig import BigWigReader, read_bigwig

    r_pl = BigWigReader(bw_pl)
    r_mn = BigWigReader(bw_mn)
    cs_pl = r_pl.chrom_sizes
    cs_mn = r_mn.chrom_sizes

    valid_idx: list[int] = []
    chroms: list[str] = []
    starts: list[int] = []
    flips: list[bool] = []
    for i, h in enumerate(hits):
        c_pl = cs_pl.get(h.chrom)
        c_mn = cs_mn.get(h.chrom)
        if c_pl is None or c_mn is None:
            continue
        s = h.mid - half_width
        if s < 0 or s + width > min(c_pl, c_mn):
            continue
        valid_idx.append(i)
        chroms.append(h.chrom)
        starts.append(s)
        flips.append(h.strand == "-")

    if not chroms:
        empty = np.zeros((0, width), dtype=np.float32)
        return empty, empty, np.zeros(0, dtype=np.int64)

    pl = np.abs(
        np.nan_to_num(
            np.asarray(
                read_bigwig(r_pl, chroms, starts, width=width, n_jobs=n_jobs, missing=0.0),
                dtype=np.float32,
            ),
            nan=0.0,
        )
    )
    mn = np.abs(
        np.nan_to_num(
            np.asarray(
                read_bigwig(r_mn, chroms, starts, width=width, n_jobs=n_jobs, missing=0.0),
                dtype=np.float32,
            ),
            nan=0.0,
        )
    )
    flip_arr = np.asarray(flips, dtype=np.bool_)
    same = np.where(flip_arr[:, None], mn[:, ::-1], pl)
    opp = np.where(flip_arr[:, None], pl[:, ::-1], mn)
    return same, opp, np.asarray(valid_idx, dtype=np.int64)


def _infer_tx_orientation(
    same_mat: np.ndarray,
    opp_mat: np.ndarray,
    canon_lo: int,
    canon_hi: int,
    half_width: int,
) -> bool:
    """Return True if ``same_mat`` aligns with canonical motif-to-TSS direction.

    Remember: if ``hit_mid - tss_pos`` is in ``[canon_lo, canon_hi]``, then relative to
    ``hit_mid`` (index ``half_width``), the TSS lies at offset ``tss_pos - hit_mid`` in
    ``[-canon_hi, -canon_lo]`` on the transcription strand!
    """
    if same_mat.shape[0] == 0:
        return True
    s_mean = same_mat.mean(axis=0)
    o_mean = opp_mat.mean(axis=0)
    # In same_mat, transcription runs left->right (+offset = downstream of motif).
    # In opp_mat, reverse-strand transcription runs right->left (-offset = downstream of motif).
    w_s_lo = max(0, half_width - canon_hi)
    w_s_hi = min(s_mean.size, half_width - canon_lo + 1)
    w_o_lo = max(0, half_width + canon_lo)
    w_o_hi = min(o_mean.size, half_width + canon_hi + 1)
    score_same = float(np.max(s_mean[w_s_lo:w_s_hi])) if w_s_hi > w_s_lo else 0.0
    score_opp = float(np.max(o_mean[w_o_lo:w_o_hi])) if w_o_hi > w_o_lo else 0.0
    return score_same >= score_opp


def _motif_to_procap_tss_distances(
    tx_mat: np.ndarray,
    *,
    half_width: int,
    min_signal: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rel_motif_pos, peak_signal)`` where ``rel_motif_pos = hit_mid - tss_pos``."""
    if tx_mat.shape[0] == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    peak_idx = np.argmax(tx_mat, axis=1)
    peak_val = tx_mat[np.arange(tx_mat.shape[0]), peak_idx].astype(np.float64)
    # peak_idx = half_width + (tss_pos - hit_mid) => hit_mid - tss_pos = half_width - peak_idx
    rel_motif_pos = half_width - peak_idx
    rel_motif_pos = np.where(peak_val > min_signal, rel_motif_pos, 999999)
    return rel_motif_pos.astype(np.int64), peak_val


def _motif_to_gencode_tss_distances(
    hits: list[HitRecord],
    gencode_tss: dict[tuple[str, str], np.ndarray],
    *,
    same_strand_is_tx: bool,
    max_dist: int = 150,
) -> np.ndarray:
    """Signed ``hit_mid - gencode_tss`` (5'->3' along transcript); ``999999`` if none nearby."""
    out = np.full(len(hits), 999999, dtype=np.int64)
    for i, h in enumerate(hits):
        tx_strand = h.strand if same_strand_is_tx else ("-" if h.strand == "+" else "+")
        arr = gencode_tss.get((h.chrom, tx_strand))
        if arr is None or arr.size == 0:
            continue
        mid = h.mid
        pos = int(np.searchsorted(arr, mid))
        best_d = 999999
        for cand in (pos - 1, pos):
            if 0 <= cand < arr.size:
                raw_d = mid - int(arr[cand])
                signed_d = raw_d if tx_strand == "+" else -raw_d
                if abs(signed_d) <= max_dist and abs(signed_d) < abs(best_d):
                    best_d = signed_d
        out[i] = best_d
    return out


def _self_fragmentation_rate(hits: list[HitRecord], max_gap_bp: int = 5) -> float:
    """Fraction of hits overlapping or within ``max_gap_bp`` of another hit of the same motif."""
    if len(hits) <= 1:
        return 0.0
    by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for h in hits:
        by_chr[h.chrom].append((h.start, h.end))
    n_frag = 0
    for ivs in by_chr.values():
        ivs.sort()
        n = len(ivs)
        flagged = [False] * n
        for i in range(n - 1):
            if ivs[i + 1][0] - ivs[i][1] <= max_gap_bp:
                flagged[i] = True
                flagged[i + 1] = True
        n_frag += sum(flagged)
    return n_frag / len(hits)


def _tata_inr_spacing(
    tata_hits: list[HitRecord],
    inr_hits: list[HitRecord],
    *,
    tata_same_tx: bool,
    inr_same_tx: bool,
    max_spacing: int = 80,
) -> np.ndarray:
    """Compute signed 5'->3' ``center(Inr) - center(TATA)`` spacing on the same tx strand."""
    inr_by_cs: dict[tuple[str, str], list[int]] = defaultdict(list)
    for h in inr_hits:
        tx_s = h.strand if inr_same_tx else ("-" if h.strand == "+" else "+")
        inr_by_cs[(h.chrom, tx_s)].append(h.mid)
    for lst in inr_by_cs.values():
        lst.sort()

    spacings: list[int] = []
    for h in tata_hits:
        tx_s = h.strand if tata_same_tx else ("-" if h.strand == "+" else "+")
        arr = inr_by_cs.get((h.chrom, tx_s))
        if not arr:
            continue
        t_mid = h.mid
        if tx_s == "+":
            lo = bisect.bisect_left(arr, t_mid)
            hi = bisect.bisect_right(arr, t_mid + max_spacing)
            for p in arr[lo:hi]:
                spacings.append(p - t_mid)
        else:
            lo = bisect.bisect_left(arr, t_mid - max_spacing)
            hi = bisect.bisect_right(arr, t_mid)
            for p in arr[lo:hi]:
                spacings.append(t_mid - p)
    return np.asarray(spacings, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hmmmph-dir", type=Path, required=True)
    parser.add_argument(
        "--procap-dir",
        type=Path,
        default=Path("/oak/stanford/groups/akundaje/ayhe/procap-atlas"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--half-width", type=int, default=120)
    parser.add_argument("--venn-tol-bp", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pc = args.procap_dir
    hw = int(args.half_width)

    bw_pl = pc / "data/processed/bigwigs/ENCSR220XSM_K562_pl.bigWig"
    bw_mn = pc / "data/processed/bigwigs/ENCSR220XSM_K562_mn.bigWig"
    gff3 = pc / "data/gencode.v49.annotation.gff3.gz"

    print(f"Loading GENCODE v49 TSSs from {gff3} ...", flush=True)
    gencode_tss = _load_gencode_tss(gff3)
    print(f"  loaded {sum(v.size for v in gencode_tss.values()):,} unique TSSs.", flush=True)

    pos_rows: list[dict[str, object]] = []
    venn_rows: list[dict[str, object]] = []
    spacing_rows: list[dict[str, object]] = []
    profiles: dict[str, np.ndarray] = {}
    dist_bins = np.arange(-hw, hw + 2, dtype=np.int64)  # integer bins [-hw, hw]

    pc_prf = (
        pc / "hitcalls/bpnet/ENCSR220XSM_profile/trimcoords-ENCSR220XSM_profile_trim_coords_min6bp"
    )
    pc_cnt = pc / "hitcalls/bpnet/ENCSR220XSM_count/trimcoords-ENCSR220XSM_count_trim_coords_min6bp"
    head_configs = [
        (
            "profile",
            PROFILE_CORE_MOTIFS,
            args.hmmmph_dir / "procap_profile_genomic.tsv.gz",
            pc_prf / "hits_unique.tsv.gz",
            pc_prf / "hits_filtered.tsv.gz",
            pc / "hitcalls/bpnet/ENCSR220XSM_profile/regions.npz",
        ),
        (
            "count",
            COUNT_CORE_MOTIFS,
            args.hmmmph_dir / "procap_count_genomic.tsv.gz",
            pc_cnt / "hits_unique.tsv.gz",
            pc_cnt / "hits_filtered.tsv.gz",
            pc / "hitcalls/bpnet/ENCSR220XSM_count/regions.npz",
        ),
    ]

    for head, motif_specs, h_path, f_uniq_path, f_filt_path, reg_npz in head_configs:
        print(f"\n=== K562 PRO-cap {head} (ENCSR220XSM) ===", flush=True)
        region_idx = IntervalIndex.from_intervals(
            _load_regions_npz_intervals(reg_npz, crop_width=1000)
        )
        allowed = {spec[1] for spec in motif_specs}
        h_by_m = _load_hmmmph_genomic_hits(h_path, allowed)
        f_uniq_by_m = _load_finemo_genomic_hits(f_uniq_path, allowed)
        f_filt_by_m = _load_finemo_genomic_hits(f_filt_path, allowed)

        tx_orient_map: dict[str, bool] = {}

        for label, pat, c_lo, c_hi, t_lo, t_hi in motif_specs:
            h_hits = [
                h for h in h_by_m.get(pat, []) if region_idx.overlaps_any(h.chrom, h.start, h.end)
            ]
            fu_hits = [
                h
                for h in f_uniq_by_m.get(pat, [])
                if region_idx.overlaps_any(h.chrom, h.start, h.end)
            ]
            ff_hits = [
                h
                for h in f_filt_by_m.get(pat, [])
                if region_idx.overlaps_any(h.chrom, h.start, h.end)
            ]

            # Infer transcription strand orientation once from hmmmph hits
            h_same, h_opp, _ = _extract_procap_windows(
                bw_pl, bw_mn, h_hits, half_width=hw, n_jobs=args.workers
            )
            same_is_tx = _infer_tx_orientation(h_same, h_opp, c_lo, c_hi, hw)
            tx_orient_map[label] = same_is_tx

            def _orient_tx(same_m: np.ndarray, opp_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                if same_is_tx:
                    return same_m, opp_m
                # Flip spatial axis so +offset is still 5'->3' along transcription strand
                return opp_m[:, ::-1], same_m[:, ::-1]

            matched_n = min(len(h_hits), len(fu_hits))

            method_sets: list[tuple[str, list[HitRecord], str]] = [
                ("hmmmph_all", h_hits, "score_primary"),
                (
                    "hmmmph_post_ge_0.5",
                    [h for h in h_hits if (h.posterior_prob or 0.0) >= 0.5],
                    "posterior_prob",
                ),
                (
                    "hmmmph_occ_ge_0.8",
                    [h for h in h_hits if (h.motif_occupancy or 0.0) >= 0.8],
                    "motif_occupancy",
                ),
                ("finemo_unique", fu_hits, "score_primary"),
                ("finemo_filtered", ff_hits, "score_primary"),
            ]

            for m_name, m_hits, sc_attr in method_sets:
                s_mat, o_mat, v_idx = _extract_procap_windows(
                    bw_pl, bw_mn, m_hits, half_width=hw, n_jobs=args.workers
                )
                tx_mat, anti_mat = _orient_tx(s_mat, o_mat)
                dists, peak_vals = _motif_to_procap_tss_distances(tx_mat, half_width=hw)
                valid_sig = dists != 999999
                in_canon = (dists >= c_lo) & (dists <= c_hi)
                in_tight = (dists >= t_lo) & (dists <= t_hi)

                # Matched-N top calls
                scores = np.fromiter(
                    (
                        float(getattr(m_hits[int(i)], sc_attr))
                        if getattr(m_hits[int(i)], sc_attr) is not None
                        else float("-inf")
                        for i in v_idx
                    ),
                    dtype=np.float64,
                    count=v_idx.size,
                )
                k = min(matched_n, v_idx.size)
                if k > 0:
                    top_k = np.argsort(-scores, kind="mergesort")[:k]
                    canon_at_k = float(np.mean(in_canon[top_k]))
                    tight_at_k = float(np.mean(in_tight[top_k]))
                else:
                    canon_at_k = float("nan")
                    tight_at_k = float("nan")

                # GENCODE v49 TSS positioning
                gc_dists = _motif_to_gencode_tss_distances(
                    m_hits, gencode_tss, same_strand_is_tx=same_is_tx, max_dist=150
                )
                gc_near = gc_dists != 999999
                gc_canon = (gc_dists >= c_lo) & (gc_dists <= c_hi)

                # Self-fragmentation / adjacent duplicate rate
                frag5 = _self_fragmentation_rate(m_hits, max_gap_bp=5)
                frag0 = _self_fragmentation_rate(m_hits, max_gap_bp=0)

                tx_prof = (
                    tx_mat.mean(axis=0) if tx_mat.shape[0] > 0 else np.full(2 * hw + 1, np.nan)
                )
                anti_prof = (
                    anti_mat.mean(axis=0) if anti_mat.shape[0] > 0 else np.full(2 * hw + 1, np.nan)
                )
                flank_sig = float(np.nanmean(np.concatenate([tx_prof[:30], tx_prof[-30:]])))
                peak_sig = float(np.nanmax(tx_prof)) if tx_prof.size else float("nan")
                snr_meta = peak_sig / flank_sig if flank_sig > 0 else float("nan")

                if m_name in ("hmmmph_all", "finemo_unique", "finemo_filtered"):
                    profiles[f"{head}__{label}__{m_name}__procap_tx"] = tx_prof
                    profiles[f"{head}__{label}__{m_name}__procap_anti"] = anti_prof
                    hist_pc, _ = np.histogram(dists[valid_sig], bins=dist_bins)
                    profiles[f"{head}__{label}__{m_name}__dist_hist"] = hist_pc
                    hist_gc, _ = np.histogram(gc_dists[gc_near], bins=dist_bins)
                    profiles[f"{head}__{label}__{m_name}__gencode_hist"] = hist_gc

                pos_rows.append(
                    {
                        "head": head,
                        "motif": label,
                        "pattern": pat,
                        "canon_window": f"[{c_lo},{c_hi}]",
                        "tight_window": f"[{t_lo},{t_hi}]",
                        "method": m_name,
                        "n_hits": len(m_hits),
                        "procap_canon_frac": (
                            float(np.mean(in_canon)) if dists.size else float("nan")
                        ),
                        "procap_tight_frac": (
                            float(np.mean(in_tight)) if dists.size else float("nan")
                        ),
                        "procap_canon_count": int(np.sum(in_canon)),
                        "matched_n": k,
                        "procap_canon_at_matched_n": canon_at_k,
                        "procap_tight_at_matched_n": tight_at_k,
                        "gencode_near_frac": (
                            float(np.mean(gc_near)) if gc_dists.size else float("nan")
                        ),
                        "gencode_canon_frac_all": (
                            float(np.mean(gc_canon)) if gc_dists.size else float("nan")
                        ),
                        "gencode_canon_frac_given_near": (
                            float(np.sum(gc_canon) / np.sum(gc_near))
                            if np.sum(gc_near) > 0
                            else float("nan")
                        ),
                        "metaplot_peak_to_flank": snr_meta,
                        "overlap_frac": frag0,
                        "frag_le_5bp_frac": frag5,
                    }
                )

            # Venn breakdown (hmmmph_all vs finemo_unique)
            shared, h_only, f_only = _partition_hits(h_hits, fu_hits, tol_bp=args.venn_tol_bp)
            for part_name, part_hits in (
                ("shared", shared),
                ("hmmmph_only", h_only),
                ("finemo_only", f_only),
            ):
                s_mat, o_mat, _ = _extract_procap_windows(
                    bw_pl, bw_mn, part_hits, half_width=hw, n_jobs=args.workers
                )
                tx_mat, anti_mat = _orient_tx(s_mat, o_mat)
                dists, _ = _motif_to_procap_tss_distances(tx_mat, half_width=hw)
                in_canon = (dists >= c_lo) & (dists <= c_hi)
                in_tight = (dists >= t_lo) & (dists <= t_hi)
                gc_dists = _motif_to_gencode_tss_distances(
                    part_hits, gencode_tss, same_strand_is_tx=same_is_tx, max_dist=150
                )
                gc_near = gc_dists != 999999
                gc_canon = (gc_dists >= c_lo) & (gc_dists <= c_hi)
                tx_prof = (
                    tx_mat.mean(axis=0) if tx_mat.shape[0] > 0 else np.full(2 * hw + 1, np.nan)
                )
                anti_prof = (
                    anti_mat.mean(axis=0) if anti_mat.shape[0] > 0 else np.full(2 * hw + 1, np.nan)
                )
                profiles[f"{head}__{label}__{part_name}__procap_tx"] = tx_prof
                profiles[f"{head}__{label}__{part_name}__procap_anti"] = anti_prof
                hist_pc, _ = np.histogram(dists[dists != 999999], bins=dist_bins)
                profiles[f"{head}__{label}__{part_name}__dist_hist"] = hist_pc

                flank_sig = float(np.nanmean(np.concatenate([tx_prof[:30], tx_prof[-30:]])))
                peak_sig = float(np.nanmax(tx_prof)) if tx_prof.size else float("nan")
                venn_rows.append(
                    {
                        "head": head,
                        "motif": label,
                        "partition": part_name,
                        "n_hits": len(part_hits),
                        "procap_canon_frac": (
                            float(np.mean(in_canon)) if dists.size else float("nan")
                        ),
                        "procap_tight_frac": (
                            float(np.mean(in_tight)) if dists.size else float("nan")
                        ),
                        "gencode_canon_frac_given_near": (
                            float(np.sum(gc_canon) / np.sum(gc_near))
                            if np.sum(gc_near) > 0
                            else float("nan")
                        ),
                        "metaplot_peak_to_flank": (
                            peak_sig / flank_sig if flank_sig > 0 else float("nan")
                        ),
                    }
                )

            r_h = next(
                r
                for r in pos_rows
                if r["head"] == head and r["motif"] == label and r["method"] == "hmmmph_all"
            )
            r_fu = next(
                r
                for r in pos_rows
                if r["head"] == head and r["motif"] == label and r["method"] == "finemo_unique"
            )
            v_ho = next(
                r
                for r in venn_rows
                if r["head"] == head and r["motif"] == label and r["partition"] == "hmmmph_only"
            )
            v_fo = next(
                r
                for r in venn_rows
                if r["head"] == head and r["motif"] == label and r["partition"] == "finemo_only"
            )
            print(
                f"  {label:5s} {r_h['canon_window']:10s} | hmmmph n={r_h['n_hits']:6d} "
                f"canon={r_h['procap_canon_frac']:.3f} "
                f"gc={r_h['gencode_canon_frac_given_near']:.3f} "
                f"frag5={r_h['frag_le_5bp_frac']:.3f} "
                f"| FiNeMo n={r_fu['n_hits']:6d} canon={r_fu['procap_canon_frac']:.3f} "
                f"(@N={r_fu['procap_canon_at_matched_n']:.3f}) "
                f"gc={r_fu['gencode_canon_frac_given_near']:.3f} "
                f"frag5={r_fu['frag_le_5bp_frac']:.3f} "
                f"| excl canon: h={v_ho['procap_canon_frac']:.3f}({v_ho['n_hits']}) "
                f"vs f={v_fo['procap_canon_frac']:.3f}({v_fo['n_hits']})",
                flush=True,
            )

        # TATA -> Inr spacing grammar on profile head (CA_Inr, TA_Inr, and combined)
        if head == "profile":
            tata_same = tx_orient_map["TATA"]
            ca_same = tx_orient_map["CA_Inr"]
            ta_same = tx_orient_map["TA_Inr"]
            for m_name, src in (
                ("hmmmph_all", h_by_m),
                ("finemo_unique", f_uniq_by_m),
                ("finemo_filtered", f_filt_by_m),
            ):
                t_hits = [
                    h
                    for h in src.get("pos_pattern_12", [])
                    if region_idx.overlaps_any(h.chrom, h.start, h.end)
                ]
                ca_hits = [
                    h
                    for h in src.get("pos_pattern_1", [])
                    if region_idx.overlaps_any(h.chrom, h.start, h.end)
                ]
                ta_hits = [
                    h
                    for h in src.get("pos_pattern_27", [])
                    if region_idx.overlaps_any(h.chrom, h.start, h.end)
                ]
                sp_ca = _tata_inr_spacing(
                    t_hits, ca_hits, tata_same_tx=tata_same, inr_same_tx=ca_same, max_spacing=80
                )
                sp_ta = _tata_inr_spacing(
                    t_hits, ta_hits, tata_same_tx=tata_same, inr_same_tx=ta_same, max_spacing=80
                )
                sp_all = np.concatenate([sp_ca, sp_ta])
                for pair_label, sp in (
                    ("TATA->CA_Inr", sp_ca),
                    ("TATA->TA_Inr", sp_ta),
                    ("TATA->Inr", sp_all),
                ):
                    in_canon_sp = (sp >= 25) & (sp <= 35)
                    hist_sp, _ = np.histogram(sp, bins=np.arange(0, 82, dtype=np.int64))
                    key_tag = pair_label.replace("->", "_")
                    profiles[f"profile__{key_tag}__{m_name}__spacing_hist"] = hist_sp
                    canon_frac = float(np.mean(in_canon_sp)) if sp.size else float("nan")
                    spacing_rows.append(
                        {
                            "head": head,
                            "pair": pair_label,
                            "method": m_name,
                            "n_pairs_le_80bp": int(sp.size),
                            "n_pairs_canon_25_35bp": int(np.sum(in_canon_sp)),
                            "canon_spacing_frac": canon_frac,
                            "median_spacing_bp": float(np.median(sp)) if sp.size else float("nan"),
                        }
                    )
                    pct = 100.0 * canon_frac if sp.size else 0.0
                    print(
                        f"  {pair_label:12s} [{m_name:15s}]: pairs<=80bp={sp.size:5d}, "
                        f"canon[25,35]={int(np.sum(in_canon_sp)):5d} ({pct:.1f}%)",
                        flush=True,
                    )

    def _write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
        if not rows:
            return
        cols = list(rows[0].keys())
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
            w.writeheader()
            w.writerows(rows)

    _write_tsv(out_dir / "promoter_positioning_summary.tsv", pos_rows)
    _write_tsv(out_dir / "promoter_venn_positioning.tsv", venn_rows)
    _write_tsv(out_dir / "promoter_spacing_and_fragmentation.tsv", spacing_rows)
    np.savez_compressed(out_dir / "promoter_profiles.npz", **profiles)
    print(f"\nSaved outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
