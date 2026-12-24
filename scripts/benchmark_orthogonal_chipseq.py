"""Orthogonal TF ChIP-seq / 5'-cut footprint benchmark: hmmmph vs. Fi-NeMo.

Evaluates motif instances called on chromatin-accessibility and initiation models
(K562 ATAC-seq ``ENCSR893SUD``, K562 DNase-seq ``ENCSR281PSW``, K562 PRO-cap
``ENCSR220XSM``) against independent ENCODE K562 TF ChIP-seq IDR peaks,
fold-change-over-control signal BigWigs, and 1-bp stranded 5'-cut ChIP-seq
footprints (CTCF ``ENCSR263BFL``, GATA1 ``ENCSR411PLH``).

To ensure fair comparisons across different total hit counts, every ``(assay, TF)``
pair is evaluated by:
  1. All-calls precision (ChIP IDR peak overlap), accessible-ChIP-peak recall, and F1.
  2. Score-ranked hit-level AUPRC and **matched-top-N precision** (comparing all
     ``N_hmmmph`` calls against Fi-NeMo's top ``N_hmmmph`` calls ranked by
     ``hit_coefficient`` and ``hit_correlation``).
  3. Posterior-filtered ``hmmmph`` operating points (``P(hit) >= 0.5``,
     ``P(any) >= 0.8``, ``P(any) >= 0.9``) when posterior columns are present.
  4. Venn / exclusive-hit breakdown (``shared`` vs. ``hmmmph_only`` vs.
     ``finemo_only``, matched within ±5 bp midpoint tolerance): ChIP peak overlap
     rate, ChIP fold-change center/flank enrichment, and full ±250 bp metaplots.
  5. Stranded 1-bp 5'-cut ChIP-seq footprint profiles (±100 bp) for CTCF and GATA1.

Example
-------
    uv run python scripts/benchmark_orthogonal_chipseq.py \
        --chip-manifest $BENCH_DIR/chipseq_k562/manifest.tsv \
        --hmmmph-dir $BENCH_DIR/hmmmph_hits \
        --output-dir $BENCH_DIR/results_chipseq \
        --workers 8
"""

from __future__ import annotations

import argparse
import bisect
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hmmmph.io.annotations import _open_text, normalize_finemo_motif_name

# Canonical K562 TF -> normalized TF-MoDISco motif pattern names per assay.
# Verified against consensus PWMs and MotifCompendium labels.
DEFAULT_ASSAY_TF_PATTERNS: dict[str, dict[str, tuple[str, ...]]] = {
    "k562_atac_counts": {
        "GATA1": ("pos_ENCSR868FGK_ATAC_K562_ENCSR467RSV_counts_pattern_0",),
        "CTCF": ("pos_ENCSR868FGK_ATAC_K562_ENCSR467RSV_counts_pattern_1",),
        "SP1": ("pos_ENCSR868FGK_ATAC_K562_ENCSR467RSV_counts_pattern_2",),
        "JUN": ("pos_ENCSR868FGK_ATAC_K562_ENCSR467RSV_counts_pattern_3",),
        "ELF1": ("pos_ENCSR868FGK_ATAC_K562_ENCSR467RSV_counts_pattern_4",),
        "GABPA": ("pos_ENCSR868FGK_ATAC_K562_ENCSR467RSV_counts_pattern_4",),
        "NFYA": ("pos_ENCSR868FGK_ATAC_K562_ENCSR467RSV_counts_pattern_5",),
        "NRF1": ("pos_ENCSR868FGK_ATAC_K562_ENCSR467RSV_counts_pattern_6",),
        "CREB1": ("pos_ENCSR868FGK_ATAC_K562_ENCSR467RSV_counts_pattern_10",),
        "ZNF143": ("pos_ENCSR868FGK_ATAC_K562_ENCSR467RSV_counts_pattern_12",),
        "YY1": ("pos_ENCSR868FGK_ATAC_K562_ENCSR467RSV_counts_pattern_13",),
    },
    "k562_dnase_counts": {
        "GATA1": ("pos_ENCSR000EOT_DNASE_K562_ENCSR296UHQ_counts_pattern_0",),
        "CTCF": ("pos_ENCSR000EOT_DNASE_K562_ENCSR296UHQ_counts_pattern_1",),
        "SP1": ("pos_ENCSR000EOT_DNASE_K562_ENCSR296UHQ_counts_pattern_2",),
        "JUN": ("pos_ENCSR000EOT_DNASE_K562_ENCSR296UHQ_counts_pattern_3",),
        "ELF1": ("pos_ENCSR000EOT_DNASE_K562_ENCSR296UHQ_counts_pattern_4",),
        "GABPA": ("pos_ENCSR000EOT_DNASE_K562_ENCSR296UHQ_counts_pattern_4",),
        "NFYA": ("pos_ENCSR000EOT_DNASE_K562_ENCSR296UHQ_counts_pattern_6",),
        "NRF1": ("pos_ENCSR000EOT_DNASE_K562_ENCSR296UHQ_counts_pattern_7",),
        "CREB1": ("pos_ENCSR000EOT_DNASE_K562_ENCSR296UHQ_counts_pattern_9",),
        "ZNF143": ("pos_ENCSR000EOT_DNASE_K562_ENCSR296UHQ_counts_pattern_12",),
        "YY1": ("pos_ENCSR000EOT_DNASE_K562_ENCSR296UHQ_counts_pattern_15",),
    },
    "k562_procap_count": {
        "SP1": ("pos_pattern_0",),
        "ELF1": ("pos_pattern_1",),
        "GABPA": ("pos_pattern_1",),
        "GATA1": ("pos_pattern_2",),
        "NFYA": ("pos_pattern_3",),
        "NRF1": ("pos_pattern_4",),
        "JUN": ("pos_pattern_5",),
        "CREB1": ("pos_pattern_6",),
        "CTCF": ("pos_pattern_7",),
        "ZNF143": ("pos_pattern_8",),
        "YY1": ("pos_pattern_9",),
    },
    "k562_procap_profile": {
        "SP1": ("pos_pattern_0",),
        "NFYA": ("pos_pattern_2",),
        "ELF1": ("pos_pattern_3",),
        "GABPA": ("pos_pattern_3",),
        "NRF1": ("pos_pattern_4",),
        "JUN": ("pos_pattern_6",),
        "CREB1": ("pos_pattern_7",),
        "ZNF143": ("pos_pattern_8",),
        "GATA1": ("pos_pattern_9",),
        "YY1": ("pos_pattern_10",),
        "TBP": ("pos_pattern_12",),
        "CTCF": ("pos_pattern_14",),
    },
}


@dataclass(frozen=True)
class HitRecord:
    chrom: str
    start: int
    end: int
    strand: str
    motif_name: str
    score_primary: float
    score_secondary: float
    posterior_prob: float | None = None
    motif_occupancy: float | None = None

    @property
    def mid(self) -> int:
        return (self.start + self.end) // 2


@dataclass
class IntervalIndex:
    """Fast sorted interval lookup per chromosome for overlap and midpoint queries."""

    starts: dict[str, np.ndarray]
    ends: dict[str, np.ndarray]
    prefix_max_end: dict[str, np.ndarray]
    raw_intervals: list[tuple[str, int, int]]

    @classmethod
    def from_intervals(cls, intervals: list[tuple[str, int, int]]) -> IntervalIndex:
        by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for chrom, s, e in intervals:
            if e > s:
                by_chr[chrom].append((int(s), int(e)))
        starts: dict[str, np.ndarray] = {}
        ends: dict[str, np.ndarray] = {}
        pmax: dict[str, np.ndarray] = {}
        for chrom, ivs in by_chr.items():
            ivs.sort()
            st = np.fromiter((x[0] for x in ivs), dtype=np.int64, count=len(ivs))
            en = np.fromiter((x[1] for x in ivs), dtype=np.int64, count=len(ivs))
            starts[chrom] = st
            ends[chrom] = en
            pmax[chrom] = np.maximum.accumulate(en)
        return cls(starts=starts, ends=ends, prefix_max_end=pmax, raw_intervals=intervals)

    def overlaps_any(self, chrom: str, start: int, end: int, pad: int = 0) -> bool:
        st = self.starts.get(chrom)
        if st is None or st.size == 0:
            return False
        q_s = start - pad
        q_e = end + pad
        # Any interval with iv_start < q_e and iv_end > q_s overlaps [q_s, q_e)
        idx = int(np.searchsorted(st, q_e, side="left")) - 1
        if idx < 0:
            return False
        return bool(self.prefix_max_end[chrom][idx] > q_s)

    def overlapping_interval_indices(
        self, chrom: str, start: int, end: int, pad: int = 0
    ) -> list[int]:
        """Return sorted indices of intervals overlapping ``[start-pad, end+pad)``."""
        st = self.starts.get(chrom)
        if st is None or st.size == 0:
            return []
        en = self.ends[chrom]
        pmax = self.prefix_max_end[chrom]
        q_s = start - pad
        q_e = end + pad
        hi = int(np.searchsorted(st, q_e, side="left")) - 1
        if hi < 0 or pmax[hi] <= q_s:
            return []
        out: list[int] = []
        i = hi
        while i >= 0 and pmax[i] > q_s:
            if en[i] > q_s:
                out.append(i)
            i -= 1
        return out


def _load_bed_intervals(
    path: Path, *, region_width: int | None = None
) -> list[tuple[str, int, int]]:
    ivs: list[tuple[str, int, int]] = []
    with _open_text(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith(("#", "track ", "browser ")):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            if len(parts) < 3:
                continue
            chrom = parts[0]
            s, e = int(parts[1]), int(parts[2])
            if region_width is not None:
                center = (s + e) // 2
                if len(parts) >= 10:
                    try:
                        po = int(parts[9])
                        if po >= 0:
                            center = s + po
                    except ValueError:
                        pass
                s = center - region_width // 2
                e = s + region_width
            if e > s:
                ivs.append((chrom, s, e))
    return ivs


def _load_regions_npz_intervals(
    path: Path, *, crop_width: int = 1000
) -> list[tuple[str, int, int]]:
    with np.load(path) as data:
        chroms = [str(c) for c in data["chr"]]
        starts = np.asarray(data["start"], dtype=np.int64)
        ends = np.asarray(data["end"], dtype=np.int64) if "end" in data else starts + 2114
    out: list[tuple[str, int, int]] = []
    for c, s, e in zip(chroms, starts, ends):
        w = int(e - s)
        off = max(0, (w - crop_width) // 2)
        out.append((c, int(s) + off, int(s) + off + crop_width))
    return out


def _load_hmmmph_genomic_hits(path: Path, allowed_motifs: set[str]) -> dict[str, list[HitRecord]]:
    by_motif: dict[str, list[HitRecord]] = defaultdict(list)
    with _open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fields = set(reader.fieldnames or ())
        has_post = "posterior_prob" in fields
        has_occ = "motif_occupancy" in fields
        for row in reader:
            m = row["motif_name"]
            if m not in allowed_motifs:
                continue
            pp_raw = row.get("posterior_prob") if has_post else None
            occ_raw = row.get("motif_occupancy") if has_occ else None
            pp = None if (not pp_raw or pp_raw.lower() == "nan") else float(pp_raw)
            occ = None if (not occ_raw or occ_raw.lower() == "nan") else float(occ_raw)
            by_motif[m].append(
                HitRecord(
                    chrom=row["chr"],
                    start=int(row["start"]),
                    end=int(row["end"]),
                    strand=row["strand"],
                    motif_name=m,
                    score_primary=float(row["alpha"]),
                    score_secondary=float(row["log_score"]),
                    posterior_prob=pp,
                    motif_occupancy=occ,
                )
            )
    return dict(by_motif)


def _load_finemo_genomic_hits(path: Path, allowed_motifs: set[str]) -> dict[str, list[HitRecord]]:
    """Load Fi-NeMo genomic TSV and deduplicate identically by exact genomic coordinates."""
    best: dict[tuple[str, int, int, str, str], HitRecord] = {}
    with _open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fields = set(reader.fieldnames or ())
        p_col = "hit_coefficient" if "hit_coefficient" in fields else "hit_importance"
        s_col = "hit_correlation" if "hit_correlation" in fields else "hit_similarity"
        for row in reader:
            m = normalize_finemo_motif_name(row["motif_name"])
            if m not in allowed_motifs:
                continue
            chrom = row["chr"]
            s = int(row["start"])
            e = int(row["end"])
            strand = row["strand"]
            sc1 = float(row[p_col]) if row.get(p_col) else 0.0
            sc2 = float(row[s_col]) if row.get(s_col) else 0.0
            key = (chrom, s, e, m, strand)
            prev = best.get(key)
            if prev is None or sc1 > prev.score_primary:
                best[key] = HitRecord(
                    chrom=chrom,
                    start=s,
                    end=e,
                    strand=strand,
                    motif_name=m,
                    score_primary=sc1,
                    score_secondary=sc2,
                )
    by_motif: dict[str, list[HitRecord]] = defaultdict(list)
    for h in best.values():
        by_motif[h.motif_name].append(h)
    return dict(by_motif)


def _compute_auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    n_pos = int(np.sum(y_true))
    if n_pos == 0 or y_true.size == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order].astype(np.float64)
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, y_sorted.size + 1, dtype=np.float64)
    prec = tp / ranks
    return float(np.sum(prec * y_sorted) / n_pos)


def _partition_hits(
    h_hits: list[HitRecord],
    f_hits: list[HitRecord],
    *,
    tol_bp: int = 5,
) -> tuple[list[HitRecord], list[HitRecord], list[HitRecord]]:
    """Partition hits into ``(shared, hmmmph_only, finemo_only)`` within ``±tol_bp``."""
    f_mids: dict[str, list[int]] = defaultdict(list)
    for h in f_hits:
        f_mids[h.chrom].append(h.mid)
    for mids in f_mids.values():
        mids.sort()

    h_mids: dict[str, list[int]] = defaultdict(list)
    for h in h_hits:
        h_mids[h.chrom].append(h.mid)
    for mids in h_mids.values():
        mids.sort()

    def _has_near(index: dict[str, list[int]], chrom: str, mid: int) -> bool:
        arr = index.get(chrom)
        if not arr:
            return False
        pos = bisect.bisect_left(arr, mid - tol_bp)
        return pos < len(arr) and arr[pos] <= mid + tol_bp

    shared: list[HitRecord] = []
    h_only: list[HitRecord] = []
    for h in h_hits:
        if _has_near(f_mids, h.chrom, h.mid):
            shared.append(h)
        else:
            h_only.append(h)

    f_only = [h for h in f_hits if not _has_near(h_mids, h.chrom, h.mid)]
    return shared, h_only, f_only


def _extract_unstranded_metaplot(
    bw_path: Path,
    hits: list[HitRecord],
    *,
    half_width: int = 250,
    max_hits: int = 20_000,
    n_jobs: int = 8,
) -> np.ndarray:
    """Compute 5'->3' oriented mean ChIP-seq signal profile of length ``2*half_width + 1``."""
    width = 2 * half_width + 1
    if not hits or not bw_path.exists():
        return np.full(width, np.nan, dtype=np.float64)

    from figwig import BigWigReader, read_bigwig

    reader = BigWigReader(bw_path)
    chrom_sizes = reader.chrom_sizes

    sample = hits
    if len(hits) > max_hits:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(hits), size=max_hits, replace=False)
        sample = [hits[int(i)] for i in np.sort(idx)]

    chroms: list[str] = []
    starts: list[int] = []
    flips: list[bool] = []
    for h in sample:
        clen = chrom_sizes.get(h.chrom)
        if clen is None:
            continue
        s = h.mid - half_width
        if s < 0 or s + width > clen:
            continue
        chroms.append(h.chrom)
        starts.append(s)
        flips.append(h.strand == "-")

    if not chroms:
        return np.full(width, np.nan, dtype=np.float64)

    mat = np.nan_to_num(
        np.asarray(
            read_bigwig(reader, chroms, starts, width=width, n_jobs=n_jobs, missing=0.0),
            dtype=np.float64,
        ),
        nan=0.0,
    )
    flip_arr = np.asarray(flips, dtype=np.bool_)
    if np.any(flip_arr):
        mat[flip_arr] = mat[flip_arr, ::-1]
    return mat.mean(axis=0)


def _extract_stranded_cut_metaplot(
    bw_plus: Path,
    bw_minus: Path,
    hits: list[HitRecord],
    *,
    half_width: int = 100,
    max_hits: int = 20_000,
    n_jobs: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 5'->3' oriented (same_strand, opp_strand) 1-bp ChIP-seq cut footprint profiles."""
    width = 2 * half_width + 1
    if not hits or not bw_plus.exists() or not bw_minus.exists():
        nan_arr = np.full(width, np.nan, dtype=np.float64)
        return nan_arr, nan_arr.copy()

    from figwig import BigWigReader, read_bigwig

    r_pl = BigWigReader(bw_plus)
    r_mn = BigWigReader(bw_minus)
    cs_pl = r_pl.chrom_sizes
    cs_mn = r_mn.chrom_sizes

    sample = hits
    if len(hits) > max_hits:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(hits), size=max_hits, replace=False)
        sample = [hits[int(i)] for i in np.sort(idx)]

    chroms: list[str] = []
    starts: list[int] = []
    flips: list[bool] = []
    for h in sample:
        c_pl = cs_pl.get(h.chrom)
        c_mn = cs_mn.get(h.chrom)
        if c_pl is None or c_mn is None:
            continue
        s = h.mid - half_width
        if s < 0 or s + width > min(c_pl, c_mn):
            continue
        chroms.append(h.chrom)
        starts.append(s)
        flips.append(h.strand == "-")

    if not chroms:
        nan_arr = np.full(width, np.nan, dtype=np.float64)
        return nan_arr, nan_arr.copy()

    pl = np.abs(
        np.nan_to_num(
            np.asarray(
                read_bigwig(r_pl, chroms, starts, width=width, n_jobs=n_jobs, missing=0.0),
                dtype=np.float64,
            ),
            nan=0.0,
        )
    )
    mn = np.abs(
        np.nan_to_num(
            np.asarray(
                read_bigwig(r_mn, chroms, starts, width=width, n_jobs=n_jobs, missing=0.0),
                dtype=np.float64,
            ),
            nan=0.0,
        )
    )
    flip_arr = np.asarray(flips, dtype=np.bool_)
    same = np.where(flip_arr[:, None], mn[:, ::-1], pl)
    opp = np.where(flip_arr[:, None], pl[:, ::-1], mn)
    return same.mean(axis=0), opp.mean(axis=0)


def _eval_method_against_chip(
    hits: list[HitRecord],
    chip_idx: IntervalIndex,
    accessible_chip_count: int,
    *,
    score_attr: str,
    matched_n: int,
    pad_bp: int = 50,
) -> dict[str, float | int]:
    n = len(hits)
    if n == 0:
        return {
            "n_hits": 0,
            "precision": float("nan"),
            "chip_peak_recall": 0.0,
            "f1": 0.0,
            "auprc": float("nan"),
            "matched_n": matched_n,
            "precision_at_matched_n": float("nan"),
            "recall_at_matched_n": 0.0,
        }

    y = np.fromiter(
        (1 if chip_idx.overlaps_any(h.chrom, h.start, h.end, pad=pad_bp) else 0 for h in hits),
        dtype=np.int8,
        count=n,
    )
    scores = np.fromiter(
        (
            float(getattr(h, score_attr)) if getattr(h, score_attr) is not None else float("-inf")
            for h in hits
        ),
        dtype=np.float64,
        count=n,
    )

    # Peak-level recall among assay-accessible ChIP peaks
    covered_peaks: set[tuple[str, int]] = set()
    for h in hits:
        for pi in chip_idx.overlapping_interval_indices(h.chrom, h.start, h.end, pad=pad_bp):
            covered_peaks.add((h.chrom, pi))

    prec = float(np.mean(y))
    rec = len(covered_peaks) / accessible_chip_count if accessible_chip_count > 0 else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec > 0 and not np.isnan(rec)) else 0.0
    auprc = _compute_auprc(y, scores)

    # Top matched_n metrics
    k = min(matched_n, n)
    if k > 0:
        top_idx = np.argsort(-scores, kind="mergesort")[:k]
        prec_k = float(np.mean(y[top_idx]))
        cov_k: set[tuple[str, int]] = set()
        for idx_i in top_idx:
            h = hits[int(idx_i)]
            for pi in chip_idx.overlapping_interval_indices(h.chrom, h.start, h.end, pad=pad_bp):
                cov_k.add((h.chrom, pi))
        rec_k = len(cov_k) / accessible_chip_count if accessible_chip_count > 0 else float("nan")
    else:
        prec_k = float("nan")
        rec_k = 0.0

    return {
        "n_hits": n,
        "precision": prec,
        "chip_peak_recall": rec,
        "f1": f1,
        "auprc": auprc,
        "matched_n": k,
        "precision_at_matched_n": prec_k,
        "recall_at_matched_n": rec_k,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chip-manifest", type=Path, required=True)
    parser.add_argument("--hmmmph-dir", type=Path, required=True)
    parser.add_argument(
        "--encode-bench-dir",
        type=Path,
        default=Path("/scratch/users/ayhe/encode_grammar_bench"),
    )
    parser.add_argument(
        "--procap-dir",
        type=Path,
        default=Path("/oak/stanford/groups/akundaje/ayhe/procap-atlas"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pad-bp", type=int, default=50)
    parser.add_argument("--venn-tol-bp", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load ENCODE K562 ChIP-seq manifest
    chip_manifest: dict[str, dict[str, str]] = {}
    with args.chip_manifest.open() as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            chip_manifest[row["tf"]] = row

    # Preload ChIP-seq IDR peak intervals
    chip_peaks_raw: dict[str, list[tuple[str, int, int]]] = {}
    for tf, info in chip_manifest.items():
        chip_peaks_raw[tf] = _load_bed_intervals(Path(info["peaks_path"]))

    # Optional 1-bp stranded 5'-cut ChIP-seq BigWigs (CTCF ENCSR263BFL, GATA1 ENCSR411PLH)
    stranded_cut_bws: dict[str, tuple[Path, Path]] = {
        "CTCF": (
            args.encode_bench_dir / "k562_ctcf_ENCSR263BFL/signal_plus.bigWig",
            args.encode_bench_dir / "k562_ctcf_ENCSR263BFL/signal_minus.bigWig",
        ),
        "GATA1": (
            args.encode_bench_dir / "k562_gata1_ENCSR411PLH/signal_plus.bigWig",
            args.encode_bench_dir / "k562_gata1_ENCSR411PLH/signal_minus.bigWig",
        ),
    }

    # Define the 4 K562 assay benchmarks
    enc = args.encode_bench_dir
    pc = args.procap_dir
    pc_cnt = pc / "hitcalls/bpnet/ENCSR220XSM_count/trimcoords-ENCSR220XSM_count_trim_coords_min6bp"
    pc_prf = (
        pc / "hitcalls/bpnet/ENCSR220XSM_profile/trimcoords-ENCSR220XSM_profile_trim_coords_min6bp"
    )
    assay_specs = [
        (
            "k562_atac_counts",
            "ENCSR893SUD",
            args.hmmmph_dir / "atac_counts_genomic.tsv.gz",
            (
                enc
                / "k562_atac_ENCSR893SUD/instances/counts/lambda_0.7"
                / "finemo.motif_hits.counts.0.7.ENCSR868FGK.tsv.gz"
            ),
            None,
            lambda: _load_bed_intervals(enc / "k562_atac_ENCSR893SUD/regions.bed.gz"),
        ),
        (
            "k562_dnase_counts",
            "ENCSR281PSW",
            args.hmmmph_dir / "dnase_counts_genomic.tsv.gz",
            (
                enc
                / "k562_dnase_ENCSR281PSW/instances/counts/lambda_0.7"
                / "finemo.motif_hits.counts.0.7.ENCSR000EOT.tsv.gz"
            ),
            None,
            lambda: _load_bed_intervals(enc / "k562_dnase_ENCSR281PSW/regions.bed.gz"),
        ),
        (
            "k562_procap_count",
            "ENCSR220XSM",
            args.hmmmph_dir / "procap_count_genomic.tsv.gz",
            pc_cnt / "hits_unique.tsv.gz",
            pc_cnt / "hits_filtered.tsv.gz",
            lambda: _load_regions_npz_intervals(
                pc / "hitcalls/bpnet/ENCSR220XSM_count/regions.npz", crop_width=1000
            ),
        ),
        (
            "k562_procap_profile",
            "ENCSR220XSM",
            args.hmmmph_dir / "procap_profile_genomic.tsv.gz",
            pc_prf / "hits_unique.tsv.gz",
            pc_prf / "hits_filtered.tsv.gz",
            lambda: _load_regions_npz_intervals(
                pc / "hitcalls/bpnet/ENCSR220XSM_profile/regions.npz", crop_width=1000
            ),
        ),
    ]

    summary_rows: list[dict[str, object]] = []
    venn_rows: list[dict[str, object]] = []
    metaplots: dict[str, np.ndarray] = {}

    for assay_name, assay_enc_id, h_path, f_path, f_filt_path, load_regions_fn in assay_specs:
        if not h_path.exists() or not f_path.exists():
            print(f"[SKIP] {assay_name}: missing {h_path} or {f_path}", flush=True)
            continue

        tf_map = DEFAULT_ASSAY_TF_PATTERNS[assay_name]
        allowed_motifs = {m for pats in tf_map.values() for m in pats}
        print(f"\n=== {assay_name} ({assay_enc_id}) ===", flush=True)

        region_idx = IntervalIndex.from_intervals(load_regions_fn())
        h_by_m = _load_hmmmph_genomic_hits(h_path, allowed_motifs)
        f_by_m = _load_finemo_genomic_hits(f_path, allowed_motifs)
        f_filt_by_m = (
            _load_finemo_genomic_hits(f_filt_path, allowed_motifs)
            if (f_filt_path is not None and f_filt_path.exists())
            else None
        )

        for tf, pats in tf_map.items():
            if tf not in chip_manifest:
                continue
            cinfo = chip_manifest[tf]
            # Restrict ChIP peaks to those overlapping the assay's evaluated windows
            acc_chip = [
                iv
                for iv in chip_peaks_raw[tf]
                if region_idx.overlaps_any(iv[0], iv[1], iv[2], pad=0)
            ]
            chip_idx = IntervalIndex.from_intervals(acc_chip)
            n_acc_chip = len(acc_chip)

            # Restrict hits to evaluated windows (guarantees identical genomic universe)
            h_hits = [
                h
                for p in pats
                for h in h_by_m.get(p, [])
                if region_idx.overlaps_any(h.chrom, h.start, h.end, pad=0)
            ]
            f_hits = [
                h
                for p in pats
                for h in f_by_m.get(p, [])
                if region_idx.overlaps_any(h.chrom, h.start, h.end, pad=0)
            ]
            matched_n = min(len(h_hits), len(f_hits))

            eval_specs: list[tuple[str, list[HitRecord], str]] = [
                ("hmmmph_all", h_hits, "score_primary"),
                ("hmmmph_all_by_post", h_hits, "posterior_prob"),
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
                (
                    "hmmmph_occ_ge_0.9",
                    [h for h in h_hits if (h.motif_occupancy or 0.0) >= 0.9],
                    "motif_occupancy",
                ),
                ("finemo_unique_by_coef", f_hits, "score_primary"),
                ("finemo_unique_by_corr", f_hits, "score_secondary"),
            ]
            if f_filt_by_m is not None:
                ff_hits = [
                    h
                    for p in pats
                    for h in f_filt_by_m.get(p, [])
                    if region_idx.overlaps_any(h.chrom, h.start, h.end, pad=0)
                ]
                eval_specs.append(("finemo_filtered_by_coef", ff_hits, "score_primary"))

            bw_path = Path(cinfo["signal_path"]) if cinfo.get("signal_path") else Path("")
            for m_label, m_hits, sc_attr in eval_specs:
                stats = _eval_method_against_chip(
                    m_hits,
                    chip_idx,
                    n_acc_chip,
                    score_attr=sc_attr,
                    matched_n=matched_n,
                    pad_bp=args.pad_bp,
                )
                row = {
                    "assay": assay_name,
                    "assay_encode_id": assay_enc_id,
                    "tf": tf,
                    "chip_experiment_id": cinfo["experiment_id"],
                    "chip_peaks_encff": cinfo["peaks_encff"],
                    "chip_signal_encff": cinfo["signal_encff"],
                    "n_accessible_chip_peaks": n_acc_chip,
                    "method": m_label,
                    **stats,
                }
                summary_rows.append(row)

            # Venn exclusive-hit breakdown + ChIP-seq FC metaplots
            shared, h_only, f_only = _partition_hits(h_hits, f_hits, tol_bp=args.venn_tol_bp)
            for part_name, part_hits in (
                ("hmmmph_all", h_hits),
                ("finemo_all", f_hits),
                ("shared", shared),
                ("hmmmph_only", h_only),
                ("finemo_only", f_only),
            ):
                n_p = len(part_hits)
                chip_ov = (
                    float(
                        np.mean(
                            [
                                1.0
                                if chip_idx.overlaps_any(h.chrom, h.start, h.end, pad=args.pad_bp)
                                else 0.0
                                for h in part_hits
                            ]
                        )
                    )
                    if n_p > 0
                    else float("nan")
                )
                prof = _extract_unstranded_metaplot(
                    bw_path, part_hits, half_width=250, n_jobs=args.workers
                )
                metaplots[f"{assay_name}__{tf}__{part_name}__fc"] = prof
                center_fc = float(np.nanmean(prof[225:276]))
                flank_fc = float(np.nanmean(np.concatenate([prof[:50], prof[-50:]])))
                enr = (
                    center_fc / flank_fc
                    if (flank_fc > 0 and not np.isnan(flank_fc))
                    else float("nan")
                )

                venn_rows.append(
                    {
                        "assay": assay_name,
                        "tf": tf,
                        "chip_experiment_id": cinfo["experiment_id"],
                        "partition": part_name,
                        "n_hits": n_p,
                        "chip_peak_overlap_frac": chip_ov,
                        "mean_chip_fc_center": center_fc,
                        "mean_chip_fc_flank": flank_fc,
                        "chip_fc_enrichment": enr,
                    }
                )

                # Stranded 1-bp 5'-cut ChIP-seq footprints for CTCF & GATA1
                if tf in stranded_cut_bws:
                    bpl, bmn = stranded_cut_bws[tf]
                    same_p, opp_p = _extract_stranded_cut_metaplot(
                        bpl, bmn, part_hits, half_width=100, n_jobs=args.workers
                    )
                    metaplots[f"{assay_name}__{tf}__{part_name}__cut_same"] = same_p
                    metaplots[f"{assay_name}__{tf}__{part_name}__cut_opp"] = opp_p

            # Concise stdout line per (assay, TF)
            s_h = next(
                r
                for r in summary_rows
                if r["assay"] == assay_name and r["tf"] == tf and r["method"] == "hmmmph_all"
            )
            s_f = next(
                r
                for r in summary_rows
                if r["assay"] == assay_name
                and r["tf"] == tf
                and r["method"] == "finemo_unique_by_coef"
            )
            v_ho = next(
                r
                for r in venn_rows
                if r["assay"] == assay_name and r["tf"] == tf and r["partition"] == "hmmmph_only"
            )
            v_fo = next(
                r
                for r in venn_rows
                if r["assay"] == assay_name and r["tf"] == tf and r["partition"] == "finemo_only"
            )
            print(
                f"  {tf:6s} | hmmmph n={s_h['n_hits']:6d} P={s_h['precision']:.3f} "
                f"R={s_h['chip_peak_recall']:.3f} F1={s_h['f1']:.3f} "
                f"AUPRC={s_h['auprc']:.3f} "
                f"| FiNeMo n={s_f['n_hits']:6d} P={s_f['precision']:.3f} "
                f"P@N={s_f['precision_at_matched_n']:.3f} "
                f"R={s_f['chip_peak_recall']:.3f} F1={s_f['f1']:.3f} "
                f"| excl ChIP%: h={v_ho['chip_peak_overlap_frac']:.3f}({v_ho['n_hits']}) "
                f"vs f={v_fo['chip_peak_overlap_frac']:.3f}({v_fo['n_hits']})",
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

    _write_tsv(out_dir / "chipseq_benchmark_summary.tsv", summary_rows)
    _write_tsv(out_dir / "chipseq_venn_breakdown.tsv", venn_rows)
    np.savez_compressed(out_dir / "chipseq_metaplots.npz", **metaplots)
    print(f"\nSaved outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
