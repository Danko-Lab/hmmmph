#!/usr/bin/env python3
"""Sweep HMMMPH calibration knobs and profile annotation throughput.

This script is intended for the remote server where attribution maps are stored.
It runs the current production decoder, not the historical decoder-comparison
diagnostic, and writes compact TSVs for deciding which calibration/filtering
direction to explore next.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, TypeVar

import numpy as np
from tqdm import tqdm

from hmmmph.calibration import make_sigma2_calibration_inputs
from hmmmph.emission import VALID_ATTR_MODES, VALID_EMISSION_MODELS, information_content
from hmmmph.io import (
    load_attribution_maps,
    load_motifs,
    load_seqlet_counts,
    load_seqlet_windows,
    trim_motifs_by_contrib_scores,
    write_annotations,
)
from hmmmph.params import (
    HMMParams,
    apply_sigma2_floor,
    estimate_bg_freqs,
    fit_alpha_priors,
    fit_sigma2,
    fit_sigma2_bg,
    fit_student_t_scale,
    make_trans_motif,
    sample_bg_windows,
    sample_projected_bg_windows,
)
from hmmmph.types import Annotation, AttributionMap, Motif, expand_revcomp_motifs
from hmmmph.viterbi import VALID_BACKGROUND_MODELS, ViterbiDecoder

T = TypeVar("T")


@dataclass(frozen=True)
class _SweepDecodeConfig:
    sigma2: np.ndarray
    sigma2_bg: float
    bg_freqs: np.ndarray
    filter_negative_alpha: bool
    seq_weight: float
    pwm_pseudocount: float
    emission_model: str
    attr_mode: str
    background_model: str
    alpha_mu: np.ndarray | None
    alpha_sigma: np.ndarray | None
    student_t_df: float
    hybrid_proj_weight: float
    sigma2_bg_proj: float | None
    sigma2_bg_quiet: float | None
    sigma2_bg_quiet_proj: float | None
    expected_quiet_len: float
    expected_active_len: float


_WORKER_DECODER: ViterbiDecoder | None = None
_WORKER_CONFIG: _SweepDecodeConfig | None = None


def _sample_bg_windows(
    attr_maps: list[AttributionMap],
    max_windows: int = 20_000,
    seed: int = 0,
) -> list[np.ndarray]:
    """Match the CLI's global-random background sampling."""
    return sample_bg_windows(attr_maps, max_windows=max_windows, seed=seed)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _chunks(items: Iterable[T], chunk_size: int) -> list[list[T]]:
    chunk: list[T] = []
    chunks: list[list[T]] = []
    for item in items:
        chunk.append(item)
        if len(chunk) == chunk_size:
            chunks.append(chunk)
            chunk = []
    if chunk:
        chunks.append(chunk)
    return chunks


def _init_decode_worker(
    motifs: list[Motif],
    trans_motif: np.ndarray,
    config: _SweepDecodeConfig,
) -> None:
    """Initialize decode state once per worker process."""
    global _WORKER_DECODER
    global _WORKER_CONFIG

    _WORKER_DECODER = ViterbiDecoder(
        motifs,
        trans_motif,
        bg_freqs=config.bg_freqs,
        pwm_pseudocount=config.pwm_pseudocount,
        background_model=config.background_model,
        expected_quiet_len=config.expected_quiet_len,
        expected_active_len=config.expected_active_len,
    )
    _WORKER_CONFIG = config


def _annotate_one(
    decoder: ViterbiDecoder,
    am: AttributionMap,
    config: _SweepDecodeConfig,
) -> list[Annotation]:
    return decoder.annotate(
        am,
        sigma2=config.sigma2,
        sigma2_bg=config.sigma2_bg,
        bg_freqs=config.bg_freqs,
        filter_negative_alpha=config.filter_negative_alpha,
        min_alpha=0.0,
        seq_weight=config.seq_weight,
        pwm_pseudocount=config.pwm_pseudocount,
        emission_model=config.emission_model,
        attr_mode=config.attr_mode,
        alpha_mu=config.alpha_mu,
        alpha_sigma=config.alpha_sigma,
        student_t_df=config.student_t_df,
        hybrid_proj_weight=config.hybrid_proj_weight,
        sigma2_bg_proj=config.sigma2_bg_proj,
        sigma2_bg_quiet=config.sigma2_bg_quiet,
        sigma2_bg_quiet_proj=config.sigma2_bg_quiet_proj,
    )


def _decode_chunk(
    chunk: list[tuple[str, AttributionMap]],
) -> tuple[list[tuple[str, list[Annotation]]], float]:
    """Decode one chunk and return chunk elapsed seconds."""
    if _WORKER_DECODER is None or _WORKER_CONFIG is None:
        raise RuntimeError("decode worker was not initialized")

    start = time.perf_counter()
    results = [(seq_id, _annotate_one(_WORKER_DECODER, am, _WORKER_CONFIG)) for seq_id, am in chunk]
    elapsed = time.perf_counter() - start
    return results, elapsed


def _decode_chunk_with_decoder(
    chunk: list[tuple[str, AttributionMap]],
    decoder: ViterbiDecoder,
    config: _SweepDecodeConfig,
) -> tuple[list[tuple[str, list[Annotation]]], float]:
    """Decode a chunk in the current process."""
    start = time.perf_counter()
    results = [(seq_id, _annotate_one(decoder, am, config)) for seq_id, am in chunk]
    elapsed = time.perf_counter() - start
    return results, elapsed


@dataclass
class AlphaSummary:
    """Streaming summary for one alpha threshold."""

    total: int = 0
    pos: int = 0
    neg: int = 0
    alpha_sum: float = 0.0
    pos_alpha_sum: float = 0.0
    neg_alpha_sum: float = 0.0
    per_motif: Counter[str] = field(default_factory=Counter)
    per_motif_alpha_sum: defaultdict[str, float] = field(
        default_factory=lambda: defaultdict(float)
    )

    def update(self, anns: Iterable[Annotation], min_alpha: float) -> None:
        for ann in anns:
            if ann.alpha < min_alpha:
                continue

            self.total += 1
            self.alpha_sum += ann.alpha
            self.per_motif[ann.motif_name] += 1
            self.per_motif_alpha_sum[ann.motif_name] += ann.alpha

            if ann.motif_name.startswith("pos_"):
                self.pos += 1
                self.pos_alpha_sum += ann.alpha
            elif ann.motif_name.startswith("neg_"):
                self.neg += 1
                self.neg_alpha_sum += ann.alpha

    @property
    def mean_alpha(self) -> float:
        return self.alpha_sum / self.total if self.total else float("nan")

    @property
    def mean_pos_alpha(self) -> float:
        return self.pos_alpha_sum / self.pos if self.pos else float("nan")

    @property
    def mean_neg_alpha(self) -> float:
        return self.neg_alpha_sum / self.neg if self.neg else float("nan")


def _ratio(num: float, den: float) -> float:
    if den == 0:
        return float("inf") if num else 0.0
    return num / den


def _format_float(value: float) -> str:
    if np.isnan(value):
        return "nan"
    if np.isinf(value):
        return "inf"
    return f"{value:.6g}"


def _length_distribution(lengths: np.ndarray) -> str:
    if lengths.size == 0:
        return "none"
    unique, counts = np.unique(lengths, return_counts=True)
    return ",".join(f"{int(length)}:{int(count)}" for length, count in zip(unique, counts))


def _write_tsv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _make_filter_mask(
    motifs: list[Motif],
    sigma2: np.ndarray,
    mean_ic: np.ndarray,
    informative_cols: np.ndarray,
    min_snr: float,
    min_mean_ic: float,
    min_informative_cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    snr = np.array([m.cwm_sq_norm / (4.0 * m.length * s) for m, s in zip(motifs, sigma2)])
    keep = (
        (snr >= min_snr)
        & (mean_ic >= min_mean_ic)
        & (informative_cols >= min_informative_cols)
    )
    return keep, snr


def _decode_sweep_run(
    *,
    run_id: int,
    attr_maps: list[AttributionMap],
    sequence_ids: list[str],
    motifs: list[Motif],
    trans_motif: np.ndarray,
    config: _SweepDecodeConfig,
    alpha_sweep: list[float],
    workers: int,
    chunk_size: int,
    output_dir: Path,
    write_annotations_for: set[int],
    progress: bool,
) -> tuple[list[AlphaSummary], float, float, int]:
    """Decode all sequences once, then summarize all alpha thresholds."""
    summaries = [AlphaSummary() for _ in alpha_sweep]
    seq_tasks = list(zip(sequence_ids, attr_maps))

    annotation_results: list[tuple[str, list[Annotation]]] = []
    decode_wall_start = time.perf_counter()
    decode_cpu_seconds = 0.0
    n_sequences = 0

    decoder = ViterbiDecoder(
        motifs,
        trans_motif,
        bg_freqs=config.bg_freqs,
        pwm_pseudocount=config.pwm_pseudocount,
        background_model=config.background_model,
        expected_quiet_len=config.expected_quiet_len,
        expected_active_len=config.expected_active_len,
    )
    pool = (
        ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_decode_worker,
            initargs=(motifs, trans_motif, config),
        )
        if workers > 1
        else None
    )
    if pool is not None:
        task_chunks = _chunks(seq_tasks, chunk_size)
        iterator = pool.map(_decode_chunk, task_chunks, chunksize=1)
    else:
        iterator = (
            _decode_chunk_with_decoder(chunk, decoder, config)
            for chunk in _chunks(seq_tasks, chunk_size)
        )

    try:
        progress = tqdm(
            iterator,
            total=len(seq_tasks),
            desc=f"Run {run_id}",
            unit="seq",
            disable=not progress,
        )
        for chunk_results, elapsed in progress:
            n_sequences += len(chunk_results)
            decode_cpu_seconds += elapsed
            for seq_id, anns in chunk_results:
                for summary, min_alpha in zip(summaries, alpha_sweep):
                    summary.update(anns, min_alpha)
                if run_id in write_annotations_for:
                    annotation_results.append((seq_id, anns))
            progress.update(len(chunk_results) - 1)
    finally:
        if pool is not None:
            pool.shutdown()

    decode_wall_seconds = time.perf_counter() - decode_wall_start

    if run_id in write_annotations_for:
        write_annotations(output_dir / f"run_{run_id:04d}.annotations.tsv", annotation_results)

    return summaries, decode_wall_seconds, decode_cpu_seconds, n_sequences


def _parse_float_list(values: list[float]) -> list[float]:
    return sorted(set(float(v) for v in values))


def _parse_int_list(values: list[int]) -> list[int]:
    return sorted(set(int(v) for v in values))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep calibration/filter parameters and profile current HMMMPH decoding.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--motifs", required=True, help="TF-MoDISco HDF5 file.")
    parser.add_argument("--attr", required=True, help="Attribution NPZ file.")
    parser.add_argument("--ohe", required=True, help="One-hot sequence NPZ file.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for TSV outputs.")
    parser.add_argument(
        "--pattern-groups",
        nargs="+",
        default=["pos_patterns", "neg_patterns"],
        help="Motif groups to load from the HDF5 file.",
    )
    parser.add_argument(
        "--indices",
        nargs="+",
        type=int,
        default=None,
        help="Optional subset of sequence indices to sweep.",
    )
    parser.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Use only the first N loaded sequences after --indices selection.",
    )
    parser.add_argument("--workers", type=int, default=1, help="Sequence-level worker count.")
    parser.add_argument(
        "--chunk-size",
        type=_positive_int,
        default=1,
        help=(
            "Number of sequences sent to each worker task when --workers > 1. Larger "
            "chunks reduce multiprocessing overhead while preserving output order."
        ),
    )
    parser.add_argument("--max-bg-windows", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show per-run progress bars.",
    )
    parser.add_argument(
        "--revcomp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include reverse-complement motif states (default: enabled).",
    )
    parser.add_argument(
        "--uniform-bg-freqs",
        action="store_true",
        help="Use uniform 0.25 background base frequencies instead of empirical frequencies.",
    )
    parser.add_argument(
        "--pwm-pseudocount",
        type=float,
        default=1.0,
        help="Dirichlet pseudocount added to motif PWMs.",
    )
    parser.add_argument(
        "--emission-model-sweep",
        nargs="+",
        choices=VALID_EMISSION_MODELS,
        default=["student_t"],
        help="Emission model(s) to sweep.",
    )
    parser.add_argument(
        "--attr-mode-sweep",
        nargs="+",
        choices=VALID_ATTR_MODES,
        default=["hybrid"],
        help="Attribution mode(s) to sweep.",
    )
    parser.add_argument(
        "--background-model-sweep",
        nargs="+",
        choices=VALID_BACKGROUND_MODELS,
        default=["single"],
        help="Background HMM model(s) to sweep.",
    )
    parser.add_argument(
        "--prior-mode-sweep",
        nargs="+",
        choices=("uniform", "seqlet"),
        default=["uniform"],
        help="Transition prior mode(s) to sweep.",
    )
    parser.add_argument("--student-t-df", type=float, default=4.0)
    parser.add_argument("--hybrid-proj-weight", type=float, default=0.5)
    parser.add_argument("--expected-quiet-len", type=float, default=200.0)
    parser.add_argument("--expected-active-len", type=float, default=150.0)
    parser.add_argument(
        "--seq-weight-sweep",
        nargs="+",
        type=float,
        default=[1.0],
        help="Sequence log-probability weight(s) to sweep (0.0 = attribution only).",
    )
    parser.add_argument(
        "--keep-negative-alpha",
        action="store_true",
        help="Keep alpha <= 0 calls before min-alpha sweep summaries.",
    )

    parser.add_argument("--alpha-sweep", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.5])
    parser.add_argument("--expected-gap-sweep", nargs="+", type=float, default=[20.0, 50.0, 100.0])
    parser.add_argument("--sigma2-floor-frac-sweep", nargs="+", type=float, default=[1.0])
    parser.add_argument(
        "--sigma2-cwm-trim-threshold-sweep",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Optional override thresholds for sigma2 calibration cropping. When omitted, "
            "uses the exact same spans as --decode-cwm-trim-threshold-sweep."
        ),
    )
    parser.add_argument(
        "--decode-cwm-trim-threshold-sweep",
        nargs="+",
        type=float,
        default=[0.3],
        help=(
            "Decode-time motif trim thresholds. Spans use contrib_scores when available, "
            "falling back to hypothetical_contribs. Use 0.0 for full stored motif width."
        ),
    )
    parser.add_argument("--min-snr-sweep", nargs="+", type=float, default=[0.05])
    parser.add_argument("--min-mean-ic-sweep", nargs="+", type=float, default=[0.0])
    parser.add_argument("--min-informative-cols-sweep", nargs="+", type=int, default=[0])
    parser.add_argument("--informative-ic-threshold", type=float, default=0.5)

    parser.add_argument(
        "--top-n",
        type=int,
        default=25,
        help="Number of top per-motif offenders to write per run and alpha threshold.",
    )
    parser.add_argument(
        "--target-hits-per-seqlet",
        type=float,
        default=10.0,
        help="Reference ratio used to sort candidate configurations in recommendations.",
    )
    parser.add_argument(
        "--write-annotations-for",
        nargs="+",
        type=int,
        default=[],
        help="Optional run_id values for which raw run annotations should be written.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    alpha_sweep = _parse_float_list(args.alpha_sweep)
    expected_gap_sweep = _parse_float_list(args.expected_gap_sweep)
    floor_sweep = _parse_float_list(args.sigma2_floor_frac_sweep)
    trim_sweep: list[float | None] = (
        [None]
        if args.sigma2_cwm_trim_threshold_sweep is None
        else _parse_float_list(args.sigma2_cwm_trim_threshold_sweep)
    )
    decode_trim_sweep = _parse_float_list(args.decode_cwm_trim_threshold_sweep)
    min_snr_sweep = _parse_float_list(args.min_snr_sweep)
    min_mean_ic_sweep = _parse_float_list(args.min_mean_ic_sweep)
    min_informative_cols_sweep = _parse_int_list(args.min_informative_cols_sweep)
    seq_weight_sweep = _parse_float_list(args.seq_weight_sweep)
    write_annotations_for = set(args.write_annotations_for)

    total_start = time.perf_counter()
    pattern_groups = tuple(args.pattern_groups)
    indices = np.array(args.indices) if args.indices is not None else None

    print("Loading motifs and seqlets...", flush=True)
    load_start = time.perf_counter()
    motifs_all = load_motifs(args.motifs, pattern_groups=pattern_groups)
    windows_all = load_seqlet_windows(args.motifs, motifs=motifs_all, pattern_groups=pattern_groups)
    seqlet_counts_all = load_seqlet_counts(args.motifs, pattern_groups=pattern_groups)
    motif_load_seconds = time.perf_counter() - load_start

    print("Loading attribution maps...", flush=True)
    map_start = time.perf_counter()
    attr_maps = load_attribution_maps(args.attr, args.ohe, indices=indices)
    if args.max_sequences is not None:
        attr_maps = attr_maps[: args.max_sequences]
    sequence_ids = [
        str(int(indices[i])) if indices is not None else str(i)
        for i in range(len(attr_maps))
    ]
    total_bp = sum(am.length for am in attr_maps)
    map_load_seconds = time.perf_counter() - map_start

    print("Sampling background windows...", flush=True)
    bg_start = time.perf_counter()
    bg_windows = _sample_bg_windows(attr_maps, max_windows=args.max_bg_windows, seed=args.seed)
    bg_proj_windows = sample_projected_bg_windows(
        attr_maps, max_windows=args.max_bg_windows, seed=args.seed
    )
    sigma2_bg_raw = fit_sigma2_bg(bg_windows)
    bg_freqs = (
        np.full(4, 0.25, dtype=np.float64)
        if args.uniform_bg_freqs
        else estimate_bg_freqs(attr_maps)
    )
    bg_seconds = time.perf_counter() - bg_start

    summary_rows: list[dict[str, object]] = []
    per_motif_rows: list[dict[str, object]] = []
    recommendation_rows: list[dict[str, object]] = []

    run_id = 0
    for decode_trim_threshold in decode_trim_sweep:
        decode_motifs_all, decode_spans_all, decode_trim_sources_all = (
            trim_motifs_by_contrib_scores(
                args.motifs,
                motifs_all,
                threshold=decode_trim_threshold,
                pattern_groups=pattern_groups,
            )
        )
        n_decode_contrib_all = int(
            sum(
                1
                for source in decode_trim_sources_all.values()
                if source == "contrib_scores"
            )
        )
        n_decode_fallback_all = len(decode_motifs_all) - n_decode_contrib_all
        if decode_trim_threshold > 0.0 and n_decode_fallback_all:
            print(
                "Warning: decoder motif trimming fell back to "
                "hypothetical_contribs for "
                f"{n_decode_fallback_all}/{len(decode_motifs_all)} motif(s) "
                f"at decode_trim={decode_trim_threshold:g}.",
                file=sys.stderr,
                flush=True,
            )

        # Compute IC tracks on trimmed motif cores so short motifs are not
        # diluted by padded TF-MoDISco flanks.
        ic_tracks = [information_content(m.pwm) for m in decode_motifs_all]
        mean_ic_all = np.array([ic.mean() for ic in ic_tracks])
        informative_cols_all = np.array(
            [(ic >= args.informative_ic_threshold).sum() for ic in ic_tracks]
        )

        for trim_threshold in trim_sweep:
            effective_trim = decode_trim_threshold if trim_threshold is None else trim_threshold
            print(
                f"Fitting sigma2 with decode_trim={decode_trim_threshold:g}, "
                f"sigma2_trim={effective_trim:g}...",
                flush=True,
            )
            fit_start = time.perf_counter()
            if trim_threshold is None:
                calib_motifs, calib_windows, calib_spans = make_sigma2_calibration_inputs(
                    motifs_all,
                    windows_all,
                    spans=decode_spans_all,
                )
            else:
                calib_motifs, calib_windows, calib_spans = make_sigma2_calibration_inputs(
                    motifs_all,
                    windows_all,
                    threshold=trim_threshold,
                )
            sigma2_raw = fit_sigma2(calib_motifs, calib_windows)
            fit_seconds = time.perf_counter() - fit_start
            calib_lengths_all = np.array(
                [calib_spans[m.name][1] - calib_spans[m.name][0] for m in motifs_all]
            )
            n_calib_trimmed = int(
                sum(
                    calib_len < motif.length
                    for calib_len, motif in zip(calib_lengths_all, motifs_all)
                )
            )

            for floor_frac in floor_sweep:
                sigma2_bg, sigma2_floored = apply_sigma2_floor(
                    sigma2_raw,
                    sigma2_bg_raw,
                    floor_frac=floor_frac,
                )

                filter_grid = itertools.product(
                    min_snr_sweep,
                    min_mean_ic_sweep,
                    min_informative_cols_sweep,
                )
                for min_snr, min_mean_ic, min_informative_cols in filter_grid:
                    keep_mask, snr_all = _make_filter_mask(
                        decode_motifs_all,
                        sigma2_floored,
                        mean_ic_all,
                        informative_cols_all,
                        min_snr=min_snr,
                        min_mean_ic=min_mean_ic,
                        min_informative_cols=min_informative_cols,
                    )
                    if not keep_mask.any():
                        print(
                            "Skipping filter combination that drops all motifs: "
                            f"min_snr={min_snr:g}, min_mean_ic={min_mean_ic:g}, "
                            f"min_informative_cols={min_informative_cols}",
                            flush=True,
                        )
                        continue

                    motifs_orig_kept = [m for m, keep in zip(motifs_all, keep_mask) if keep]
                    calib_motifs_kept = [m for m, keep in zip(calib_motifs, keep_mask) if keep]
                    decode_motifs_fwd = [
                        m for m, keep in zip(decode_motifs_all, keep_mask) if keep
                    ]
                    sigma2_raw_kept = sigma2_raw[keep_mask]
                    sigma2_fwd = sigma2_floored[keep_mask]
                    mean_ic = mean_ic_all[keep_mask]
                    informative_cols = informative_cols_all[keep_mask]
                    snr = snr_all[keep_mask]
                    calib_lengths = calib_lengths_all[keep_mask]
                    seqlet_counts = {
                        m.name: seqlet_counts_all.get(m.name, 0) for m in decode_motifs_fwd
                    }
                    seqlet_total = sum(seqlet_counts.values())

                    decode_lengths = np.array([m.length for m in decode_motifs_fwd])
                    n_decode_trimmed = int(
                        sum(
                            (decode_spans_all[m.name][1] - decode_spans_all[m.name][0]) < m.length
                            for m in motifs_orig_kept
                        )
                    )
                    n_decode_contrib = int(
                        sum(
                            1
                            for m in decode_motifs_fwd
                            if decode_trim_sources_all[m.name] == "contrib_scores"
                        )
                    )
                    n_decode_fallback = len(decode_motifs_fwd) - n_decode_contrib

                    model_grid = itertools.product(
                        args.emission_model_sweep,
                        args.attr_mode_sweep,
                        args.background_model_sweep,
                        args.prior_mode_sweep,
                        expected_gap_sweep,
                        seq_weight_sweep,
                    )
                    for (
                        emission_model,
                        attr_mode,
                        bg_model,
                        prior_mode,
                        expected_gap,
                        seq_weight,
                    ) in model_grid:
                        alpha_mu = None
                        alpha_sigma = None
                        s2_bg_proj = None
                        s2_bg_quiet = None
                        s2_bg_quiet_proj = None

                        if emission_model == "gaussian":
                            run_sigma2_fwd = sigma2_fwd
                            run_sigma2_bg = sigma2_bg
                            if bg_model == "two_state":
                                s2_bg_quiet = max(min(sigma2_bg_raw, run_sigma2_bg), 1e-12)
                        else:
                            p_mode = "log_normal" if emission_model == "student_t" else "normal"
                            alpha_mu, alpha_sigma = fit_alpha_priors(
                                calib_motifs_kept, calib_windows, mode=p_mode
                            )
                            s2_dof3 = sigma2_raw_kept * (4.0 / 3.0)
                            if emission_model == "student_t":
                                run_sigma2_bg = fit_student_t_scale(
                                    bg_windows, s2_dof3, dof=3.0, floor_frac=0.05
                                )
                                s2_bg_proj = fit_student_t_scale(
                                    bg_proj_windows, sigma2_raw_kept, dof=1.0, floor_frac=0.05
                                )
                                if bg_model == "two_state":
                                    qh = fit_student_t_scale(bg_windows, dof=3.0)
                                    qp = fit_student_t_scale(bg_proj_windows, dof=1.0)
                                    run_sigma2_bg = max(run_sigma2_bg, float(np.median(s2_dof3)))
                                    s2_bg_proj = max(
                                        s2_bg_proj, float(np.median(sigma2_raw_kept))
                                    )
                                    s2_bg_quiet = max(min(qh, run_sigma2_bg), 1e-12)
                                    s2_bg_quiet_proj = max(min(qp, s2_bg_proj), 1e-12)
                            else:
                                run_sigma2_bg = max(
                                    sigma2_bg_raw * (4.0 / 3.0), float(np.median(s2_dof3))
                                )
                                qp = fit_student_t_scale(bg_proj_windows, dof=1.0)
                                s2_bg_proj = max(qp, float(np.median(sigma2_raw_kept)))
                                if bg_model == "two_state":
                                    qh = fit_student_t_scale(bg_windows, dof=3.0)
                                    s2_bg_quiet = max(min(qh, run_sigma2_bg), 1e-12)
                                    s2_bg_quiet_proj = max(min(qp, s2_bg_proj), 1e-12)
                            run_sigma2_fwd = np.full(
                                len(decode_motifs_fwd), run_sigma2_bg, dtype=np.float64
                            )

                        if args.revcomp:
                            decode_motifs = expand_revcomp_motifs(decode_motifs_fwd)
                            sigma2 = np.repeat(run_sigma2_fwd, 2)
                            if alpha_mu is not None and alpha_sigma is not None:
                                alpha_mu = np.repeat(alpha_mu, 2)
                                alpha_sigma = np.repeat(alpha_sigma, 2)
                        else:
                            decode_motifs = decode_motifs_fwd
                            sigma2 = run_sigma2_fwd

                        run_id += 1
                        print(
                            f"Run {run_id}: model={emission_model} attr={attr_mode} "
                            f"bg={bg_model} prior={prior_mode} K={len(decode_motifs)} "
                            f"expected_gap={expected_gap:g} seq_weight={seq_weight:g} "
                            f"revcomp={args.revcomp} sigma2_trim={effective_trim:g} "
                            f"decode_trim={decode_trim_threshold:g}",
                            flush=True,
                        )

                        trans_motif = make_trans_motif(
                            decode_motifs,
                            expected_gap=expected_gap,
                            prior_mode=prior_mode,
                        )
                        params = HMMParams(
                            sigma2=sigma2,
                            sigma2_bg=run_sigma2_bg,
                            trans_motif=trans_motif,
                        )
                        params.validate(K=len(decode_motifs))

                        sweep_config = _SweepDecodeConfig(
                            sigma2=sigma2,
                            sigma2_bg=run_sigma2_bg,
                            bg_freqs=bg_freqs,
                            filter_negative_alpha=not args.keep_negative_alpha,
                            seq_weight=seq_weight,
                            pwm_pseudocount=args.pwm_pseudocount,
                            emission_model=emission_model,
                            attr_mode=attr_mode,
                            background_model=bg_model,
                            alpha_mu=alpha_mu,
                            alpha_sigma=alpha_sigma,
                            student_t_df=args.student_t_df,
                            hybrid_proj_weight=args.hybrid_proj_weight,
                            sigma2_bg_proj=s2_bg_proj,
                            sigma2_bg_quiet=s2_bg_quiet,
                            sigma2_bg_quiet_proj=s2_bg_quiet_proj,
                            expected_quiet_len=args.expected_quiet_len,
                            expected_active_len=args.expected_active_len,
                        )

                        summaries, decode_wall_seconds, decode_cpu_seconds, n_sequences = (
                            _decode_sweep_run(
                                run_id=run_id,
                                attr_maps=attr_maps,
                                sequence_ids=sequence_ids,
                                motifs=decode_motifs,
                                trans_motif=trans_motif,
                                config=sweep_config,
                                alpha_sweep=alpha_sweep,
                                workers=args.workers,
                                chunk_size=args.chunk_size,
                                output_dir=output_dir,
                                write_annotations_for=write_annotations_for,
                                progress=args.progress,
                            )
                        )

                        for min_alpha, summary in zip(alpha_sweep, summaries):
                            hits_per_seqlet = _ratio(summary.total, seqlet_total)
                            row = {
                                "run_id": run_id,
                                "min_alpha": min_alpha,
                                "total_hits": summary.total,
                                "pos_hits": summary.pos,
                                "neg_hits": summary.neg,
                                "seqlet_total": seqlet_total,
                                "hits_per_seqlet": _format_float(hits_per_seqlet),
                                "mean_alpha": _format_float(summary.mean_alpha),
                                "mean_pos_alpha": _format_float(summary.mean_pos_alpha),
                                "mean_neg_alpha": _format_float(summary.mean_neg_alpha),
                                "n_sequences": n_sequences,
                                "total_bp": total_bp,
                                "decode_wall_seconds": _format_float(decode_wall_seconds),
                                "decode_cpu_seconds": _format_float(decode_cpu_seconds),
                                "bp_per_wall_second": _format_float(
                                    total_bp / decode_wall_seconds if decode_wall_seconds else 0.0
                                ),
                                "seqs_per_wall_second": _format_float(
                                    n_sequences / decode_wall_seconds
                                    if decode_wall_seconds
                                    else 0.0
                                ),
                                "K": len(decode_motifs),
                                "motifs_dropped": int((~keep_mask).sum()),
                                "expected_gap": expected_gap,
                                "emission_model": emission_model,
                                "attr_mode": attr_mode,
                                "background_model": bg_model,
                                "prior_mode": prior_mode,
                                "seq_weight": seq_weight,
                                "revcomp": args.revcomp,
                                "sum_pi": _format_float(float(trans_motif.sum())),
                                "sigma2_cwm_trim_threshold": effective_trim,
                                "decode_cwm_trim_threshold": decode_trim_threshold,
                                "decode_trimmed": n_decode_trimmed,
                                "decode_len_min": int(decode_lengths.min()),
                                "decode_len_median": _format_float(
                                    float(np.median(decode_lengths))
                                ),
                                "decode_len_max": int(decode_lengths.max()),
                                "decode_unique_lengths": int(np.unique(decode_lengths).size),
                                "decode_length_distribution": _length_distribution(
                                    decode_lengths
                                ),
                                "decode_trim_contrib_scores": n_decode_contrib,
                                "decode_trim_hyp_fallback": n_decode_fallback,
                                "sigma2_floor_frac": floor_frac,
                                "sigma2_bg_raw": _format_float(sigma2_bg_raw),
                                "sigma2_bg": _format_float(sigma2_bg),
                                "sigma2_min": _format_float(float(sigma2.min())),
                                "sigma2_median": _format_float(float(np.median(sigma2))),
                                "sigma2_max": _format_float(float(sigma2.max())),
                                "snr_min": _format_float(float(snr.min())),
                                "snr_median": _format_float(float(np.median(snr))),
                                "snr_max": _format_float(float(snr.max())),
                                "mean_ic_min": _format_float(float(mean_ic.min())),
                                "mean_ic_median": _format_float(float(np.median(mean_ic))),
                                "informative_cols_min": int(informative_cols.min()),
                                "informative_cols_median": _format_float(
                                    float(np.median(informative_cols))
                                ),
                                "sigma2_calib_trimmed": n_calib_trimmed,
                                "sigma2_calib_len_min": int(calib_lengths.min()),
                                "sigma2_calib_len_median": _format_float(
                                    float(np.median(calib_lengths))
                                ),
                                "sigma2_calib_len_max": int(calib_lengths.max()),
                                "min_snr": min_snr,
                                "min_mean_ic": min_mean_ic,
                                "min_informative_cols": min_informative_cols,
                                "informative_ic_threshold": args.informative_ic_threshold,
                                "motif_load_seconds": _format_float(motif_load_seconds),
                                "map_load_seconds": _format_float(map_load_seconds),
                                "bg_fit_seconds": _format_float(bg_seconds),
                                "sigma2_fit_seconds": _format_float(fit_seconds),
                            }
                            summary_rows.append(row)

                            recommendation_rows.append(
                                {
                                    **row,
                                    "target_distance": abs(
                                        hits_per_seqlet - args.target_hits_per_seqlet
                                    ),
                                }
                            )

                            for rank, (motif_name, hits) in enumerate(
                                summary.per_motif.most_common(args.top_n),
                                start=1,
                            ):
                                seqlets = seqlet_counts.get(motif_name, 0)
                                motif_alpha_sum = summary.per_motif_alpha_sum[motif_name]
                                per_motif_rows.append(
                                    {
                                        "run_id": run_id,
                                        "min_alpha": min_alpha,
                                        "rank": rank,
                                        "motif_name": motif_name,
                                        "hits": hits,
                                        "seqlets": seqlets,
                                        "hits_per_seqlet": _format_float(_ratio(hits, seqlets)),
                                        "mean_alpha": _format_float(motif_alpha_sum / hits),
                                        "expected_gap": expected_gap,
                                        "seq_weight": seq_weight,
                                        "sigma2_cwm_trim_threshold": effective_trim,
                                        "decode_cwm_trim_threshold": decode_trim_threshold,
                                        "sigma2_floor_frac": floor_frac,
                                        "min_snr": min_snr,
                                        "min_mean_ic": min_mean_ic,
                                        "min_informative_cols": min_informative_cols,
                                    }
                                )

    summary_fieldnames = [
        "run_id",
        "min_alpha",
        "total_hits",
        "pos_hits",
        "neg_hits",
        "seqlet_total",
        "hits_per_seqlet",
        "mean_alpha",
        "mean_pos_alpha",
        "mean_neg_alpha",
        "n_sequences",
        "total_bp",
        "decode_wall_seconds",
        "decode_cpu_seconds",
        "bp_per_wall_second",
        "seqs_per_wall_second",
        "K",
        "motifs_dropped",
        "expected_gap",
        "emission_model",
        "attr_mode",
        "background_model",
        "prior_mode",
        "seq_weight",
        "revcomp",
        "sum_pi",
        "sigma2_cwm_trim_threshold",
        "decode_cwm_trim_threshold",
        "decode_trimmed",
        "decode_len_min",
        "decode_len_median",
        "decode_len_max",
        "decode_unique_lengths",
        "decode_length_distribution",
        "decode_trim_contrib_scores",
        "decode_trim_hyp_fallback",
        "sigma2_floor_frac",
        "sigma2_bg_raw",
        "sigma2_bg",
        "sigma2_min",
        "sigma2_median",
        "sigma2_max",
        "snr_min",
        "snr_median",
        "snr_max",
        "mean_ic_min",
        "mean_ic_median",
        "informative_cols_min",
        "informative_cols_median",
        "sigma2_calib_trimmed",
        "sigma2_calib_len_min",
        "sigma2_calib_len_median",
        "sigma2_calib_len_max",
        "min_snr",
        "min_mean_ic",
        "min_informative_cols",
        "informative_ic_threshold",
        "motif_load_seconds",
        "map_load_seconds",
        "bg_fit_seconds",
        "sigma2_fit_seconds",
    ]
    per_motif_fieldnames = [
        "run_id",
        "min_alpha",
        "rank",
        "motif_name",
        "hits",
        "seqlets",
        "hits_per_seqlet",
        "mean_alpha",
        "expected_gap",
        "seq_weight",
        "sigma2_cwm_trim_threshold",
        "decode_cwm_trim_threshold",
        "sigma2_floor_frac",
        "min_snr",
        "min_mean_ic",
        "min_informative_cols",
    ]

    _write_tsv(output_dir / "sweep_summary.tsv", summary_rows, summary_fieldnames)
    _write_tsv(output_dir / "per_motif_top.tsv", per_motif_rows, per_motif_fieldnames)

    recommendation_rows.sort(
        key=lambda row: (
            row["target_distance"],
            float(row["decode_wall_seconds"]),
            int(row["total_hits"]),
        )
    )
    recommendation_path = output_dir / "recommendations.txt"
    with recommendation_path.open("w") as fh:
        fh.write("Top candidate rows closest to target hits/seqlet ratio\n")
        fh.write(f"target_hits_per_seqlet={args.target_hits_per_seqlet:g}\n\n")
        for row in recommendation_rows[:10]:
            fh.write(
                "run_id={run_id} min_alpha={min_alpha} hits={total_hits} "
                "hits_per_seqlet={hits_per_seqlet} K={K} expected_gap={expected_gap} "
                "sigma2_trim={sigma2_cwm_trim_threshold} "
                "decode_trim={decode_cwm_trim_threshold} floor={sigma2_floor_frac} "
                "min_snr={min_snr} min_mean_ic={min_mean_ic} "
                "min_informative_cols={min_informative_cols} "
                "wall_seconds={decode_wall_seconds}\n".format(**row)
            )
        fh.write("\nHow to use this file:\n")
        fh.write("- Prefer rows with plausible hits/seqlet and stable top offenders.\n")
        fh.write("- If counts remain high at large min_alpha, inspect per_motif_top.tsv.\n")
        fh.write(
            "- If only higher expected_gap fixes totals, transition density is still too high.\n"
        )
        fh.write("- If IC filters fix totals with little alpha cost, prioritize motif curation.\n")

    total_seconds = time.perf_counter() - total_start
    print(f"Wrote {output_dir / 'sweep_summary.tsv'}", flush=True)
    print(f"Wrote {output_dir / 'per_motif_top.tsv'}", flush=True)
    print(f"Wrote {recommendation_path}", flush=True)
    print(f"Total wall time: {total_seconds:.2f} seconds", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(1)
