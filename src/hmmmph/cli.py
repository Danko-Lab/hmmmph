"""Command-line interface for hmmmph."""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, TypeVar

import numpy as np
from tqdm import tqdm

from hmmmph.calibration import make_sigma2_calibration_inputs
from hmmmph.emission import information_content
from hmmmph.io import (
    load_attribution_maps,
    load_motifs,
    load_seqlet_windows,
    trim_motifs_by_contrib_scores,
    write_annotations,
    write_run_outputs,
)
from hmmmph.params import (
    HMMParams,
    apply_sigma2_floor,
    fit_sigma2,
    fit_sigma2_bg,
    make_trans_motif,
)
from hmmmph.types import Annotation, AttributionMap, Motif
from hmmmph.viterbi import ViterbiDecoder

T = TypeVar("T")

_WORKER_DECODER: ViterbiDecoder | None = None
_WORKER_SIGMA2: float | np.ndarray | None = None
_WORKER_SIGMA2_BG: float | None = None
_WORKER_FILTER_NEGATIVE_ALPHA = True
_WORKER_MIN_ALPHA = 0.0


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _chunks(items: Iterable[T], chunk_size: int) -> list[list[T]]:
    """Split an iterable into non-empty chunks."""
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


def _init_annotate_worker(
    motifs: list[Motif],
    trans_motif: float | np.ndarray,
    sigma2: float | np.ndarray,
    sigma2_bg: float,
    filter_negative_alpha: bool,
    min_alpha: float,
) -> None:
    """Initialize decode state once per worker process."""
    global _WORKER_DECODER
    global _WORKER_SIGMA2
    global _WORKER_SIGMA2_BG
    global _WORKER_FILTER_NEGATIVE_ALPHA
    global _WORKER_MIN_ALPHA

    _WORKER_DECODER = ViterbiDecoder(motifs, trans_motif)
    _WORKER_SIGMA2 = sigma2
    _WORKER_SIGMA2_BG = sigma2_bg
    _WORKER_FILTER_NEGATIVE_ALPHA = filter_negative_alpha
    _WORKER_MIN_ALPHA = min_alpha


def _annotate_chunk(
    chunk: list[tuple[str, AttributionMap]],
) -> list[tuple[str, list[Annotation]]]:
    """Decode a chunk of sequences using process-local decoder state."""
    if _WORKER_DECODER is None or _WORKER_SIGMA2 is None or _WORKER_SIGMA2_BG is None:
        raise RuntimeError("annotation worker was not initialized")

    return [
        (
            seq_id,
            _WORKER_DECODER.annotate(
                am,
                sigma2=_WORKER_SIGMA2,
                sigma2_bg=_WORKER_SIGMA2_BG,
                filter_negative_alpha=_WORKER_FILTER_NEGATIVE_ALPHA,
                min_alpha=_WORKER_MIN_ALPHA,
            ),
        )
        for seq_id, am in chunk
    ]


def _sample_bg_windows(
    attr_maps,
    max_windows: int = 20_000,
    seed: int = 0,
) -> list[np.ndarray]:
    """Sample per-position attribution columns for sigma2_bg estimation.

    Draws at most ``max_windows`` columns uniformly at random from all
    attribution maps to avoid building an O(n*N) list in memory.
    """
    rng = np.random.default_rng(seed)
    all_positions = []
    for am in attr_maps:
        for col in range(am.length):
            all_positions.append((am, col))
    if len(all_positions) > max_windows:
        chosen = rng.choice(len(all_positions), size=max_windows, replace=False)
        all_positions = [all_positions[i] for i in chosen]
    return [am.attributions[:, col] for am, col in all_positions]


def _length_distribution(lengths: np.ndarray) -> str:
    """Summarize unique motif lengths as compact ``length:count`` pairs."""
    if lengths.size == 0:
        return "none"
    unique, counts = np.unique(lengths, return_counts=True)
    return ", ".join(f"{int(length)}:{int(count)}" for length, count in zip(unique, counts))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hmmmph",
        description=(
            "Annotate attribution maps with transcription factor binding motifs "
            "using a semi-Markov HMM."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ann = sub.add_parser(
        "annotate",
        help="Annotate a set of attribution maps.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required I/O
    ann.add_argument(
        "--motifs",
        required=True,
        metavar="MOTIFS_H5",
        help="TFModisco HDF5 file containing pos_patterns / neg_patterns.",
    )
    ann.add_argument(
        "--attr",
        required=True,
        metavar="ATTR_NPZ",
        help="npz file with attribution maps under key 'arr_0', shape (n, 4, N).",
    )
    ann.add_argument(
        "--ohe",
        required=True,
        metavar="OHE_NPZ",
        help="npz file with one-hot encoded sequences under key 'arr_0', shape (n, 4, N).",
    )
    ann.add_argument(
        "--output",
        default=None,
        metavar="OUTPUT_TSV",
        help="Legacy annotation TSV output path.",
    )
    ann.add_argument(
        "--out-dir",
        default=None,
        metavar="DIR",
        help=(
            "Write a HMMMPH-native output directory with annotations, hits, "
            "summaries, and parameters."
        ),
    )

    # Optional filtering
    ann.add_argument(
        "--pattern-groups",
        nargs="+",
        default=["pos_patterns", "neg_patterns"],
        metavar="GROUP",
        help="HDF5 group names to load motifs from.",
    )
    ann.add_argument(
        "--indices",
        nargs="+",
        type=int,
        default=None,
        metavar="IDX",
        help="Subset of example indices to annotate (0-based). Annotates all if omitted.",
    )

    ann.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print progress messages to stdout.",
    )
    ann.add_argument(
        "--workers",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Number of parallel worker processes. Each worker annotates a subset of "
            "sequences independently. With numba, each worker compiles the Viterbi "
            "kernel on first use (~1 s, cached to disk for subsequent runs). Default: 1."
        ),
    )
    ann.add_argument(
        "--chunk-size",
        type=_positive_int,
        default=1,
        metavar="N",
        help=(
            "Number of sequences sent to each worker task when --workers > 1. Larger "
            "chunks reduce multiprocessing overhead while preserving output order."
        ),
    )

    # Parameter knobs
    ann.add_argument(
        "--expected-gap",
        type=float,
        default=20.0,
        metavar="BP",
        help="Expected background base pairs between consecutive motif instances.",
    )
    ann.add_argument(
        "--keep-negative-alpha",
        action="store_true",
        help="Keep annotations with alpha <= 0 (anti-pattern matches). Filtered by default.",
    )
    ann.add_argument(
        "--min-alpha",
        type=float,
        default=0.0,
        metavar="A",
        help=(
            "Minimum alpha threshold applied after decoding. Useful for suppressing "
            "weak positive-alpha matches that survive the anti-pattern filter."
        ),
    )
    ann.add_argument(
        "--sigma2-floor-frac",
        type=float,
        default=1.0,
        metavar="FRAC",
        help=(
            "Floor each motif's sigma2 at FRAC * sigma2_bg after raising sigma2_bg "
            "to at least median(sigma2). Default 1.0 ensures sigma2_m >= sigma2_bg, "
            "eliminating the normalization bonus that causes degenerate neg patterns "
            "to be called on near-zero attribution windows."
        ),
    )
    ann.add_argument(
        "--sigma2-cwm-trim-threshold",
        type=float,
        default=0.3,
        metavar="FRAC",
        help=(
            "CWM support threshold used to crop seqlet windows for sigma2 fitting only. "
            "Default 0.3 matches the TF-MoDISco CWM trimming convention; 0.0 disables "
            "calibration-window cropping."
        ),
    )
    ann.add_argument(
        "--decode-cwm-trim-threshold",
        type=float,
        default=0.3,
        metavar="FRAC",
        help=(
            "CWM support threshold used to crop motifs for decoding. The span is derived "
            "from TF-MoDISco contrib_scores when available, falling back to hypothetical "
            "contribs otherwise. Set 0.0 to decode with full stored motif width."
        ),
    )
    ann.add_argument(
        "--min-snr",
        type=float,
        default=0.05,
        metavar="SNR",
        help=(
            "Minimum signal-to-noise ratio ||F||²_F / (4 * L * sigma2) for a motif "
            "to be included. Motifs below this threshold have templates too weak to "
            "discriminate signal from noise. Default: 0.05."
        ),
    )
    ann.add_argument(
        "--min-mean-ic",
        type=float,
        default=0.0,
        metavar="BITS",
        help="Minimum mean PWM information content required for a motif to be included.",
    )
    ann.add_argument(
        "--min-informative-cols",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Minimum number of motif columns whose information content exceeds "
            "--informative-ic-threshold."
        ),
    )
    ann.add_argument(
        "--informative-ic-threshold",
        type=float,
        default=0.5,
        metavar="BITS",
        help="Per-column IC threshold used by --min-informative-cols.",
    )

    _add_report_subparser(sub)
    _add_collapse_subparser(sub)

    return parser


def _run_annotate(args: argparse.Namespace) -> None:
    if args.output is None and args.out_dir is None:
        raise SystemExit("annotate requires at least one of --output or --out-dir")

    verbose = args.verbose
    pattern_groups = tuple(args.pattern_groups)
    indices = np.array(args.indices) if args.indices is not None else None

    if verbose:
        print(f"Loading motifs from {args.motifs} ...", flush=True)
    motifs = load_motifs(args.motifs, pattern_groups=pattern_groups)
    if not motifs:
        print("No motifs found — check --pattern-groups.", file=sys.stderr)
        sys.exit(1)
    if verbose:
        print(f"  {len(motifs)} motifs loaded.", flush=True)

    if verbose:
        print("Loading seqlet windows for sigma2 estimation ...", flush=True)
    windows = load_seqlet_windows(args.motifs, motifs=motifs, pattern_groups=pattern_groups)
    if verbose:
        print(f"  {len(windows)} seqlet windows.", flush=True)

    if verbose:
        print(f"Loading attribution maps from {args.attr} / {args.ohe} ...", flush=True)
    attr_maps = load_attribution_maps(args.attr, args.ohe, indices=indices)
    if verbose:
        print(f"  {len(attr_maps)} sequences.", flush=True)

    if verbose:
        print("Estimating parameters ...", flush=True)
    calib_motifs, calib_windows, calib_spans = make_sigma2_calibration_inputs(
        motifs,
        windows,
        threshold=args.sigma2_cwm_trim_threshold,
    )
    sigma2 = fit_sigma2(calib_motifs, calib_windows)
    if verbose:
        calib_lengths = np.array([end - start for start, end in calib_spans.values()])
        trimmed = sum(
            1
            for motif in motifs
            if (calib_spans[motif.name][1] - calib_spans[motif.name][0]) < motif.length
        )
        print(
            "  sigma2 calibration spans: "
            f"{trimmed}/{len(motifs)} trimmed; "
            f"length min/median/max="
            f"{calib_lengths.min()}/{np.median(calib_lengths):.1f}/{calib_lengths.max()}",
            flush=True,
        )
    bg_windows = _sample_bg_windows(attr_maps)
    sigma2_bg = fit_sigma2_bg(bg_windows)

    sigma2_bg, sigma2 = apply_sigma2_floor(sigma2, sigma2_bg, floor_frac=args.sigma2_floor_frac)

    # Filter motifs whose template or PWM is too weak to discriminate signal from noise
    snr = np.array([m.cwm_sq_norm / (4.0 * m.length * s) for m, s in zip(motifs, sigma2)])
    ic_tracks = [information_content(m.pwm) for m in motifs]
    mean_ic = np.array([ic.mean() for ic in ic_tracks])
    informative_cols = np.array(
        [(ic >= args.informative_ic_threshold).sum() for ic in ic_tracks]
    )
    keep_mask = (
        (snr >= args.min_snr)
        & (mean_ic >= args.min_mean_ic)
        & (informative_cols >= args.min_informative_cols)
    )
    if not keep_mask.all():
        n_dropped = int((~keep_mask).sum())
        if verbose:
            print(
                "  Dropping "
                f"{n_dropped} motif(s) failing one or more filters: "
                f"SNR < {args.min_snr}, mean IC < {args.min_mean_ic}, "
                f"informative cols < {args.min_informative_cols}.",
                flush=True,
            )
        motifs = [m for m, k in zip(motifs, keep_mask) if k]
        sigma2 = sigma2[keep_mask]
        snr = snr[keep_mask]
        mean_ic = mean_ic[keep_mask]
        informative_cols = informative_cols[keep_mask]

    decode_motifs, decode_spans, decode_trim_sources = trim_motifs_by_contrib_scores(
        args.motifs,
        motifs,
        threshold=args.decode_cwm_trim_threshold,
        pattern_groups=pattern_groups,
    )
    n_contrib = sum(1 for source in decode_trim_sources.values() if source == "contrib_scores")
    n_fallback = len(decode_motifs) - n_contrib
    if args.decode_cwm_trim_threshold > 0.0 and n_fallback:
        print(
            "Warning: decoder motif trimming fell back to hypothetical_contribs "
            f"for {n_fallback}/{len(decode_motifs)} motif(s) because contrib_scores "
            "was unavailable.",
            file=sys.stderr,
            flush=True,
        )
    if verbose:
        decode_lengths = np.array([m.length for m in decode_motifs])
        n_decode_trimmed = sum(
            1
            for motif in motifs
            if (decode_spans[motif.name][1] - decode_spans[motif.name][0]) < motif.length
        )
        print(
            "  decoder motif spans: "
            f"{n_decode_trimmed}/{len(decode_motifs)} trimmed at "
            f"{args.decode_cwm_trim_threshold:g}; "
            f"length min/median/max="
            f"{decode_lengths.min()}/{np.median(decode_lengths):.1f}/{decode_lengths.max()}; "
            f"unique lengths ({len(np.unique(decode_lengths))})="
            f"{_length_distribution(decode_lengths)}; "
            f"trim source contrib_scores={n_contrib}, "
            f"hypothetical_fallback={n_fallback}",
            flush=True,
        )

    trans_motif = make_trans_motif(decode_motifs, expected_gap=args.expected_gap)

    params = HMMParams(sigma2=sigma2, sigma2_bg=sigma2_bg, trans_motif=trans_motif)
    params.validate(K=len(decode_motifs))
    if verbose:
        print(
            f"  sigma2 range [{sigma2.min():.4g}, {sigma2.max():.4g}]  sigma2_bg={sigma2_bg:.4g}",
            flush=True,
        )

    filter_neg = not args.keep_negative_alpha
    decoder = ViterbiDecoder(decode_motifs, trans_motif)
    seq_tasks = [
        (str(indices[i]) if indices is not None else str(i), am)
        for i, am in enumerate(attr_maps)
    ]

    pool = (
        ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_annotate_worker,
            initargs=(
                decode_motifs,
                trans_motif,
                sigma2,
                sigma2_bg,
                filter_neg,
                args.min_alpha,
            ),
        )
        if args.workers > 1
        else None
    )
    try:
        if pool:
            task_chunks = _chunks(seq_tasks, args.chunk_size)
            chunk_iter = pool.map(_annotate_chunk, task_chunks, chunksize=1)
        else:
            chunk_iter = (
                [
                    (
                        seq_id,
                        decoder.annotate(
                            am,
                            sigma2=sigma2,
                            sigma2_bg=sigma2_bg,
                            filter_negative_alpha=filter_neg,
                            min_alpha=args.min_alpha,
                        ),
                    )
                ]
                for seq_id, am in seq_tasks
            )
        results = []
        with tqdm(total=len(attr_maps), desc="Annotating", unit="seq", disable=not verbose) as pbar:
            for chunk_results in chunk_iter:
                results.extend(chunk_results)
                pbar.update(len(chunk_results))
    finally:
        if pool is not None:
            pool.shutdown()

    if verbose:
        total_anns = sum(len(a) for _, a in results)
        print(f"  {total_anns} annotations across {len(attr_maps)} sequences.", flush=True)

    if args.output is not None:
        if verbose:
            print(f"Writing {args.output} ...", flush=True)
        write_annotations(args.output, results)
    if args.out_dir is not None:
        if verbose:
            print(f"Writing output directory {args.out_dir} ...", flush=True)
        motif_rows = _make_motif_rows(
            decode_motifs,
            snr=snr,
            mean_ic=mean_ic,
            informative_cols=informative_cols,
            decode_spans=decode_spans,
            decode_trim_sources=decode_trim_sources,
        )
        run_params = _make_run_parameters(
            args,
            pattern_groups=pattern_groups,
            indices=indices,
            sigma2=sigma2,
            sigma2_bg=sigma2_bg,
            trans_motif=trans_motif,
            n_sequences=len(attr_maps),
            n_annotations=sum(len(a) for _, a in results),
        )
        write_run_outputs(args.out_dir, results, motif_rows, run_params)
    if verbose:
        print("Done.", flush=True)


def _make_motif_rows(
    motifs: list[Motif],
    snr: np.ndarray,
    mean_ic: np.ndarray,
    informative_cols: np.ndarray,
    decode_spans: dict[str, tuple[int, int]],
    decode_trim_sources: dict[str, str],
) -> list[dict[str, object]]:
    rows = []
    for motif, snr_val, mean_ic_val, n_info in zip(motifs, snr, mean_ic, informative_cols):
        start, end = decode_spans[motif.name]
        rows.append(
            {
                "motif_name": motif.name,
                "length": motif.length,
                "snr": float(snr_val),
                "mean_ic": float(mean_ic_val),
                "informative_cols": int(n_info),
                "decode_trim_start": int(start),
                "decode_trim_end": int(end),
                "decode_trim_source": decode_trim_sources[motif.name],
            }
        )
    return rows


def _make_run_parameters(
    args: argparse.Namespace,
    pattern_groups: tuple[str, ...],
    indices: np.ndarray | None,
    sigma2: np.ndarray,
    sigma2_bg: float,
    trans_motif: np.ndarray,
    n_sequences: int,
    n_annotations: int,
) -> dict[str, object]:
    return {
        "inputs": {
            "motifs": str(Path(args.motifs)),
            "attr": str(Path(args.attr)),
            "ohe": str(Path(args.ohe)),
            "pattern_groups": list(pattern_groups),
            "indices": None if indices is None else [int(i) for i in indices],
        },
        "filters": {
            "keep_negative_alpha": bool(args.keep_negative_alpha),
            "min_alpha": float(args.min_alpha),
            "min_snr": float(args.min_snr),
            "min_mean_ic": float(args.min_mean_ic),
            "min_informative_cols": int(args.min_informative_cols),
            "informative_ic_threshold": float(args.informative_ic_threshold),
        },
        "calibration": {
            "sigma2": sigma2,
            "sigma2_bg": float(sigma2_bg),
            "sigma2_floor_frac": float(args.sigma2_floor_frac),
            "sigma2_cwm_trim_threshold": float(args.sigma2_cwm_trim_threshold),
            "decode_cwm_trim_threshold": float(args.decode_cwm_trim_threshold),
        },
        "decoder": {
            "expected_gap": float(args.expected_gap),
            "trans_motif": trans_motif,
        },
        "execution": {
            "workers": int(args.workers),
            "chunk_size": int(args.chunk_size),
        },
        "outputs": {
            "n_sequences": int(n_sequences),
            "n_annotations": int(n_annotations),
        },
    }


def _add_report_subparser(sub: argparse._SubParsersAction) -> None:
    rep = sub.add_parser(
        "report",
        help="Generate an HTML report from annotation results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    rep.add_argument(
        "--annotations",
        default=None,
        metavar="ANNOTATIONS_TSV",
        help="TSV file produced by 'hmmmph annotate'.",
    )
    rep.add_argument(
        "--motifs",
        default=None,
        metavar="MOTIFS_H5",
        help="TFModisco HDF5 file used during annotation.",
    )
    rep.add_argument(
        "--run-dir",
        default=None,
        metavar="DIR",
        help="Output directory produced by 'hmmmph annotate --out-dir'.",
    )
    rep.add_argument(
        "--output",
        required=True,
        metavar="REPORT_HTML",
        help="Output HTML report path.",
    )
    rep.add_argument(
        "--pattern-groups",
        nargs="+",
        default=["pos_patterns", "neg_patterns"],
        metavar="GROUP",
        help="HDF5 group names to load motif logos from.",
    )
    rep.add_argument("-v", "--verbose", action="store_true", help="Print progress messages.")


def _add_collapse_subparser(sub: argparse._SubParsersAction) -> None:
    collapse = sub.add_parser(
        "collapse-hits",
        help="Mark primary hits among overlapping sequence-local hits.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    collapse.add_argument(
        "--hits",
        required=True,
        metavar="HITS_TSV",
        help="HMMMPH-native hits.tsv produced by 'hmmmph annotate --out-dir'.",
    )
    collapse.add_argument(
        "--output",
        required=True,
        metavar="OUTPUT_TSV",
        help="Output TSV with an added is_primary column.",
    )


def _run_report(args: argparse.Namespace) -> None:
    from hmmmph.report import write_report, write_report_from_run_dir

    if args.verbose:
        source = args.run_dir if args.run_dir is not None else args.annotations
        print(f"Generating report from {source} ...", flush=True)
    if args.run_dir is not None:
        write_report_from_run_dir(
            run_dir=args.run_dir,
            output_path=args.output,
            motifs_path=args.motifs,
            pattern_groups=tuple(args.pattern_groups),
        )
    else:
        if args.annotations is None or args.motifs is None:
            raise SystemExit("report requires --run-dir or both --annotations and --motifs")
        write_report(
            annotations_path=args.annotations,
            motifs_path=args.motifs,
            output_path=args.output,
            pattern_groups=tuple(args.pattern_groups),
        )
    if args.verbose:
        print(f"Report written to {args.output}", flush=True)


def _run_collapse_hits(args: argparse.Namespace) -> None:
    from hmmmph.postprocessing import collapse_hits_file

    collapse_hits_file(args.hits, args.output)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "annotate":
        _run_annotate(args)
    elif args.command == "report":
        _run_report(args)
    elif args.command == "collapse-hits":
        _run_collapse_hits(args)
