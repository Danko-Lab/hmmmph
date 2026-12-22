"""Command-line interface for hmmmph."""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Iterable, TypeVar

import numpy as np
from tqdm import tqdm

from hmmmph.calibration import make_sigma2_calibration_inputs
from hmmmph.emission import VALID_ATTR_MODES, VALID_EMISSION_MODELS, information_content
from hmmmph.io import (
    load_attribution_maps,
    load_motifs,
    load_seqlet_windows,
    trim_motifs_by_contrib_scores,
    write_annotations,
)
from hmmmph.params import (
    HMMParams,
    apply_sigma2_floor,
    estimate_bg_freqs,
    fit_active_bg_scale,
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
class _DecodeConfig:
    sigma2: float | np.ndarray
    sigma2_bg: float
    bg_freqs: np.ndarray
    filter_negative_alpha: bool
    min_alpha: float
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
_WORKER_CONFIG: _DecodeConfig | None = None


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
    config: _DecodeConfig,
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


def _decode_one_with_config(
    decoder: ViterbiDecoder,
    am: AttributionMap,
    config: _DecodeConfig,
) -> list[Annotation]:
    return decoder.annotate(
        am,
        sigma2=config.sigma2,
        sigma2_bg=config.sigma2_bg,
        bg_freqs=config.bg_freqs,
        filter_negative_alpha=config.filter_negative_alpha,
        min_alpha=config.min_alpha,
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


def _annotate_chunk(
    chunk: list[tuple[str, AttributionMap]],
) -> list[tuple[str, list[Annotation]]]:
    """Decode a chunk of sequences using process-local decoder state."""
    if _WORKER_DECODER is None or _WORKER_CONFIG is None:
        raise RuntimeError("annotation worker was not initialized")

    return [
        (seq_id, _decode_one_with_config(_WORKER_DECODER, am, _WORKER_CONFIG))
        for seq_id, am in chunk
    ]


def _sample_bg_windows(
    attr_maps,
    max_windows: int = 20_000,
    seed: int = 0,
) -> list[np.ndarray]:
    """Sample per-position attribution columns for sigma2_bg estimation."""
    return sample_bg_windows(attr_maps, max_windows=max_windows, seed=seed)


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
        required=True,
        metavar="OUTPUT_TSV",
        help="Output TSV file path.",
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
        "--revcomp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Include reverse-complement states for every motif (default: enabled). "
            "Use --no-revcomp to decode forward-strand motifs only."
        ),
    )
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
        help=(
            "Allow alpha <= 0 placements during decoding (anti-pattern matches). "
            "Disallowed inside emission scoring by default."
        ),
    )
    ann.add_argument(
        "--min-alpha",
        type=float,
        default=0.0,
        metavar="A",
        help=(
            "Minimum alpha threshold enforced inside emission scoring before Viterbi "
            "decoding. Useful for suppressing weak positive-alpha matches."
        ),
    )
    ann.add_argument(
        "--seq-weight",
        type=float,
        default=0.25,
        metavar="W",
        help=(
            "Weight applied to both motif and background sequence log-probabilities. "
            "Default 0.25 prevents long low-complexity motifs from firing on sequence "
            "alone; set to 0.0 for attribution-only scoring or 1.0 for full PWM weight."
        ),
    )
    ann.add_argument(
        "--pwm-pseudocount",
        type=float,
        default=1.0,
        metavar="C",
        help=(
            "Dirichlet pseudocount added to motif PWMs before taking logs. "
            "Default 1.0; set to 0.0 for legacy 1e-9 clipping."
        ),
    )
    ann.add_argument(
        "--uniform-bg-freqs",
        action="store_true",
        help=(
            "Use uniform 0.25 background nucleotide frequencies instead of "
            "estimating empirical base composition from --ohe."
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
        default=None,
        metavar="FRAC",
        help=(
            "Optional override for the CWM support threshold used to crop seqlet "
            "windows for sigma2 fitting. By default (unset), sigma2 calibration "
            "uses the exact same motif spans as --decode-cwm-trim-threshold; set "
            "0.0 to force full-window sigma2 fitting."
        ),
    )
    ann.add_argument(
        "--decode-cwm-trim-threshold",
        type=float,
        default=0.3,
        metavar="FRAC",
        help=(
            "CWM support threshold used to crop motifs for decoding (and by default "
            "for sigma2 calibration and motif filtering). The span is derived from "
            "TF-MoDISco contrib_scores when available, falling back to hypothetical "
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
        "--emission-model",
        choices=VALID_EMISSION_MODELS,
        default="gaussian_bayes",
        help=(
            "Emission likelihood model: 'gaussian_bayes' (default: fast shared-variance "
            "marginal likelihood with truncated-normal alpha prior), 'student_t' "
            "(heavy-tailed per-position Student-t with Log-Normal prior on alpha > 0), "
            "or 'gaussian' (legacy plug-in MLE)."
        ),
    )
    ann.add_argument(
        "--attr-mode",
        choices=VALID_ATTR_MODES,
        default="hybrid",
        help=(
            "Attribution channel representation: 'hybrid' (default: projected "
            "CWM + hypothetical channels), 'projected' (OHE-masked contrib_scores "
            "matching Fi-NeMo), or 'hypothetical' (full 4-channel hypothetical "
            "contributions)."
        ),
    )
    ann.add_argument(
        "--background-model",
        choices=VALID_BACKGROUND_MODELS,
        default="two_state",
        help=(
            "Background HMM structure: 'two_state' (default: quiet flank background + "
            "sticky active-peak background) or 'single' (one background state)."
        ),
    )
    ann.add_argument(
        "--student-t-df",
        type=float,
        default=4.0,
        metavar="NU",
        help="Degrees of freedom for --emission-model student_t.",
    )
    ann.add_argument(
        "--hybrid-proj-weight",
        type=float,
        default=0.5,
        metavar="W",
        help="Projected-channel weight in (0, 1) for --attr-mode hybrid.",
    )
    ann.add_argument(
        "--prior-mode",
        choices=("uniform", "seqlet"),
        default="seqlet",
        help=(
            "Motif transition prior weighting: 'seqlet' (default: weighted by "
            "smoothed TFModisco seqlet counts) or 'uniform' (equal per motif)."
        ),
    )
    ann.add_argument(
        "--expected-quiet-len",
        type=float,
        default=200.0,
        metavar="BP",
        help="Expected quiet-background run length for --background-model two_state.",
    )
    ann.add_argument(
        "--expected-active-len",
        type=float,
        default=150.0,
        metavar="BP",
        help="Expected active-peak run length for --background-model two_state.",
    )
    ann.add_argument(
        "--active-bg-quantile",
        type=float,
        default=80.0,
        metavar="Q",
        help=(
            "Empirical background quantile in (0, 100) used to calibrate active-region "
            "noise scale for gaussian_bayes and two_state background (default: 80.0; "
            "higher values call fewer, stronger hits)."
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

    return parser


def _run_annotate(args: argparse.Namespace) -> None:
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
    attr_maps = load_attribution_maps(
        args.attr,
        args.ohe,
        indices=indices,
        warn_projected=(args.attr_mode != "projected"),
    )
    if verbose:
        print(f"  {len(attr_maps)} sequences.", flush=True)

    if verbose:
        print("Trimming motifs and estimating parameters ...", flush=True)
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

    if args.sigma2_cwm_trim_threshold is None:
        calib_motifs, calib_windows, calib_spans = make_sigma2_calibration_inputs(
            motifs,
            windows,
            spans=decode_spans,
        )
    else:
        calib_motifs, calib_windows, calib_spans = make_sigma2_calibration_inputs(
            motifs,
            windows,
            threshold=args.sigma2_cwm_trim_threshold,
        )
    sigma2_raw = fit_sigma2(calib_motifs, calib_windows)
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
    sigma2_bg_raw = fit_sigma2_bg(bg_windows)

    sigma2_bg_floored, sigma2_floored = apply_sigma2_floor(
        sigma2_raw, sigma2_bg_raw, floor_frac=args.sigma2_floor_frac
    )

    # Filter motifs on their trimmed core spans so short motifs are not diluted
    # by padded TF-MoDISco flanks.
    snr = np.array(
        [m.cwm_sq_norm / (4.0 * m.length * s) for m, s in zip(decode_motifs, sigma2_floored)]
    )
    ic_tracks = [information_content(m.pwm) for m in decode_motifs]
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
        decode_motifs = [m for m, k in zip(decode_motifs, keep_mask) if k]
        calib_motifs = [m for m, k in zip(calib_motifs, keep_mask) if k]
        sigma2_raw = sigma2_raw[keep_mask]
        sigma2_floored = sigma2_floored[keep_mask]

    if not decode_motifs:
        print("No motifs remain after filtering — relax filter thresholds.", file=sys.stderr)
        sys.exit(1)

    if verbose:
        decode_lengths = np.array([m.length for m in decode_motifs])
        n_decode_trimmed = sum(
            1
            for motif in motifs
            if (decode_spans[motif.name][1] - decode_spans[motif.name][0]) < motif.length
        )
        n_contrib_kept = sum(
            1 for m in decode_motifs if decode_trim_sources[m.name] == "contrib_scores"
        )
        n_fallback_kept = len(decode_motifs) - n_contrib_kept
        print(
            "  decoder motif spans: "
            f"{n_decode_trimmed}/{len(decode_motifs)} trimmed at "
            f"{args.decode_cwm_trim_threshold:g}; "
            f"length min/median/max="
            f"{decode_lengths.min()}/{np.median(decode_lengths):.1f}/{decode_lengths.max()}; "
            f"unique lengths ({len(np.unique(decode_lengths))})="
            f"{_length_distribution(decode_lengths)}; "
            f"trim source contrib_scores={n_contrib_kept}, "
            f"hypothetical_fallback={n_fallback_kept}",
            flush=True,
        )

    # Calibrate emission-specific scales and empirical amplitude priors
    alpha_mu: np.ndarray | None = None
    alpha_sigma: np.ndarray | None = None
    sigma2_bg_proj: float | None = None
    sigma2_bg_quiet: float | None = None
    sigma2_bg_quiet_proj: float | None = None

    if args.emission_model == "gaussian":
        sigma2 = sigma2_floored
        sigma2_bg = sigma2_bg_floored
        if args.background_model == "two_state":
            sigma2_bg_quiet = max(min(sigma2_bg_raw, sigma2_bg), 1e-12)
    else:
        prior_fit_mode = "log_normal" if args.emission_model == "student_t" else "normal"
        alpha_mu, alpha_sigma = fit_alpha_priors(calib_motifs, calib_windows, mode=prior_fit_mode)
        sigma2_dof3 = sigma2_raw * (4.0 / 3.0)
        bg_proj_windows = sample_projected_bg_windows(attr_maps)

        if args.emission_model == "student_t":
            sigma2_bg = fit_student_t_scale(bg_windows, sigma2_dof3, dof=3.0, floor_frac=0.05)
            sigma2_bg_proj = fit_student_t_scale(
                bg_proj_windows, sigma2_raw, dof=1.0, floor_frac=0.05
            )
            if args.background_model == "two_state":
                quiet_hyp = fit_student_t_scale(bg_windows, dof=3.0)
                quiet_proj = fit_student_t_scale(bg_proj_windows, dof=1.0)
                sigma2_bg = fit_active_bg_scale(
                    bg_windows,
                    sigma2_dof3,
                    dof=3.0,
                    quantile=args.active_bg_quantile,
                    floor_frac=0.05,
                )
                sigma2_bg_proj = fit_active_bg_scale(
                    bg_proj_windows,
                    sigma2_raw,
                    dof=1.0,
                    quantile=args.active_bg_quantile,
                    floor_frac=0.05,
                )
                sigma2_bg_quiet = max(min(quiet_hyp, sigma2_bg), 1e-12)
                sigma2_bg_quiet_proj = max(min(quiet_proj, sigma2_bg_proj), 1e-12)
        else:  # gaussian_bayes
            sigma2_bg = fit_active_bg_scale(
                bg_windows,
                sigma2_dof3,
                dof=3.0,
                quantile=args.active_bg_quantile,
                floor_frac=0.05,
            )
            sigma2_bg_proj = fit_active_bg_scale(
                bg_proj_windows,
                sigma2_raw,
                dof=1.0,
                quantile=args.active_bg_quantile,
                floor_frac=0.05,
            )
            if args.background_model == "two_state":
                quiet_hyp = fit_student_t_scale(bg_windows, dof=3.0)
                quiet_proj = fit_student_t_scale(bg_proj_windows, dof=1.0)
                sigma2_bg_quiet = max(min(quiet_hyp, sigma2_bg), 1e-12)
                sigma2_bg_quiet_proj = max(min(quiet_proj, sigma2_bg_proj), 1e-12)

        sigma2 = np.full(len(decode_motifs), sigma2_bg, dtype=np.float64)

    if args.revcomp:
        decode_motifs = expand_revcomp_motifs(decode_motifs)
        sigma2 = np.repeat(sigma2, 2)
        if alpha_mu is not None and alpha_sigma is not None:
            alpha_mu = np.repeat(alpha_mu, 2)
            alpha_sigma = np.repeat(alpha_sigma, 2)

    bg_freqs = (
        np.full(4, 0.25, dtype=np.float64)
        if args.uniform_bg_freqs
        else estimate_bg_freqs(attr_maps)
    )

    trans_motif = make_trans_motif(
        decode_motifs,
        expected_gap=args.expected_gap,
        prior_mode=args.prior_mode,
    )

    params = HMMParams(sigma2=sigma2, sigma2_bg=sigma2_bg, trans_motif=trans_motif)
    params.validate(K=len(decode_motifs))
    if verbose:
        print(
            f"  model={args.emission_model} attr_mode={args.attr_mode} "
            f"bg={args.background_model} prior={args.prior_mode} "
            f"states={len(decode_motifs)} (revcomp={args.revcomp})  "
            f"sigma2 range [{sigma2.min():.4g}, {sigma2.max():.4g}]  "
            f"sigma2_bg={sigma2_bg:.4g}  "
            f"bg_freqs=[{', '.join(f'{x:.3f}' for x in bg_freqs)}]",
            flush=True,
        )

    decode_config = _DecodeConfig(
        sigma2=sigma2,
        sigma2_bg=sigma2_bg,
        bg_freqs=bg_freqs,
        filter_negative_alpha=not args.keep_negative_alpha,
        min_alpha=args.min_alpha,
        seq_weight=args.seq_weight,
        pwm_pseudocount=args.pwm_pseudocount,
        emission_model=args.emission_model,
        attr_mode=args.attr_mode,
        background_model=args.background_model,
        alpha_mu=alpha_mu,
        alpha_sigma=alpha_sigma,
        student_t_df=args.student_t_df,
        hybrid_proj_weight=args.hybrid_proj_weight,
        sigma2_bg_proj=sigma2_bg_proj,
        sigma2_bg_quiet=sigma2_bg_quiet,
        sigma2_bg_quiet_proj=sigma2_bg_quiet_proj,
        expected_quiet_len=args.expected_quiet_len,
        expected_active_len=args.expected_active_len,
    )
    decoder = ViterbiDecoder(
        decode_motifs,
        trans_motif,
        bg_freqs=bg_freqs,
        pwm_pseudocount=args.pwm_pseudocount,
        background_model=args.background_model,
        expected_quiet_len=args.expected_quiet_len,
        expected_active_len=args.expected_active_len,
    )
    seq_tasks = [
        (str(indices[i]) if indices is not None else str(i), am)
        for i, am in enumerate(attr_maps)
    ]

    pool = (
        ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_annotate_worker,
            initargs=(decode_motifs, trans_motif, decode_config),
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
                [(seq_id, _decode_one_with_config(decoder, am, decode_config))]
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

    if verbose:
        print(f"Writing {args.output} ...", flush=True)
    write_annotations(args.output, results)
    if verbose:
        print("Done.", flush=True)


def _add_report_subparser(sub: argparse._SubParsersAction) -> None:
    rep = sub.add_parser(
        "report",
        help="Generate an HTML report from annotation results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    rep.add_argument(
        "--annotations",
        required=True,
        metavar="ANNOTATIONS_TSV",
        help="TSV file produced by 'hmmmph annotate'.",
    )
    rep.add_argument(
        "--motifs",
        required=True,
        metavar="MOTIFS_H5",
        help="TFModisco HDF5 file used during annotation.",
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
    rep.add_argument(
        "--n-seqs",
        type=_positive_int,
        default=None,
        metavar="N",
        help=(
            "Total number of input sequences evaluated (including sequences with "
            "zero annotations). If omitted, falls back to the number of annotated "
            "sequences present in the TSV."
        ),
    )
    rep.add_argument("-v", "--verbose", action="store_true", help="Print progress messages.")


def _run_report(args: argparse.Namespace) -> None:
    from hmmmph.report import write_report

    if args.verbose:
        print(f"Generating report from {args.annotations} ...", flush=True)
    write_report(
        annotations_path=args.annotations,
        motifs_path=args.motifs,
        output_path=args.output,
        pattern_groups=tuple(args.pattern_groups),
        n_seqs_total=args.n_seqs,
    )
    if args.verbose:
        print(f"Report written to {args.output}", flush=True)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "annotate":
        _run_annotate(args)
    elif args.command == "report":
        _run_report(args)
