"""``hmmmph annotate`` subcommand: CLI flags, motif filtering, calibration, and decoding."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterator

import numpy as np
from tqdm import tqdm

from hmmmph.calibration import make_sigma2_calibration_inputs
from hmmmph.cli.common import (
    _add_common_dataset_args,
    _add_region_args,
    _log_step,
    _non_negative_int,
    _peak_rss_mb,
    _positive_int,
)
from hmmmph.emission import VALID_ATTR_MODES, VALID_EMISSION_MODELS, information_content
from hmmmph.io import (
    VALID_DEDUP_MODES,
    AnnotationWriter,
    GenomicHitCollector,
    _resolve_crop_bounds,
    _select_bigwig_sids,
    iter_attribution_batches,
    iter_attribution_batches_from_bigwig,
    load_attribution_batch,
    load_attribution_batch_from_bigwig,
    load_fasta_index,
    load_motifs,
    load_region_intervals,
    load_region_intervals_bed,
    load_region_peak_names,
    load_seqlet_windows,
    peek_npz_seq_len,
    peek_npz_shape,
    resolve_bigwig_region_layout,
    sample_calibration_from_bigwig,
    sample_calibration_from_npz,
    trim_motifs_by_contrib_scores,
    write_genomic_hits_bed,
    write_genomic_hits_tsv,
)
from hmmmph.params import (
    HMMParams,
    apply_sigma2_floor,
    estimate_bg_freqs,
    fit_active_bg_scale,
    fit_alpha_priors,
    fit_seqlet_coherence,
    fit_sigma2,
    fit_sigma2_bg,
    fit_student_t_scale,
    make_trans_motif,
    sample_bg_windows,
    sample_projected_bg_windows,
)
from hmmmph.types import AttributionBatch, Motif, expand_revcomp_motifs
from hmmmph.viterbi import (
    VALID_BACKGROUND_MODELS,
    ViterbiDecoder,
)


def _add_annotate_subparser(sub: argparse._SubParsersAction) -> None:
    ann = sub.add_parser(
        "annotate",
        help="Annotate a set of attribution maps.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    ann.add_argument(
        "--motifs",
        required=True,
        metavar="MOTIFS_H5",
        help="TFModisco HDF5 file containing pos_patterns / neg_patterns.",
    )
    ann.add_argument(
        "--attr",
        default=None,
        metavar="ATTR_NPZ",
        help=(
            "npz file with attribution maps under key 'arr_0', shape (n, 4, N) "
            "(pair with --ohe; mutually exclusive with --attr-bw/--fasta)."
        ),
    )
    ann.add_argument(
        "--ohe",
        default=None,
        metavar="OHE_NPZ",
        help=(
            "npz file with one-hot encoded sequences under key 'arr_0', shape (n, 4, N) "
            "(pair with --attr)."
        ),
    )
    ann.add_argument(
        "--attr-bw",
        default=None,
        metavar="ATTR_BW",
        help=(
            "Contribution score BigWig (scalar observed-base attributions; pair with "
            "--fasta and --regions-bed or --regions-npz). Requires --attr-mode projected."
        ),
    )
    ann.add_argument(
        "--fasta",
        default=None,
        metavar="GENOME_FA",
        help=("Reference genome FASTA (pair with --attr-bw; uses <fasta>.fai index if present)."),
    )
    ann.add_argument(
        "--output",
        required=True,
        metavar="OUTPUT_TSV",
        help="Output TSV file path.",
    )

    _add_common_dataset_args(
        ann,
        trim_help=(
            "CWM support threshold used to crop motifs for decoding (and by default "
            "for sigma2 calibration and motif filtering). The span is derived from "
            "TF-MoDISco contrib_scores when available, falling back to hypothetical "
            "contribs otherwise. Set 0.0 to decode with full stored motif width."
        ),
    )

    ann.add_argument(
        "--workers",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Number of parallel worker threads for GIL-free Numba/OpenBLAS decoding "
            "over shared contiguous arrays (no pickling or forked RAM duplication). "
            "Default: 1."
        ),
    )
    ann.add_argument(
        "--chunk-size",
        type=_positive_int,
        default=None,
        metavar="N",
        help=(
            "Number of sequences per worker task (auto-sized for minibatch SGEMM "
            "and load balancing when omitted, e.g. 64–256)."
        ),
    )
    ann.add_argument(
        "--stream-batch-size",
        type=_non_negative_int,
        default=0,
        metavar="N",
        help=(
            "Out-of-core I/O batch size (number of sequences held in RAM at once while "
            "streaming .npz or BigWig inputs and writing --output incrementally with exact "
            "zero-drift calibration). Default: 0 (load all sequences into memory for minimum "
            "single-pass runtime). Pass e.g. 65536 (~1.1 GiB RSS) or 16384 (~0.6 GiB RSS) "
            "for genome-scale (>300k–3M regions) or memory-constrained runs."
        ),
    )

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
        default=10.0,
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
        default=0.25,
        metavar="A",
        help=(
            "Minimum alpha threshold enforced inside emission scoring before Viterbi "
            "and Forward-Backward decoding. Default 0.25 suppresses low-amplitude "
            "sequence-driven false positives; set to 0.0 to disable."
        ),
    )
    ann.add_argument(
        "--seq-weight",
        type=float,
        default=0.25,
        metavar="W",
        help=(
            "Weight applied to both motif and background sequence log-probabilities. "
            "Default 0.25 balances recall, ChIP F1, and low shuffled-null FPR while "
            "preventing sequence-only false positives; set to 0.0 for attribution-only "
            "scoring or 1.0 for full PWM weight."
        ),
    )
    ann.add_argument(
        "--seq-weight-cap-len",
        type=float,
        default=10.0,
        metavar="BP",
        help=(
            "Cap effective sequence LLR scaling for motifs longer than BP by "
            "interpolating log-PWMs toward background frequencies with weight BP/L. "
            "Prevents 40–50 bp repeat/composition motifs from firing on sequence alone. "
            "Set to 0 to disable. Default: 10.0."
        ),
    )
    ann.add_argument(
        "--length-neutral-transitions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Compensate the geometric background self-transition cost across motif "
            "lengths (relative to 8 bp) so long 40–50 bp patterns do not receive a "
            "multi-nat transition discount over short TF motifs (default: enabled)."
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
        "--min-snr",
        type=float,
        default=0.05,
        metavar="SNR",
        help=(
            "Minimum signal-to-noise ratio ||F||²_F / (4 * L * sigma2) for a motif "
            "to be included. Motifs below this threshold have templates too weak to "
            "discriminate signal from noise. Raise (e.g. --min-snr 0.25) to also "
            "exclude low-SNR repeat elements such as Alu. Default: 0.05."
        ),
    )
    ann.add_argument(
        "--min-mean-ic",
        type=float,
        default=0.4,
        metavar="BITS",
        help=(
            "Minimum mean PWM information content (bits) required for a motif to be "
            "included. Filters out diffuse, unmatchable low-IC patterns while keeping "
            "true TF motifs. Set to 0.0 to disable. Default: 0.4."
        ),
    )
    ann.add_argument(
        "--min-seqlet-cosine",
        type=float,
        default=0.4,
        metavar="COS",
        help=(
            "Minimum median hypothetical cosine similarity between a motif's "
            "TF-MoDISco seqlet windows and its template. Filters incoherent noise "
            "clusters. Set to 0.0 to disable. Default: 0.4."
        ),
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
        default="window_t",
        help=(
            "Emission likelihood model: 'window_t' (default: exact closed-form "
            "multivariate window Student-t marginalizing both positive amplitude and "
            "window noise scale), 'gaussian_bayes' (shared-variance Gaussian marginal "
            "likelihood), 'student_t' (per-position Student-t with Log-Normal prior "
            "on alpha > 0), or 'gaussian' (legacy plug-in MLE)."
        ),
    )
    ann.add_argument(
        "--attr-mode",
        choices=VALID_ATTR_MODES,
        default="projected",
        help=(
            "Attribution channel representation: 'projected' (default: OHE-masked "
            "contrib_scores matching Fi-NeMo and compatible with --attr-bw), 'adaptive' "
            "(recommended opt-in for PRO-cap and other assays with ultra-short L <= 5 "
            "motifs when 4-channel DeepLIFT/SHAP .npz inputs are available: uses 4-channel "
            "hybrid scoring for motifs with length <= --short-motif-max-len and projected "
            "for longer motifs under a shared projected background, falling back to "
            "'projected' on 1-channel BigWig inputs), 'hybrid' (projected CWM + hypothetical "
            "channels for all motifs; requires --attr/--ohe), or 'hypothetical' (full "
            "4-channel hypothetical contributions; requires --attr/--ohe)."
        ),
    )
    ann.add_argument(
        "--short-motif-max-len",
        type=int,
        default=5,
        metavar="BP",
        help=(
            "Maximum trimmed motif length (bp) scored with 4-channel hybrid attributions "
            "under --attr-mode adaptive (default: 5; targets ultra-short elements such as "
            "4–5 bp Initiator motifs while keeping longer motifs on projected attributions)."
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
        "--window-t-df",
        type=float,
        default=12.0,
        metavar="NU",
        help=(
            "Degrees of freedom (nu > 0) for --emission-model window_t "
            "(default: 12.0; lower values penalize low-cosine outliers more strongly, "
            "larger values approach gaussian_bayes)."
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
        help="Projected-channel weight in (0, 1) for --attr-mode hybrid and adaptive.",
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
        "--seqlet-exponent",
        type=float,
        default=0.5,
        metavar="EXP",
        help=(
            "Power exponent applied to smoothed TF-MoDISco seqlet counts under "
            "--prior-mode seqlet (default: 0.5; sublinear weighting rebalances "
            "dominant vs. moderate-count motifs across multi-TF assays; use 1.0 "
            "for linear seqlet counts)."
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
        default=65.0,
        metavar="Q",
        help=(
            "Empirical background quantile in (0, 100) used to calibrate active-region "
            "noise scale for window_t, gaussian_bayes, and two_state background "
            "(default: 65.0; higher values call fewer, stricter hits)."
        ),
    )
    ann.add_argument(
        "--active-bg-floor-frac",
        type=float,
        default=0.25,
        metavar="FRAC",
        help=(
            "Minimum active-background variance floor relative to median seqlet residual "
            "variance (default: 0.25). Prevents sparse single-TF ChIP-seq peaks whose "
            "flanks are >90%% near-zero from collapsing the active noise scale."
        ),
    )
    ann.add_argument(
        "--informative-ic-threshold",
        type=float,
        default=0.5,
        metavar="BITS",
        help="Per-column IC threshold used by --min-informative-cols.",
    )
    _add_region_args(ann, purpose="genomic coordinate export or --attr-bw extraction")
    ann.add_argument(
        "--output-genomic",
        default=None,
        metavar="GENOMIC_TSV",
        help=(
            "Optional genomic-coordinate TSV (plain or .tsv.gz) output; "
            "requires --regions-npz or --regions-bed."
        ),
    )
    ann.add_argument(
        "--output-bed",
        default=None,
        metavar="HITS_BED",
        help=(
            "Optional UCSC BED6 (plain or .bed.gz) output; requires --regions-npz or --regions-bed."
        ),
    )
    ann.add_argument(
        "--deduplicate",
        choices=VALID_DEDUP_MODES,
        default="exact",
        help=(
            "Overlapping-peak deduplication mode for --output-genomic / --output-bed: "
            "'exact' (default, Fi-NeMo hits_unique semantics), 'same_motif', "
            "'any_overlap' (0%% genome-wide overlap), or 'none'."
        ),
    )
    ann.add_argument(
        "--posteriors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Compute exact semi-Markov forward–backward posterior probabilities "
            "(posterior_prob and motif_occupancy) for every called hit and append "
            "them to the output TSVs (default: enabled; pass --no-posteriors to skip)."
        ),
    )
    ann.add_argument(
        "--min-posterior",
        type=float,
        default=0.0,
        metavar="PROB",
        help=(
            "Minimum exact hit posterior probability in [0, 1] required to retain a "
            "called motif instance (default: 0.0; filter post-hoc or pass e.g. 0.5 "
            "for higher precision / lower null FPR). Values > 0 auto-enable --posteriors."
        ),
    )
    ann.add_argument(
        "--min-occupancy",
        type=float,
        default=0.0,
        metavar="PROB",
        help=(
            "Minimum mean per-position any-motif posterior occupancy (motif_occupancy) "
            "in [0, 1] required to retain a called hit (default: 0.0; pass e.g. 0.8 "
            "to filter background noise while preserving split-mass palindromes/paralogs). "
            "Values > 0 auto-enable --posteriors."
        ),
    )
    ann.add_argument(
        "--alpha-prior",
        choices=("seqlet", "half_normal"),
        default="half_normal",
        help=(
            "Amplitude prior family for --emission-model window_t and gaussian_bayes: "
            "'half_normal' (default: zero-centered half-normal with seqlet RMS scale) "
            "or 'seqlet' (truncated normal centered at seqlet median alpha_mu)."
        ),
    )


def _filter_motifs(
    args: argparse.Namespace,
    motifs: list[Motif],
    decode_motifs: list[Motif],
    calib_motifs: list[Motif],
    calib_windows: list[tuple[Motif, np.ndarray]],
    sigma2_raw: np.ndarray,
    sigma2_floored: np.ndarray,
) -> tuple[list[Motif], list[Motif], list[Motif], np.ndarray, np.ndarray]:
    """Filter motifs on trimmed core spans using SNR, mean IC, informative cols, and coherence."""
    snr = np.array(
        [m.cwm_sq_norm / (4.0 * m.length * s) for m, s in zip(decode_motifs, sigma2_floored)]
    )
    ic_tracks = [information_content(m.pwm) for m in decode_motifs]
    mean_ic = np.array([ic.mean() for ic in ic_tracks])
    informative_cols = np.array([(ic >= args.informative_ic_threshold).sum() for ic in ic_tracks])
    seqlet_coherence = fit_seqlet_coherence(calib_motifs, calib_windows)
    keep_mask = (
        (snr >= args.min_snr)
        & (mean_ic >= args.min_mean_ic)
        & (informative_cols >= args.min_informative_cols)
        & (seqlet_coherence >= args.min_seqlet_cosine)
    )
    if not keep_mask.all():
        n_dropped = int((~keep_mask).sum())
        if args.verbose:
            print(
                "  Dropping "
                f"{n_dropped}/{len(decode_motifs)} motif(s) failing quality filters "
                f"(SNR < {args.min_snr}: {int((snr < args.min_snr).sum())}, "
                f"mean IC < {args.min_mean_ic}: {int((mean_ic < args.min_mean_ic).sum())}, "
                f"informative cols < {args.min_informative_cols}: "
                f"{int((informative_cols < args.min_informative_cols).sum())}, "
                f"seqlet cosine < {args.min_seqlet_cosine}: "
                f"{int((seqlet_coherence < args.min_seqlet_cosine).sum())}).",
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

    return motifs, decode_motifs, calib_motifs, sigma2_raw, sigma2_floored


def _calibrate_emission_params(
    args: argparse.Namespace,
    bg_proj_windows: list[np.ndarray],
    decode_motifs: list[Motif],
    calib_motifs: list[Motif],
    calib_windows: list[tuple[Motif, np.ndarray]],
    bg_windows: list[np.ndarray],
    sigma2_raw: np.ndarray,
    sigma2_floored: np.ndarray,
    sigma2_bg_raw: float,
    sigma2_bg_floored: float,
) -> tuple[
    np.ndarray,
    float,
    float | None,
    float | None,
    float | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Calibrate noise scales and empirical amplitude priors for the chosen emission model."""
    if args.emission_model == "gaussian":
        sigma2_bg_quiet = (
            max(min(sigma2_bg_raw, sigma2_bg_floored), 1e-12)
            if args.background_model == "two_state"
            else None
        )
        return sigma2_floored, sigma2_bg_floored, None, sigma2_bg_quiet, None, None, None

    alpha_prior = getattr(args, "alpha_prior", "half_normal")
    if args.emission_model == "student_t":
        prior_fit_mode = "log_normal"
    elif alpha_prior == "half_normal":
        prior_fit_mode = "half_normal"
    else:
        prior_fit_mode = "normal"
    alpha_mu, alpha_sigma = fit_alpha_priors(calib_motifs, calib_windows, mode=prior_fit_mode)
    sigma2_dof3 = sigma2_raw * (4.0 / 3.0)

    active_bg_floor_frac = getattr(args, "active_bg_floor_frac", 0.25)
    if args.emission_model == "student_t" and args.background_model == "single":
        sigma2_bg = fit_student_t_scale(bg_windows, sigma2_dof3, dof=3.0, floor_frac=0.05)
        sigma2_bg_proj = fit_student_t_scale(bg_proj_windows, sigma2_raw, dof=1.0, floor_frac=0.05)
    else:
        sigma2_bg = fit_active_bg_scale(
            bg_windows,
            sigma2_dof3,
            dof=3.0,
            quantile=args.active_bg_quantile,
            floor_frac=active_bg_floor_frac,
        )
        sigma2_bg_proj = fit_active_bg_scale(
            bg_proj_windows,
            sigma2_raw,
            dof=1.0,
            quantile=args.active_bg_quantile,
            floor_frac=active_bg_floor_frac,
        )

    sigma2_bg_quiet: float | None = None
    sigma2_bg_quiet_proj: float | None = None
    if args.background_model == "two_state":
        quiet_hyp = fit_student_t_scale(bg_windows, dof=3.0)
        quiet_proj = fit_student_t_scale(bg_proj_windows, dof=1.0)
        sigma2_bg_quiet = max(min(quiet_hyp, sigma2_bg), 1e-12)
        sigma2_bg_quiet_proj = max(min(quiet_proj, sigma2_bg_proj), 1e-12)

    sigma2 = np.full(len(decode_motifs), sigma2_bg, dtype=np.float64)
    return (
        sigma2,
        sigma2_bg,
        sigma2_bg_proj,
        sigma2_bg_quiet,
        sigma2_bg_quiet_proj,
        alpha_mu,
        alpha_sigma,
    )


def _prepend_first_batch(
    first_batch: AttributionBatch,
    rest: Iterator[AttributionBatch],
) -> Iterator[AttributionBatch]:
    """Yield *first_batch* then release its reference before iterating *rest*."""
    yield first_batch
    del first_batch
    yield from rest


def _run_annotate(args: argparse.Namespace) -> None:
    verbose = args.verbose
    t_total = time.perf_counter()
    pattern_groups = tuple(args.pattern_groups)
    indices = np.array(args.indices) if args.indices is not None else None

    attr_bw = getattr(args, "attr_bw", None)
    fasta = getattr(args, "fasta", None)
    regions_npz = getattr(args, "regions_npz", None)
    regions_bed = getattr(args, "regions_bed", None)
    region_width = getattr(args, "region_width", None)
    crop_offset_arg = getattr(args, "crop_offset", None)
    output_genomic = getattr(args, "output_genomic", None)
    output_bed = getattr(args, "output_bed", None)
    dedup_mode = getattr(args, "deduplicate", "exact")
    min_posterior = float(getattr(args, "min_posterior", 0.0))
    if not (0.0 <= min_posterior <= 1.0):
        raise ValueError(f"--min-posterior must be in [0, 1]; got {min_posterior}")
    min_occupancy = float(getattr(args, "min_occupancy", 0.0))
    if not (0.0 <= min_occupancy <= 1.0):
        raise ValueError(f"--min-occupancy must be in [0, 1]; got {min_occupancy}")
    seqlet_exponent = float(getattr(args, "seqlet_exponent", 0.5))
    if seqlet_exponent < 0.0:
        raise ValueError(f"--seqlet-exponent must be non-negative; got {seqlet_exponent}")
    window_t_df = float(getattr(args, "window_t_df", 12.0))
    if window_t_df <= 0.0:
        raise ValueError(f"--window-t-df must be positive; got {window_t_df}")

    compute_posteriors = (
        bool(getattr(args, "posteriors", True)) or min_posterior > 0.0 or min_occupancy > 0.0
    )

    has_npz = args.attr is not None or args.ohe is not None
    has_bw = attr_bw is not None or fasta is not None
    if has_npz and has_bw:
        raise ValueError("Provide either --attr/--ohe or --attr-bw/--fasta, not both")
    if not has_npz and not has_bw:
        raise ValueError("Provide attribution inputs via --attr/--ohe or --attr-bw/--fasta")
    if has_npz and (args.attr is None or args.ohe is None):
        raise ValueError("Provide both --attr and --ohe together")
    if has_bw:
        if attr_bw is None or fasta is None:
            raise ValueError("Provide both --attr-bw and --fasta together")
        if args.attr_mode not in ("projected", "adaptive"):
            raise ValueError(
                "--attr-bw provides scalar observed-base attributions and only supports "
                f"--attr-mode projected or adaptive (got {args.attr_mode!r})"
            )
        if args.emission_model == "gaussian":
            raise ValueError(
                "--attr-bw requires --emission-model window_t, gaussian_bayes, or student_t "
                "(legacy 'gaussian' requires dense 4-channel hypothetical .npz inputs)"
            )
    if args.attr_mode == "adaptive" and args.emission_model not in ("window_t", "gaussian_bayes"):
        raise ValueError(
            "--attr-mode adaptive requires --emission-model window_t or gaussian_bayes "
            f"(got {args.emission_model!r})"
        )

    if regions_npz is not None and regions_bed is not None:
        raise ValueError("Provide either --regions-npz or --regions-bed, not both")
    if (has_bw or output_genomic is not None or output_bed is not None) and (
        regions_npz is None and regions_bed is None
    ):
        raise ValueError(
            "--attr-bw and --output-genomic / --output-bed require --regions-npz or --regions-bed"
        )

    t0 = time.perf_counter()
    _log_step(verbose, f"Loading motifs from {args.motifs} ...")
    motifs = load_motifs(args.motifs, pattern_groups=pattern_groups)
    if not motifs:
        print("No motifs found — check --pattern-groups.", file=sys.stderr)
        sys.exit(1)
    _log_step(verbose, f"  {len(motifs)} motifs loaded.", t0)

    t0 = time.perf_counter()
    _log_step(verbose, "Loading seqlet windows for sigma2 estimation ...")
    windows = load_seqlet_windows(args.motifs, motifs=motifs, pattern_groups=pattern_groups)
    _log_step(verbose, f"  {len(windows)} seqlet windows.", t0)

    t0 = time.perf_counter()
    use_compact_proj = (
        args.attr_mode == "projected" or (args.attr_mode == "adaptive" and has_bw)
    ) and args.emission_model != "gaussian"
    stream_batch_size_arg = int(getattr(args, "stream_batch_size", 0) or 0)
    eff_batch_size = stream_batch_size_arg if stream_batch_size_arg > 0 else None
    bw_region_intervals: dict[str, tuple[str, int]] | None = None
    bw_window_len: int | None = None
    bw_crop_offset: int | None = None
    fasta_index: dict[str, tuple[int, int, int, int]] | None = None
    n_total = 0
    seq_len = 0

    if has_bw:
        assert attr_bw is not None and fasta is not None
        bw_region_intervals, bw_window_len, bw_crop_offset = resolve_bigwig_region_layout(
            regions_npz=regions_npz,
            regions_bed=regions_bed,
            region_width=region_width,
            crop_width=args.crop_width,
            crop_offset=crop_offset_arg,
        )
        fasta_index = load_fasta_index(fasta)
        if eff_batch_size is not None:
            n_total = len(
                _select_bigwig_sids(
                    bw_region_intervals, indices=indices, max_examples=args.max_sequences
                )
            )
            seq_len = bw_window_len
    elif eff_batch_size is not None and indices is None:
        assert args.attr is not None and args.ohe is not None
        shape_a = peek_npz_shape(args.attr)
        if len(shape_a) == 3:
            n_raw, _, raw_len = shape_a
            n_total = (
                n_raw if args.max_sequences is None else min(n_raw, max(0, int(args.max_sequences)))
            )
            _, seq_len = _resolve_crop_bounds(raw_len, args.crop_width)

    streaming = (
        eff_batch_size is not None
        and n_total > eff_batch_size
        and not (has_npz and indices is not None)
    )

    single_batch: AttributionBatch | None = None
    bg_windows: list[np.ndarray]
    bg_proj_windows: list[np.ndarray]
    bg_freqs: np.ndarray

    if not streaming:
        if has_bw:
            assert attr_bw is not None and fasta is not None
            assert bw_region_intervals is not None and bw_window_len is not None
            assert bw_crop_offset is not None
            _log_step(
                verbose,
                f"Loading projected attribution maps from {attr_bw} + {fasta} "
                f"(window={bw_window_len}, crop_offset={bw_crop_offset}) ...",
            )
            single_batch = load_attribution_batch_from_bigwig(
                attr_bw,
                fasta,
                bw_region_intervals,
                window_len=bw_window_len,
                crop_offset=bw_crop_offset,
                indices=indices,
                max_examples=args.max_sequences,
                n_jobs=max(1, args.workers),
                projected_only=use_compact_proj,
                fasta_index=fasta_index,
            )
        else:
            assert args.attr is not None and args.ohe is not None
            _log_step(verbose, f"Loading attribution maps from {args.attr} / {args.ohe} ...")
            single_batch = load_attribution_batch(
                args.attr,
                args.ohe,
                indices=indices,
                max_examples=args.max_sequences,
                crop_width=args.crop_width,
                warn_projected=(args.attr_mode != "projected"),
                projected_only=use_compact_proj,
            )
        n_total = single_batch.n_sequences
        seq_len = single_batch.seq_len
        bg_windows = sample_bg_windows(single_batch)
        bg_proj_windows = (
            [] if args.emission_model == "gaussian" else sample_projected_bg_windows(single_batch)
        )
        bg_freqs = (
            np.full(4, 0.25, dtype=np.float64)
            if args.uniform_bg_freqs
            else estimate_bg_freqs(single_batch)
        )
        _log_step(verbose, f"  {n_total} sequences (len={seq_len}).", t0)
    else:
        assert eff_batch_size is not None
        if has_bw:
            assert attr_bw is not None and fasta is not None
            assert bw_region_intervals is not None and bw_window_len is not None
            assert bw_crop_offset is not None
            _log_step(
                verbose,
                f"Streaming {n_total} sequences (len={seq_len}, batch_size={eff_batch_size}) "
                f"from {attr_bw} + {fasta}; sampling exact calibration background ...",
            )
            bg_windows, bg_proj_windows, bg_freqs = sample_calibration_from_bigwig(
                attr_bw,
                fasta,
                bw_region_intervals,
                window_len=bw_window_len,
                crop_offset=bw_crop_offset,
                indices=indices,
                max_examples=args.max_sequences,
                n_jobs=max(1, args.workers),
                compute_bg_freqs=not args.uniform_bg_freqs,
                fasta_index=fasta_index,
            )
            _log_step(verbose, "  exact calibration background sampled.", t0)
        else:
            assert args.attr is not None and args.ohe is not None
            _log_step(
                verbose,
                f"Streaming {n_total} sequences (len={seq_len}, batch_size={eff_batch_size}) "
                f"from {args.attr} / {args.ohe}; sampling exact calibration background ...",
            )
            bg_windows, bg_proj_windows, bg_freqs = sample_calibration_from_npz(
                args.attr,
                args.ohe,
                max_examples=args.max_sequences,
                crop_width=args.crop_width,
                projected_only=use_compact_proj,
                compute_bg_freqs=not args.uniform_bg_freqs,
            )
            _log_step(verbose, "  exact calibration background sampled.", t0)

    t_calib = time.perf_counter()
    _log_step(verbose, "Trimming motifs and estimating parameters ...")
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
            motifs, windows, spans=decode_spans
        )
    else:
        calib_motifs, calib_windows, calib_spans = make_sigma2_calibration_inputs(
            motifs, windows, threshold=args.sigma2_cwm_trim_threshold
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

    sigma2_bg_raw = fit_sigma2_bg(bg_windows)
    sigma2_bg_floored, sigma2_floored = apply_sigma2_floor(
        sigma2_raw, sigma2_bg_raw, floor_frac=args.sigma2_floor_frac
    )

    motifs, decode_motifs, calib_motifs, sigma2_raw, sigma2_floored = _filter_motifs(
        args, motifs, decode_motifs, calib_motifs, calib_windows, sigma2_raw, sigma2_floored
    )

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
        uniq_lens, uniq_counts = np.unique(decode_lengths, return_counts=True)
        len_dist = (
            ", ".join(f"{int(length)}:{int(c)}" for length, c in zip(uniq_lens, uniq_counts))
            or "none"
        )
        print(
            "  decoder motif spans: "
            f"{n_decode_trimmed}/{len(decode_motifs)} trimmed at "
            f"{args.decode_cwm_trim_threshold:g}; "
            f"length min/median/max="
            f"{decode_lengths.min()}/{np.median(decode_lengths):.1f}/{decode_lengths.max()}; "
            f"unique lengths ({len(uniq_lens)})="
            f"{len_dist}; "
            f"trim source contrib_scores={n_contrib_kept}, "
            f"hypothetical_fallback={len(decode_motifs) - n_contrib_kept}",
            flush=True,
        )

    (
        sigma2,
        sigma2_bg,
        sigma2_bg_proj,
        sigma2_bg_quiet,
        sigma2_bg_quiet_proj,
        alpha_mu,
        alpha_sigma,
    ) = _calibrate_emission_params(
        args,
        bg_proj_windows,
        decode_motifs,
        calib_motifs,
        calib_windows,
        bg_windows,
        sigma2_raw,
        sigma2_floored,
        sigma2_bg_raw,
        sigma2_bg_floored,
    )

    if args.revcomp:
        decode_motifs = expand_revcomp_motifs(decode_motifs)
        sigma2 = np.repeat(sigma2, 2)
        if alpha_mu is not None and alpha_sigma is not None:
            alpha_mu = np.repeat(alpha_mu, 2)
            alpha_sigma = np.repeat(alpha_sigma, 2)

    del windows, calib_windows, bg_windows, bg_proj_windows

    trans_motif = make_trans_motif(
        decode_motifs,
        expected_gap=args.expected_gap,
        prior_mode=args.prior_mode,
        seqlet_exponent=seqlet_exponent,
    )
    params = HMMParams(sigma2=sigma2, sigma2_bg=sigma2_bg, trans_motif=trans_motif)
    params.validate(K=len(decode_motifs))
    proj_scale_str = f"  sigma2_bg_proj={sigma2_bg_proj:.4g}" if sigma2_bg_proj is not None else ""
    model_str = (
        f"{args.emission_model}(nu={window_t_df:g})"
        if args.emission_model == "window_t"
        else args.emission_model
    )
    _log_step(
        verbose,
        f"  model={model_str} attr_mode={args.attr_mode} "
        f"bg={args.background_model} prior={args.prior_mode} "
        f"states={len(decode_motifs)} (revcomp={args.revcomp})  "
        f"sigma2 range [{float(np.min(sigma2)):.4g}, {float(np.max(sigma2)):.4g}]  "
        f"sigma2_bg={sigma2_bg:.4g}{proj_scale_str}  "
        f"bg_freqs=[{', '.join(f'{x:.3f}' for x in bg_freqs)}]",
        t_calib,
    )

    seq_weight_cap_len = args.seq_weight_cap_len if args.seq_weight_cap_len > 0.0 else None
    decoder = ViterbiDecoder(
        decode_motifs,
        trans_motif,
        bg_freqs=bg_freqs,
        pwm_pseudocount=args.pwm_pseudocount,
        seq_weight_cap_len=seq_weight_cap_len,
        background_model=args.background_model,
        expected_quiet_len=args.expected_quiet_len,
        expected_active_len=args.expected_active_len,
        length_neutral_transitions=args.length_neutral_transitions,
    )

    # Prepare genomic hit collector up front so streaming batches can project & drop Annotations
    genomic_collector: GenomicHitCollector | None = None
    genomic_crop_offset = 0
    if output_genomic is not None or output_bed is not None:
        if regions_npz is not None:
            region_intervals = (
                bw_region_intervals
                if bw_region_intervals is not None
                else load_region_intervals(regions_npz)
            )
            peak_names = load_region_peak_names(regions_npz)
        else:
            assert regions_bed is not None
            region_intervals = (
                bw_region_intervals
                if bw_region_intervals is not None
                else load_region_intervals_bed(regions_bed, region_width=region_width)
            )
            peak_names = load_region_peak_names(regions_bed)

        if bw_crop_offset is not None:
            genomic_crop_offset = bw_crop_offset
        elif crop_offset_arg is not None:
            genomic_crop_offset = int(crop_offset_arg)
        elif args.crop_width is not None:
            assert args.attr is not None
            raw_len = peek_npz_seq_len(args.attr)
            genomic_crop_offset = (raw_len - args.crop_width) // 2
        else:
            genomic_crop_offset = 0

        genomic_collector = GenomicHitCollector(
            region_intervals,
            crop_offset=genomic_crop_offset,
            peak_names=peak_names,
            mode=dedup_mode,
        )

    batch_iter: Iterator[AttributionBatch]
    if not streaming:
        assert single_batch is not None
        batch_iter = _prepend_first_batch(single_batch, iter(()))
        del single_batch
    elif has_bw:
        assert attr_bw is not None and fasta is not None
        assert bw_region_intervals is not None and bw_window_len is not None
        assert bw_crop_offset is not None and eff_batch_size is not None
        batch_iter = iter_attribution_batches_from_bigwig(
            attr_bw,
            fasta,
            bw_region_intervals,
            window_len=bw_window_len,
            crop_offset=bw_crop_offset,
            batch_size=eff_batch_size,
            indices=indices,
            max_examples=args.max_sequences,
            n_jobs=max(1, args.workers),
            projected_only=use_compact_proj,
            fasta_index=fasta_index,
        )
    else:
        assert args.attr is not None and args.ohe is not None and eff_batch_size is not None
        batch_iter = iter_attribution_batches(
            args.attr,
            args.ohe,
            batch_size=eff_batch_size,
            indices=indices,
            max_examples=args.max_sequences,
            crop_width=args.crop_width,
            warn_projected=(args.attr_mode != "projected"),
            projected_only=use_compact_proj,
        )

    t_decode = time.perf_counter()
    n_batches = 0
    with (
        AnnotationWriter(
            args.output,
            include_posteriors=compute_posteriors,
            include_metrics=True,
        ) as writer,
        tqdm(total=n_total, desc="Annotating", unit="seq", disable=not verbose) as pbar,
    ):
        for batch in batch_iter:
            n_batches += 1
            if args.chunk_size is not None:
                chunk_size = args.chunk_size
            elif args.workers > 1:
                n_tasks = 4 * args.workers
                chunk_size = max(32, min(256, (batch.n_sequences + n_tasks - 1) // n_tasks))
            else:
                chunk_size = 250

            batch_results = decoder.annotate_batch(
                batch,
                sigma2=sigma2,
                sigma2_bg=sigma2_bg,
                bg_freqs=bg_freqs,
                filter_negative_alpha=not args.keep_negative_alpha,
                min_alpha=args.min_alpha,
                seq_weight=args.seq_weight,
                pwm_pseudocount=args.pwm_pseudocount,
                seq_weight_cap_len=seq_weight_cap_len,
                emission_model=args.emission_model,
                attr_mode=args.attr_mode,
                alpha_mu=alpha_mu,
                alpha_sigma=alpha_sigma,
                student_t_df=args.student_t_df,
                window_t_df=window_t_df,
                hybrid_proj_weight=args.hybrid_proj_weight,
                short_motif_max_len=int(getattr(args, "short_motif_max_len", 5)),
                sigma2_bg_proj=sigma2_bg_proj,
                sigma2_bg_quiet=sigma2_bg_quiet,
                sigma2_bg_quiet_proj=sigma2_bg_quiet_proj,
                n_workers=args.workers,
                chunk_size=chunk_size,
                progress_cb=pbar.update,
                compute_posteriors=compute_posteriors,
            )
            del batch
            if min_posterior > 0.0 or min_occupancy > 0.0:
                batch_results = [
                    (
                        sid,
                        [
                            a
                            for a in anns
                            if (
                                min_posterior <= 0.0
                                or (
                                    a.posterior_prob is not None
                                    and a.posterior_prob >= min_posterior
                                )
                            )
                            and (
                                min_occupancy <= 0.0
                                or (
                                    a.motif_occupancy is not None
                                    and a.motif_occupancy >= min_occupancy
                                )
                            )
                        ],
                    )
                    for sid, anns in batch_results
                ]

            writer.write_batch(batch_results)
            if genomic_collector is not None:
                genomic_collector.add_batch(batch_results)
            del batch_results
        total_anns = writer.n_written

    if verbose:
        dt_decode = time.perf_counter() - t_decode
        rate = n_total / dt_decode if dt_decode > 0 else 0.0
        batch_note = f" across {n_batches} batches" if streaming else ""
        _log_step(
            verbose,
            f"  {total_anns} annotations across {n_total} sequences{batch_note} "
            f"({rate:.1f} seq/s) -> {args.output}.",
            t_decode,
        )

    t_write = time.perf_counter()
    if genomic_collector is not None:
        genomic_hits = genomic_collector.finalize()
        _log_step(
            verbose,
            f"  projected {genomic_collector.n_raw} genomic hits -> {len(genomic_hits)} "
            f"(deduplicate={dedup_mode}, crop_offset={genomic_crop_offset})",
        )
        if output_genomic is not None:
            _log_step(verbose, f"Writing {output_genomic} ...")
            write_genomic_hits_tsv(
                output_genomic,
                genomic_hits,
                include_posteriors=compute_posteriors,
                include_metrics=True,
            )
        if output_bed is not None:
            _log_step(verbose, f"Writing {output_bed} ...")
            write_genomic_hits_bed(output_bed, genomic_hits)

    if verbose:
        print(
            f"Done. [post-write {time.perf_counter() - t_write:.2f}s, "
            f"total {time.perf_counter() - t_total:.2f}s, "
            f"parent peak RSS {_peak_rss_mb():.1f} MiB]",
            flush=True,
        )
