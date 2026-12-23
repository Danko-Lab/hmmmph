"""``hmmmph annotate`` subcommand: CLI flags, motif filtering, calibration, and decoding."""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from tqdm import tqdm

from hmmmph.calibration import make_sigma2_calibration_inputs
from hmmmph.cli.common import (
    _add_common_dataset_args,
    _add_region_args,
    _log_step,
    _peak_rss_mb,
    _positive_int,
)
from hmmmph.emission import VALID_ATTR_MODES, VALID_EMISSION_MODELS, information_content
from hmmmph.io import (
    VALID_DEDUP_MODES,
    deduplicate_genomic_hits,
    load_attribution_batch,
    load_attribution_batch_from_bigwig,
    load_motifs,
    load_region_intervals,
    load_region_intervals_bed,
    load_region_peak_names,
    load_seqlet_windows,
    peek_npz_seq_len,
    project_annotations_to_genome,
    resolve_bigwig_region_layout,
    trim_motifs_by_contrib_scores,
    write_annotations,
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
from hmmmph.viterbi import VALID_BACKGROUND_MODELS, ViterbiDecoder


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
        default="projected",
        help=(
            "Attribution channel representation: 'projected' (default: OHE-masked "
            "contrib_scores matching Fi-NeMo and compatible with --attr-bw), 'hybrid' "
            "(projected CWM + hypothetical channels; requires --attr/--ohe), or "
            "'hypothetical' (full 4-channel hypothetical contributions; requires --attr/--ohe)."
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
        default=85.0,
        metavar="Q",
        help=(
            "Empirical background quantile in (0, 100) used to calibrate active-region "
            "noise scale for gaussian_bayes and two_state background (default: 85.0; "
            "higher values call fewer, stronger hits)."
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
        default=False,
        help=(
            "Compute exact semi-Markov forward–backward posterior probabilities "
            "(posterior_prob and motif_occupancy) for every called hit and append "
            "them to the output TSVs."
        ),
    )
    ann.add_argument(
        "--min-posterior",
        type=float,
        default=0.0,
        metavar="PROB",
        help=(
            "Minimum exact hit posterior probability in [0, 1] required to retain a "
            "called motif instance. Values > 0 automatically enable --posteriors."
        ),
    )
    ann.add_argument(
        "--min-occupancy",
        type=float,
        default=0.0,
        metavar="PROB",
        help=(
            "Minimum mean per-position any-motif posterior occupancy (motif_occupancy) "
            "in [0, 1] required to retain a called hit. Preserves paralog/shift-ambiguous "
            "strong sites while filtering background-borderline calls. Values > 0 "
            "automatically enable --posteriors."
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
    attr_batch: AttributionBatch,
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

    prior_fit_mode = "log_normal" if args.emission_model == "student_t" else "normal"
    alpha_mu, alpha_sigma = fit_alpha_priors(calib_motifs, calib_windows, mode=prior_fit_mode)
    sigma2_dof3 = sigma2_raw * (4.0 / 3.0)
    bg_proj_windows = sample_projected_bg_windows(attr_batch)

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
    compute_posteriors = (
        bool(getattr(args, "posteriors", False)) or min_posterior > 0.0 or min_occupancy > 0.0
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
        if args.attr_mode != "projected":
            raise ValueError(
                "--attr-bw provides scalar observed-base attributions and only supports "
                f"--attr-mode projected (got {args.attr_mode!r})"
            )
        if args.emission_model == "gaussian":
            raise ValueError(
                "--attr-bw requires --emission-model gaussian_bayes or student_t "
                "(legacy 'gaussian' requires dense 4-channel hypothetical .npz inputs)"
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
    use_compact_proj = args.attr_mode == "projected" and args.emission_model != "gaussian"
    bw_region_intervals: dict[str, tuple[str, int]] | None = None
    bw_crop_offset: int | None = None
    if has_bw:
        assert attr_bw is not None and fasta is not None
        bw_region_intervals, bw_window_len, bw_crop_offset = resolve_bigwig_region_layout(
            regions_npz=regions_npz,
            regions_bed=regions_bed,
            region_width=region_width,
            crop_width=args.crop_width,
            crop_offset=crop_offset_arg,
        )
        _log_step(
            verbose,
            f"Loading projected attribution maps from {attr_bw} + {fasta} "
            f"(window={bw_window_len}, crop_offset={bw_crop_offset}) ...",
        )
        attr_batch = load_attribution_batch_from_bigwig(
            attr_bw,
            fasta,
            bw_region_intervals,
            window_len=bw_window_len,
            crop_offset=bw_crop_offset,
            indices=indices,
            max_examples=args.max_sequences,
            n_jobs=max(1, args.workers),
            projected_only=use_compact_proj,
        )
    else:
        assert args.attr is not None and args.ohe is not None
        _log_step(verbose, f"Loading attribution maps from {args.attr} / {args.ohe} ...")
        attr_batch = load_attribution_batch(
            args.attr,
            args.ohe,
            indices=indices,
            max_examples=args.max_sequences,
            crop_width=args.crop_width,
            warn_projected=(args.attr_mode != "projected"),
            projected_only=use_compact_proj,
        )
    _log_step(verbose, f"  {attr_batch.n_sequences} sequences (len={attr_batch.seq_len}).", t0)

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

    bg_windows = sample_bg_windows(attr_batch)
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
        attr_batch,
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

    bg_freqs = (
        np.full(4, 0.25, dtype=np.float64)
        if args.uniform_bg_freqs
        else estimate_bg_freqs(attr_batch)
    )
    trans_motif = make_trans_motif(
        decode_motifs, expected_gap=args.expected_gap, prior_mode=args.prior_mode
    )
    params = HMMParams(sigma2=sigma2, sigma2_bg=sigma2_bg, trans_motif=trans_motif)
    params.validate(K=len(decode_motifs))
    proj_scale_str = f"  sigma2_bg_proj={sigma2_bg_proj:.4g}" if sigma2_bg_proj is not None else ""
    _log_step(
        verbose,
        f"  model={args.emission_model} attr_mode={args.attr_mode} "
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

    if args.chunk_size is not None:
        chunk_size = args.chunk_size
    elif args.workers > 1:
        n_tasks = 4 * args.workers
        chunk_size = max(32, min(256, (attr_batch.n_sequences + n_tasks - 1) // n_tasks))
    else:
        chunk_size = 250

    t_decode = time.perf_counter()
    with tqdm(
        total=attr_batch.n_sequences, desc="Annotating", unit="seq", disable=not verbose
    ) as pbar:
        results = decoder.annotate_batch(
            attr_batch,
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
            hybrid_proj_weight=args.hybrid_proj_weight,
            sigma2_bg_proj=sigma2_bg_proj,
            sigma2_bg_quiet=sigma2_bg_quiet,
            sigma2_bg_quiet_proj=sigma2_bg_quiet_proj,
            n_workers=args.workers,
            chunk_size=chunk_size,
            progress_cb=pbar.update,
            compute_posteriors=compute_posteriors,
        )

    if min_posterior > 0.0 or min_occupancy > 0.0:
        results = [
            (
                sid,
                [
                    a
                    for a in anns
                    if (
                        min_posterior <= 0.0
                        or (a.posterior_prob is not None and a.posterior_prob >= min_posterior)
                    )
                    and (
                        min_occupancy <= 0.0
                        or (a.motif_occupancy is not None and a.motif_occupancy >= min_occupancy)
                    )
                ],
            )
            for sid, anns in results
        ]

    if verbose:
        total_anns = sum(len(a) for _, a in results)
        dt_decode = time.perf_counter() - t_decode
        rate = attr_batch.n_sequences / dt_decode if dt_decode > 0 else 0.0
        _log_step(
            verbose,
            f"  {total_anns} annotations across {attr_batch.n_sequences} sequences "
            f"({rate:.1f} seq/s).",
            t_decode,
        )

    t_write = time.perf_counter()
    _log_step(verbose, f"Writing {args.output} ...")
    write_annotations(args.output, results, include_posteriors=compute_posteriors)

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
            crop_offset = bw_crop_offset
        elif crop_offset_arg is not None:
            crop_offset = int(crop_offset_arg)
        elif args.crop_width is not None:
            assert args.attr is not None
            raw_len = peek_npz_seq_len(args.attr)
            crop_offset = (raw_len - args.crop_width) // 2
        else:
            crop_offset = 0

        raw_genomic = project_annotations_to_genome(
            results,
            region_intervals,
            crop_offset=crop_offset,
            peak_names=peak_names,
        )
        genomic_hits = deduplicate_genomic_hits(raw_genomic, mode=dedup_mode)
        _log_step(
            verbose,
            f"  projected {len(raw_genomic)} genomic hits -> {len(genomic_hits)} "
            f"(deduplicate={dedup_mode}, crop_offset={crop_offset})",
        )
        if output_genomic is not None:
            _log_step(verbose, f"Writing {output_genomic} ...")
            write_genomic_hits_tsv(
                output_genomic, genomic_hits, include_posteriors=compute_posteriors
            )
        if output_bed is not None:
            _log_step(verbose, f"Writing {output_bed} ...")
            write_genomic_hits_bed(output_bed, genomic_hits)

    if verbose:
        print(
            f"Done. [write {time.perf_counter() - t_write:.2f}s, "
            f"total {time.perf_counter() - t_total:.2f}s, "
            f"parent peak RSS {_peak_rss_mb():.1f} MiB]",
            flush=True,
        )
