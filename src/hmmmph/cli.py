"""Command-line interface for hmmmph."""

from __future__ import annotations

import argparse
import sys

import numpy as np
from tqdm import tqdm

from hmmmph.io import load_attribution_maps, load_motifs, load_seqlet_windows, write_annotations
from hmmmph.params import HMMParams, fit_sigma2, fit_sigma2_bg, make_trans_motif
from hmmmph.viterbi import annotate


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
    attr_maps = load_attribution_maps(args.attr, args.ohe, indices=indices)
    if verbose:
        print(f"  {len(attr_maps)} sequences.", flush=True)

    if verbose:
        print("Estimating parameters ...", flush=True)
    sigma2 = fit_sigma2(motifs, windows)
    bg_windows = _sample_bg_windows(attr_maps)
    sigma2_bg = fit_sigma2_bg(bg_windows)
    trans_motif = make_trans_motif(motifs, expected_gap=args.expected_gap)

    params = HMMParams(sigma2=sigma2, sigma2_bg=sigma2_bg, trans_motif=trans_motif)
    params.validate(K=len(motifs))
    if verbose:
        print(
            f"  sigma2 range [{sigma2.min():.4g}, {sigma2.max():.4g}]  sigma2_bg={sigma2_bg:.4g}",
            flush=True,
        )

    filter_neg = not args.keep_negative_alpha

    results = []
    for i, am in enumerate(tqdm(attr_maps, desc="Annotating", unit="seq", disable=not verbose)):
        seq_id = str(indices[i]) if indices is not None else str(i)
        anns = annotate(
            am,
            motifs,
            trans_motif=trans_motif,
            sigma2=sigma2,
            sigma2_bg=sigma2_bg,
            filter_negative_alpha=filter_neg,
        )
        results.append((seq_id, anns))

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
