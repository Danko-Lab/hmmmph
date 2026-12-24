"""``hmmmph report`` subcommand: CLI flags and report generation entrypoint."""

from __future__ import annotations

import argparse

import numpy as np

from hmmmph.cli.common import _add_common_dataset_args, _add_region_args, _positive_int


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
    rep.add_argument(
        "--attr",
        default=None,
        metavar="ATTR_NPZ",
        help=(
            "Optional attribution maps .npz (pair with --ohe) to compute seqlet recall, "
            "projected/hypothetical R^2, empirical Hit CWMs, and Hit-Seqlet CWM similarity."
        ),
    )
    rep.add_argument(
        "--ohe",
        default=None,
        metavar="OHE_NPZ",
        help="Optional one-hot sequence .npz (pair with --attr) for full QC metrics.",
    )
    rep.add_argument(
        "--attr-bw",
        default=None,
        metavar="ATTR_BW",
        help=(
            "Optional contribution score BigWig (pair with --fasta and "
            "--regions-bed / --regions-npz) for projected attribution QC metrics."
        ),
    )
    rep.add_argument(
        "--fasta",
        default=None,
        metavar="GENOME_FA",
        help="Optional reference genome FASTA (pair with --attr-bw) for BigWig attribution QC.",
    )

    _add_common_dataset_args(
        rep,
        trim_help="CWM trim threshold used to align TFModisco seqlets and Hit CWMs.",
    )

    rep.add_argument(
        "--tsv-dir",
        default=None,
        metavar="DIR",
        help=(
            "Optional directory to write companion Fi-NeMo-compatible TSV tables "
            "(motif_report.tsv and motif_occurrences.tsv)."
        ),
    )
    rep.add_argument(
        "--signal",
        default=None,
        metavar="SIGNAL_BW",
        help="Unstranded assay BigWig (e.g. ATAC-seq, DNase-seq) for metaplots.",
    )
    rep.add_argument(
        "--signal-plus",
        default=None,
        metavar="PLUS_BW",
        help="Plus-strand BigWig (pair with --signal-minus, e.g. PRO-cap, ChIP-seq, ChIP-nexus).",
    )
    rep.add_argument(
        "--signal-minus",
        default=None,
        metavar="MINUS_BW",
        help="Minus-strand BigWig (pair with --signal-plus, e.g. PRO-cap, ChIP-seq, ChIP-nexus).",
    )
    rep.add_argument(
        "--signal-npz",
        default=None,
        metavar="SIGNAL_NPZ",
        help=(
            "Pre-extracted per-sequence signal .npz: shape (n, N) or (n, 1, N) for "
            "unstranded assays, or (n, 2, N) [plus, minus] for stranded assays."
        ),
    )
    rep.add_argument(
        "--signal-npz-key",
        default=None,
        metavar="KEY",
        help="Array key inside --signal-npz (defaults to 'arr_0' or first key).",
    )
    _add_region_args(rep, purpose="BigWig metaplots or --attr-bw extraction")
    rep.add_argument(
        "--seqlet-offset",
        type=int,
        default=None,
        metavar="BP",
        help=(
            "Base-pair offset added to TF-MoDISco seqlet coordinates to align them "
            "with the evaluated attribution window (e.g. 250 for 500 bp ChromBPNet "
            "seqlets inside 1,000 bp peaks, or 300 for 400 bp BPNet ChIP-seq seqlets). "
            "Mutually exclusive with --seqlet-window."
        ),
    )
    rep.add_argument(
        "--seqlet-window",
        type=_positive_int,
        default=None,
        metavar="BP",
        help=(
            "Width (bp) of the centered TF-MoDISco seqlet window (e.g. 500 for "
            "ENCODE ChromBPNet ATAC/DNase or 400 for ENCODE BPNet TF ChIP-seq). "
            "Automatically sets seqlet offset to (eval_window - seqlet_window) // 2. "
            "Mutually exclusive with --seqlet-offset."
        ),
    )
    rep.add_argument(
        "--metaplot-flank",
        type=_positive_int,
        default=100,
        metavar="BP",
        help="Half-window flank (bp) around each hit center for metaplots.",
    )
    rep.add_argument(
        "--metaplot-max-hits",
        type=_positive_int,
        default=5000,
        metavar="N",
        help="Maximum hits sampled per motif when aggregating metaplots.",
    )
    rep.add_argument(
        "--signal-label",
        default=None,
        metavar="LABEL",
        help="Y-axis label for hit-centered signal metaplots.",
    )
    rep.add_argument(
        "--workers",
        type=_positive_int,
        default=4,
        metavar="N",
        help="Threads used for BigWig metaplot I/O via figwig (default: 4).",
    )


def _run_report(args: argparse.Namespace) -> None:
    from hmmmph.report import write_report

    indices = np.array(args.indices, dtype=int) if args.indices is not None else None
    if args.verbose:
        print(f"Generating report from {args.annotations} ...", flush=True)
    write_report(
        annotations_path=args.annotations,
        motifs_path=args.motifs,
        output_path=args.output,
        pattern_groups=tuple(args.pattern_groups),
        n_seqs_total=args.n_seqs,
        attr_path=args.attr,
        ohe_path=args.ohe,
        attr_bw=args.attr_bw,
        fasta_path=args.fasta,
        indices=indices,
        max_sequences=args.max_sequences,
        crop_width=args.crop_width,
        decode_cwm_trim_threshold=args.decode_cwm_trim_threshold,
        signal_bw=args.signal,
        signal_plus_bw=args.signal_plus,
        signal_minus_bw=args.signal_minus,
        signal_npz=args.signal_npz,
        signal_npz_key=args.signal_npz_key,
        regions_npz=args.regions_npz,
        regions_bed=args.regions_bed,
        region_width=args.region_width,
        crop_offset=args.crop_offset,
        seqlet_offset=args.seqlet_offset,
        seqlet_window=args.seqlet_window,
        metaplot_flank=args.metaplot_flank,
        metaplot_max_hits=args.metaplot_max_hits,
        signal_label=args.signal_label,
        tsv_dir=args.tsv_dir,
        n_jobs=args.workers,
        verbose=args.verbose,
    )
    if args.verbose:
        print(f"Report written to {args.output}", flush=True)
