"""Shared CLI helpers, resource reporting, and common dataset argument builders."""

from __future__ import annotations

import argparse
import resource
import sys
import time


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def _peak_rss_mb() -> float:
    """Return the current process peak RSS in MiB."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _log_step(verbose: bool, msg: str, t0: float | None = None) -> None:
    if not verbose:
        return
    if t0 is None:
        print(msg, flush=True)
    else:
        print(
            f"{msg} [{time.perf_counter() - t0:.2f}s, peak RSS {_peak_rss_mb():.1f} MiB]",
            flush=True,
        )


def _add_common_dataset_args(
    parser: argparse.ArgumentParser,
    *,
    trim_help: str,
) -> None:
    """Register dataset slicing, trimming, and verbosity flags shared by subcommands."""
    parser.add_argument(
        "--pattern-groups",
        nargs="+",
        default=["pos_patterns", "neg_patterns"],
        metavar="GROUP",
        help="HDF5 group names to load motifs from.",
    )
    parser.add_argument(
        "--indices",
        nargs="+",
        type=int,
        default=None,
        metavar="IDX",
        help="Subset of example indices (0-based). Processes all if omitted.",
    )
    parser.add_argument(
        "--max-sequences",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Optional leading sequence cap when loading input .npz archives or regions.",
    )
    parser.add_argument(
        "--crop-width",
        type=_positive_int,
        default=None,
        metavar="W",
        help=(
            "Optional central crop width (e.g. 1000 for 2114 bp regions) matching "
            "the window used by TFModisco seqlets."
        ),
    )
    parser.add_argument(
        "--decode-cwm-trim-threshold",
        type=float,
        default=0.3,
        metavar="FRAC",
        help=trim_help,
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print progress messages to stdout.",
    )


def _add_region_args(parser: argparse.ArgumentParser, *, purpose: str) -> None:
    """Register genomic region anchor flags shared by ``annotate`` and ``report``."""
    parser.add_argument(
        "--regions-npz",
        default=None,
        metavar="REGIONS_NPZ",
        help=f"Fi-NeMo regions.npz providing (chr, start) genomic anchors for {purpose}.",
    )
    parser.add_argument(
        "--regions-bed",
        default=None,
        metavar="REGIONS_BED",
        help=f"BED or narrowPeak(.gz) file providing (chr, start) anchors for {purpose}.",
    )
    parser.add_argument(
        "--region-width",
        type=_positive_int,
        default=None,
        metavar="W",
        help=(
            "Optional region width (e.g. 2114) to center summit-based --regions-bed "
            "intervals around their peak summit."
        ),
    )
    parser.add_argument(
        "--crop-offset",
        type=int,
        default=None,
        metavar="BP",
        help=(
            "Explicit base-pair offset from region start to annotation window start "
            "(auto-inferred from --attr / regions and --crop-width when omitted)."
        ),
    )
