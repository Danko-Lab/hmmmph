"""Command-line interface for hmmmph."""

from __future__ import annotations

import argparse

from hmmmph.cli.annotate import _add_annotate_subparser, _run_annotate
from hmmmph.cli.report import _add_report_subparser, _run_report
from hmmmph.params import sample_bg_windows

# Back-compatibility alias for tests importing hmmmph.cli._sample_bg_windows
_sample_bg_windows = sample_bg_windows


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hmmmph",
        description=(
            "Annotate attribution maps with transcription factor binding motifs "
            "using a semi-Markov HMM."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_annotate_subparser(sub)
    _add_report_subparser(sub)
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "annotate":
        _run_annotate(args)
    elif args.command == "report":
        _run_report(args)


__all__ = [
    "_build_parser",
    "_run_annotate",
    "_run_report",
    "_sample_bg_windows",
    "main",
]
