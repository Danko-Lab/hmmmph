#!/usr/bin/env python3
"""Audit motif quality using PWM specificity, CWM strength, and optional hit stats."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from hmmmph.calibration import cwm_support_span
from hmmmph.emission import information_content
from hmmmph.io import load_motifs, load_seqlet_counts, normalize_finemo_motif_name


def _load_motif_report(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    with path.open() as fh:
        return {
            normalize_finemo_motif_name(row["motif_name"]): row
            for row in csv.DictReader(fh, delimiter="\t")
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize motif quality metrics and optional overcalling metrics."
    )
    parser.add_argument("--motifs", required=True, help="TFModisco H5 file.")
    parser.add_argument(
        "--motif-report",
        type=Path,
        default=None,
        help="Optional motif_report.tsv to join hit/seqlet counts from finemo.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output TSV path.",
    )
    parser.add_argument(
        "--informative-ic-threshold",
        type=float,
        default=0.5,
        help="Per-column IC threshold used to count informative columns.",
    )
    parser.add_argument(
        "--sigma2-cwm-trim-threshold",
        type=float,
        default=0.3,
        help="CWM support threshold used to report sigma2 calibration spans.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=0,
        help=(
            "If > 0, keep only the top N motifs ranked by hits/seqlets ratio "
            "when motif-report is given."
        ),
    )
    args = parser.parse_args()

    motifs = load_motifs(args.motifs)
    seqlet_counts = load_seqlet_counts(args.motifs)
    motif_report = _load_motif_report(args.motif_report)

    rows: list[dict[str, str | int | float]] = []
    for motif in motifs:
        ic = information_content(motif.pwm)
        start, end = (
            (0, motif.length)
            if args.sigma2_cwm_trim_threshold <= 0.0
            else cwm_support_span(motif, args.sigma2_cwm_trim_threshold)
        )
        row: dict[str, str | int | float] = {
            "motif_name": motif.name,
            "length": motif.length,
            "seqlets_h5": seqlet_counts.get(motif.name, 0),
            "sigma2_calib_start": start,
            "sigma2_calib_end": end,
            "sigma2_calib_len": end - start,
            "sigma2_calib_frac": (end - start) / motif.length if motif.length else 0.0,
            "mean_ic": float(ic.mean()),
            "max_ic": float(ic.max()),
            "informative_cols": int((ic >= args.informative_ic_threshold).sum()),
            "cwm_sq_norm": motif.cwm_sq_norm,
            "cwm_abs_mean": float(abs(motif.mean_hyp_contrib).mean()),
            "cwm_abs_max": float(abs(motif.mean_hyp_contrib).max()),
        }
        report_row = motif_report.get(motif.name)
        if report_row is not None:
            hits = int(report_row["num_hits_total"])
            seqlets = int(report_row["num_seqlets"])
            row["hits_total"] = hits
            row["seqlets_report"] = seqlets
            row["hits_per_seqlet"] = (
                float("inf") if seqlets == 0 and hits > 0 else (hits / seqlets if seqlets else 0.0)
            )
            row["seqlet_recall"] = float(report_row["seqlet_recall"])
            row["cwm_similarity"] = float(report_row["cwm_similarity"])
        rows.append(row)

    if args.motif_report is not None:
        rows.sort(key=lambda r: float(r.get("hits_per_seqlet", 0.0)), reverse=True)
        if args.top_n > 0:
            rows = rows[: args.top_n]
    else:
        rows.sort(key=lambda r: (float(r["mean_ic"]), float(r["cwm_sq_norm"])))
        if args.top_n > 0:
            rows = rows[: args.top_n]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        list(rows[0].keys())
        if rows
        else [
            "motif_name",
            "length",
            "seqlets_h5",
            "sigma2_calib_start",
            "sigma2_calib_end",
            "sigma2_calib_len",
            "sigma2_calib_frac",
            "mean_ic",
            "max_ic",
            "informative_cols",
            "cwm_sq_norm",
            "cwm_abs_mean",
            "cwm_abs_max",
        ]
    )
    with args.output.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
