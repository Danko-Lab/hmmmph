"""Post-processing helpers for HMMMPH hit tables."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def collapse_hits_file(
    hits_path: str | Path,
    output_path: str | Path,
) -> None:
    """Mark primary hits among overlapping sequence-local intervals.

    Overlaps are considered only within the same ``sequence_id``. For each
    connected overlap group, the primary hit is selected by highest
    ``log_score``, then highest ``alpha``, then earliest ``start``.
    """
    rows, fieldnames = _read_hits(hits_path)
    collapsed = collapse_hit_rows(rows)
    out_fields = list(fieldnames)
    if "is_primary" not in out_fields:
        out_fields.append("is_primary")

    with Path(output_path).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in collapsed:
            writer.writerow(row)


def collapse_hit_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return hit rows with an ``is_primary`` column added."""
    out = [dict(row) for row in rows]
    for row in out:
        row["is_primary"] = "0"

    by_seq: dict[str, list[int]] = {}
    for idx, row in enumerate(out):
        by_seq.setdefault(str(row["sequence_id"]), []).append(idx)

    for indices in by_seq.values():
        ordered = sorted(indices, key=lambda i: (_as_int(out[i]["start"]), _as_int(out[i]["end"])))
        active_group: list[int] = []
        active_end: int | None = None

        for idx in ordered:
            start = _as_int(out[idx]["start"])
            end = _as_int(out[idx]["end"])
            if active_group and active_end is not None and start >= active_end:
                _mark_primary(out, active_group)
                active_group = []
                active_end = None
            active_group.append(idx)
            active_end = end if active_end is None else max(active_end, end)

        if active_group:
            _mark_primary(out, active_group)

    return out


def _read_hits(path: str | Path) -> tuple[list[dict[str, str]], list[str]]:
    with Path(path).open(newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fieldnames = reader.fieldnames or []
        required = {"sequence_id", "start", "end", "alpha", "log_score"}
        missing = required - set(fieldnames)
        if missing:
            raise ValueError(f"hits file is missing required column(s): {sorted(missing)}")
        return list(reader), fieldnames


def _mark_primary(rows: list[dict[str, Any]], indices: list[int]) -> None:
    best = min(
        indices,
        key=lambda i: (
            -_as_float(rows[i]["log_score"]),
            -_as_float(rows[i]["alpha"]),
            _as_int(rows[i]["start"]),
            _as_int(rows[i]["end"]),
            str(rows[i].get("motif_name", "")),
        ),
    )
    rows[best]["is_primary"] = "1"


def _as_int(value: Any) -> int:
    return int(value)


def _as_float(value: Any) -> float:
    return float(value)
