"""Annotation TSV, region coordinate, and Fi-NeMo hit I/O."""

from __future__ import annotations

import bisect
import csv
import gzip
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import TextIO

import numpy as np

from hmmmph.types import Annotation


def _open_text(path: str | Path) -> TextIO:
    """Open a plain or gzip-compressed text file for reading."""
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", newline="")
    return p.open(newline="")


def write_annotations(
    path: str | Path,
    results: Iterable[tuple[str, list[Annotation]]],
) -> None:
    """Write annotations to a tab-separated file.

    Sequences with no annotations are silently omitted.
    Output columns: ``sequence_id, motif_name, strand, start, end, alpha, log_score``.
    """
    path = Path(path)
    with path.open("w") as fh:
        fh.write("sequence_id\tmotif_name\tstrand\tstart\tend\talpha\tlog_score\n")
        for seq_id, seq_anns in results:
            for ann in seq_anns:
                fh.write(
                    f"{seq_id}\t{ann.motif_name}\t{ann.strand}\t{ann.start}\t{ann.end}"
                    f"\t{ann.alpha:.6g}\t{ann.log_score:.6g}\n"
                )


def load_annotations(path: str | Path) -> dict[str, list[Annotation]]:
    """Load an hmmmph annotations TSV (plain or ``.gz``, 7-col or 6-col) grouped by sequence_id."""
    by_seq: dict[str, list[Annotation]] = defaultdict(list)
    with _open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            seq_id = row.get("sequence_id")
            motif_name = row.get("motif_name")
            if not seq_id or not motif_name:
                continue
            by_seq[seq_id].append(
                Annotation(
                    motif_name=motif_name,
                    start=int(row["start"]),
                    end=int(row["end"]),
                    alpha=float(row["alpha"]),
                    log_score=float(row.get("log_score", 0.0)),
                    strand=row.get("strand", "+") or "+",
                )
            )
    return dict(by_seq)


def normalize_finemo_motif_name(name: str) -> str:
    """Normalize Fi-NeMo motif names (e.g. ``pos_patterns.pattern_0`` → ``pos_pattern_0``)."""
    return name.replace("_patterns.", "_").replace("patterns.", "_")


def load_region_starts(path: str | Path) -> dict[str, int]:
    """Load per-region genomic start coordinates from a Fi-NeMo ``regions.npz`` archive."""
    with np.load(path) as data:
        if "start" not in data:
            raise ValueError(
                f"Region metadata file '{path}' does not contain a 'start' array; "
                f"available keys: {list(data.keys())}"
            )
        starts = np.asarray(data["start"], dtype=np.int64)
        if "peak_id" in data:
            peak_ids = np.asarray(data["peak_id"], dtype=np.int64)
            return {str(int(pid)): int(st) for pid, st in zip(peak_ids, starts)}
        return {str(i): int(st) for i, st in enumerate(starts)}


def load_region_intervals(path: str | Path) -> dict[str, tuple[str, int]]:
    """Load per-region ``(chrom, start)`` genomic anchors from a Fi-NeMo ``regions.npz``."""
    with np.load(path) as data:
        if "start" not in data or "chr" not in data:
            raise ValueError(
                f"Region metadata file '{path}' must contain 'chr' and 'start' arrays; "
                f"available keys: {list(data.keys())}"
            )
        starts = np.asarray(data["start"], dtype=np.int64)
        chroms = [str(c) for c in data["chr"]]
        if "peak_id" in data:
            peak_ids = np.asarray(data["peak_id"], dtype=np.int64)
            return {
                str(int(pid)): (chrom, int(st)) for pid, chrom, st in zip(peak_ids, chroms, starts)
            }
        return {str(i): (chrom, int(st)) for i, (chrom, st) in enumerate(zip(chroms, starts))}


def load_region_intervals_bed(
    path: str | Path,
    *,
    region_width: int | None = None,
) -> dict[str, tuple[str, int]]:
    """Load per-region ``(chrom, start)`` genomic anchors from a BED or narrowPeak(.gz) file.

    Lines are indexed ``"0"``, ``"1"``, ... in file order (ignoring blank lines
    and ``#``/``track``/``browser`` headers). When *region_width* is provided,
    each interval is centered on its summit (narrowPeak column 10 if present and
    non-negative, otherwise midpoint ``(start + end) // 2``) and anchored at
    ``center - region_width // 2``. When *region_width* is None, column 2
    (BED start) is used directly.
    """
    out: dict[str, tuple[str, int]] = {}
    idx = 0
    with _open_text(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith(("#", "track ", "browser ")):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            if len(parts) < 3:
                continue
            chrom = parts[0]
            start = int(parts[1])
            end = int(parts[2])
            if region_width is not None:
                if len(parts) >= 10:
                    try:
                        peak_offset = int(parts[9])
                    except ValueError:
                        peak_offset = -1
                    center = start + peak_offset if peak_offset >= 0 else (start + end) // 2
                else:
                    center = (start + end) // 2
                anchor = center - region_width // 2
            else:
                anchor = start
            out[str(idx)] = (chrom, anchor)
            idx += 1
    return out


def _parse_finemo_scores(
    row: dict[str, str],
    alpha_col: str | None,
    score_col: str | None,
) -> tuple[float, float]:
    """Extract ``(alpha, score)`` from a Fi-NeMo TSV row with sensible defaults."""
    alpha = float(row[alpha_col]) if alpha_col is not None and row[alpha_col] else 1.0
    score = float(row[score_col]) if score_col is not None and row[score_col] else 0.0
    return alpha, score


def load_finemo_hits(
    path: str | Path,
    *,
    seq_id_col: str | None = None,
    region_starts: dict[str, int] | np.ndarray | None = None,
    region_intervals: dict[str, tuple[str, int]] | None = None,
    crop_offset: int = 0,
    window_width: int | None = None,
    allowed_seq_ids: set[str] | None = None,
) -> dict[str, list[Annotation]]:
    """Load a Fi-NeMo ``hits.tsv(.gz)`` file into ``dict[sequence_id, list[Annotation]]``.

    Supports standard Fi-NeMo column conventions and genomic coordinate projection
    onto overlapping peak windows via *region_intervals* or *region_starts*.
    """
    by_seq: dict[str, list[Annotation]] = defaultdict(list)
    region_starts_arr = (
        np.asarray(region_starts, dtype=np.int64)
        if region_starts is not None and not isinstance(region_starts, dict)
        else None
    )
    region_starts_dict = region_starts if isinstance(region_starts, dict) else None

    # Pre-index target regions by chromosome for O(log R) genomic interval projection
    by_chrom_starts: dict[str, list[int]] = {}
    by_chrom_sids: dict[str, list[str]] = {}
    if region_intervals is not None:
        if window_width is None:
            raise ValueError("window_width is required when region_intervals is provided")
        grouped: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for sid, (chrom, reg_start) in region_intervals.items():
            if allowed_seq_ids is not None and sid not in allowed_seq_ids:
                continue
            grouped[chrom].append((reg_start + crop_offset, sid))
        for chrom, pairs in grouped.items():
            pairs.sort(key=lambda x: x[0])
            by_chrom_starts[chrom] = [p[0] for p in pairs]
            by_chrom_sids[chrom] = [p[1] for p in pairs]

    with _open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fieldnames = reader.fieldnames or []
        id_candidates = (
            [seq_id_col]
            if seq_id_col is not None
            else ["peak_id", "example_idx", "seq_idx", "sequence_id"]
        )
        id_col = next((c for c in id_candidates if c in fieldnames), None)
        if id_col is None and region_intervals is None:
            raise ValueError(
                f"Could not find sequence ID column in Fi-NeMo hits file '{path}'; "
                f"available columns: {fieldnames}"
            )
        chr_col = "chr" if "chr" in fieldnames else ("chrom" if "chrom" in fieldnames else None)
        if region_intervals is not None and chr_col is None:
            raise ValueError(
                f"Could not find 'chr'/'chrom' column in Fi-NeMo hits file '{path}' "
                f"for region_intervals projection; available columns: {fieldnames}"
            )
        start_col = "start" if "start" in fieldnames else "start_untrimmed"
        end_col = "end" if "end" in fieldnames else "end_untrimmed"
        alpha_col = next(
            (c for c in ("hit_coefficient", "hit_importance", "alpha") if c in fieldnames),
            None,
        )
        score_col = next(
            (c for c in ("hit_correlation", "log_score", "hit_importance") if c in fieldnames),
            None,
        )

        seen_per_seq: dict[str, set[tuple[str, int, int, str]]] = defaultdict(set)
        for row in reader:
            start = int(row[start_col])
            end = int(row[end_col])
            if end <= start:
                continue
            strand = row.get("strand", "+") or "+"
            if strand not in ("+", "-"):
                strand = "+"

            if region_intervals is not None:
                assert chr_col is not None and window_width is not None
                chrom = row[chr_col]
                w_starts = by_chrom_starts.get(chrom)
                if not w_starts:
                    continue
                # Hit [start, end) lies inside [ws, ws + window_width) iff
                # end - window_width <= ws <= start.
                lo = bisect.bisect_left(w_starts, end - window_width)
                hi = bisect.bisect_right(w_starts, start)
                if lo >= hi:
                    continue
                motif_name = normalize_finemo_motif_name(row["motif_name"])
                alpha, score = _parse_finemo_scores(row, alpha_col, score_col)
                sids = by_chrom_sids[chrom]
                for idx in range(lo, hi):
                    ws = w_starts[idx]
                    rel_s = start - ws
                    rel_e = end - ws
                    if rel_s < 0 or rel_e > window_width:
                        continue
                    sid = sids[idx]
                    key = (motif_name, rel_s, rel_e, strand)
                    if key in seen_per_seq[sid]:
                        continue
                    seen_per_seq[sid].add(key)
                    by_seq[sid].append(
                        Annotation(
                            motif_name=motif_name,
                            start=rel_s,
                            end=rel_e,
                            alpha=alpha,
                            log_score=score,
                            strand=strand,
                        )
                    )
                continue

            assert id_col is not None
            seq_id = str(row[id_col])
            if allowed_seq_ids is not None and seq_id not in allowed_seq_ids:
                continue
            if region_starts_dict is not None:
                reg_start = region_starts_dict.get(seq_id)
                if reg_start is None:
                    continue
                start -= reg_start
                end -= reg_start
            elif region_starts_arr is not None:
                idx = int(seq_id)
                if idx < 0 or idx >= region_starts_arr.shape[0]:
                    continue
                reg_start = int(region_starts_arr[idx])
                start -= reg_start
                end -= reg_start
            if crop_offset:
                start -= crop_offset
                end -= crop_offset
            if end <= start:
                continue
            if window_width is not None and (start < 0 or end > window_width):
                continue
            motif_name = normalize_finemo_motif_name(row["motif_name"])
            alpha, score = _parse_finemo_scores(row, alpha_col, score_col)
            by_seq[seq_id].append(
                Annotation(
                    motif_name=motif_name,
                    start=start,
                    end=end,
                    alpha=alpha,
                    log_score=score,
                    strand=strand,
                )
            )
    return dict(by_seq)
