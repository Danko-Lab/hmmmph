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

from hmmmph.types import Annotation, GenomicHit

VALID_DEDUP_MODES = ("none", "exact", "same_motif", "any_overlap")


def _open_text(path: str | Path) -> TextIO:
    """Open a plain or gzip-compressed text file for reading."""
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", newline="")
    return p.open(newline="")


def _open_write_text(path: str | Path) -> TextIO:
    """Open a plain or gzip-compressed text file for writing (creating parent dirs)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix == ".gz":
        return gzip.open(p, "wt", newline="")
    return p.open("w", newline="")


def _fmt_optional_float(val: float | None) -> str:
    return "nan" if val is None else f"{val:.6g}"


def _parse_optional_prob(raw: str | None) -> float | None:
    if raw is None or raw == "" or raw.lower() == "nan":
        return None
    val = float(raw)
    return None if np.isnan(val) else val


def _write_annotation_header(
    fh: TextIO,
    *,
    include_posteriors: bool,
    include_metrics: bool = False,
) -> None:
    cols = ["sequence_id", "motif_name", "strand", "start", "end", "alpha", "log_score"]
    if include_metrics:
        cols.extend(["llr", "hit_cosine"])
    if include_posteriors:
        cols.extend(["posterior_prob", "motif_occupancy"])
    fh.write("\t".join(cols) + "\n")


def _write_annotation_rows(
    fh: TextIO,
    results: Iterable[tuple[str, list[Annotation]]],
    *,
    include_posteriors: bool,
    include_metrics: bool = False,
) -> int:
    n_written = 0
    if include_metrics and include_posteriors:
        for seq_id, seq_anns in results:
            for ann in seq_anns:
                fh.write(
                    f"{seq_id}\t{ann.motif_name}\t{ann.strand}\t{ann.start}\t{ann.end}"
                    f"\t{ann.alpha:.6g}\t{ann.log_score:.6g}"
                    f"\t{_fmt_optional_float(ann.llr)}"
                    f"\t{_fmt_optional_float(ann.hit_cosine)}"
                    f"\t{_fmt_optional_float(ann.posterior_prob)}"
                    f"\t{_fmt_optional_float(ann.motif_occupancy)}\n"
                )
                n_written += 1
    elif include_metrics:
        for seq_id, seq_anns in results:
            for ann in seq_anns:
                fh.write(
                    f"{seq_id}\t{ann.motif_name}\t{ann.strand}\t{ann.start}\t{ann.end}"
                    f"\t{ann.alpha:.6g}\t{ann.log_score:.6g}"
                    f"\t{_fmt_optional_float(ann.llr)}"
                    f"\t{_fmt_optional_float(ann.hit_cosine)}\n"
                )
                n_written += 1
    elif include_posteriors:
        for seq_id, seq_anns in results:
            for ann in seq_anns:
                fh.write(
                    f"{seq_id}\t{ann.motif_name}\t{ann.strand}\t{ann.start}\t{ann.end}"
                    f"\t{ann.alpha:.6g}\t{ann.log_score:.6g}"
                    f"\t{_fmt_optional_float(ann.posterior_prob)}"
                    f"\t{_fmt_optional_float(ann.motif_occupancy)}\n"
                )
                n_written += 1
    else:
        for seq_id, seq_anns in results:
            for ann in seq_anns:
                fh.write(
                    f"{seq_id}\t{ann.motif_name}\t{ann.strand}\t{ann.start}\t{ann.end}"
                    f"\t{ann.alpha:.6g}\t{ann.log_score:.6g}\n"
                )
                n_written += 1
    return n_written


class AnnotationWriter:
    """Streaming TSV (plain or ``.gz``) writer for batch-by-batch annotation output."""

    def __init__(
        self,
        path: str | Path,
        *,
        include_posteriors: bool = False,
        include_metrics: bool = False,
    ) -> None:
        self.path = Path(path)
        self.include_posteriors = bool(include_posteriors)
        self.include_metrics = bool(include_metrics)
        self._fh: TextIO | None = None
        self.n_written = 0

    def __enter__(self) -> AnnotationWriter:
        self._fh = _open_write_text(self.path)
        _write_annotation_header(
            self._fh,
            include_posteriors=self.include_posteriors,
            include_metrics=self.include_metrics,
        )
        return self

    def write_batch(self, results: Iterable[tuple[str, list[Annotation]]]) -> int:
        if self._fh is None:
            raise RuntimeError("AnnotationWriter must be used as a context manager")
        n = _write_annotation_rows(
            self._fh,
            results,
            include_posteriors=self.include_posteriors,
            include_metrics=self.include_metrics,
        )
        self.n_written += n
        return n

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def write_annotations(
    path: str | Path,
    results: Iterable[tuple[str, list[Annotation]]],
    *,
    include_posteriors: bool | None = None,
    include_metrics: bool | None = None,
) -> None:
    """Write annotations to a tab-separated file (plain or ``.gz``).

    Sequences with no annotations are silently omitted.
    Output columns: ``sequence_id, motif_name, strand, start, end, alpha, log_score``
    (plus ``llr, hit_cosine`` when hit metrics are present or ``include_metrics=True``,
    and ``posterior_prob, motif_occupancy`` when posteriors are present or
    ``include_posteriors=True``).
    """
    it = iter(results)
    buffered: list[tuple[str, list[Annotation]]] = []
    has_post = include_posteriors
    has_metrics = include_metrics
    if has_post is None or has_metrics is None:
        auto_post = False
        auto_metrics = False
        for item in it:
            buffered.append(item)
            seq_anns = item[1]
            if seq_anns:
                auto_post = any(
                    a.posterior_prob is not None or a.motif_occupancy is not None for a in seq_anns
                )
                auto_metrics = any(a.llr is not None or a.hit_cosine is not None for a in seq_anns)
                break
        if has_post is None:
            has_post = auto_post
        if has_metrics is None:
            has_metrics = auto_metrics

    def _iter_all() -> Iterable[tuple[str, list[Annotation]]]:
        yield from buffered
        yield from it

    with _open_write_text(path) as fh:
        _write_annotation_header(fh, include_posteriors=has_post, include_metrics=has_metrics)
        _write_annotation_rows(
            fh, _iter_all(), include_posteriors=has_post, include_metrics=has_metrics
        )


def load_annotations(path: str | Path) -> dict[str, list[Annotation]]:
    """Load an hmmmph annotations TSV (plain or ``.gz``; peak-local or genomic) by sequence_id."""
    by_seq: dict[str, list[Annotation]] = defaultdict(list)
    with _open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fields = set(reader.fieldnames or ())
        start_col = "rel_start" if "rel_start" in fields else "start"
        end_col = "rel_end" if "rel_end" in fields else "end"
        has_post_col = "posterior_prob" in fields
        has_occ_col = "motif_occupancy" in fields
        has_llr_col = "llr" in fields
        has_cos_col = "hit_cosine" in fields
        for row in reader:
            seq_id = row.get("sequence_id")
            motif_name = row.get("motif_name")
            if not seq_id or not motif_name:
                continue
            by_seq[seq_id].append(
                Annotation(
                    motif_name=motif_name,
                    start=int(row[start_col]),
                    end=int(row[end_col]),
                    alpha=float(row["alpha"]),
                    log_score=float(row.get("log_score", 0.0)),
                    strand=row.get("strand", "+") or "+",
                    posterior_prob=(
                        _parse_optional_prob(row.get("posterior_prob")) if has_post_col else None
                    ),
                    motif_occupancy=(
                        _parse_optional_prob(row.get("motif_occupancy")) if has_occ_col else None
                    ),
                    llr=_parse_optional_prob(row.get("llr")) if has_llr_col else None,
                    hit_cosine=_parse_optional_prob(row.get("hit_cosine")) if has_cos_col else None,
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


def load_region_peak_names(path: str | Path) -> dict[str, str]:
    """Load optional per-region peak names from a Fi-NeMo ``regions.npz`` or BED/narrowPeak."""
    p = Path(path)
    if p.suffix == ".npz":
        with np.load(p) as data:
            if "peak_name" not in data:
                return {}
            names = [str(n) for n in data["peak_name"]]
            if "peak_id" in data:
                peak_ids = np.asarray(data["peak_id"], dtype=np.int64)
                return {str(int(pid)): name for pid, name in zip(peak_ids, names)}
            return {str(i): name for i, name in enumerate(names)}

    out: dict[str, str] = {}
    idx = 0
    with _open_text(p) as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith(("#", "track ", "browser ")):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            if len(parts) < 3:
                continue
            if len(parts) >= 4 and parts[3] and parts[3] != ".":
                out[str(idx)] = parts[3]
            idx += 1
    return out


def _hit_sort_key(h: GenomicHit) -> tuple[str, int, int, str, str, str]:
    return (h.chrom, h.start, h.end, h.motif_name, h.strand, h.sequence_id)


def _hit_rank_key(h: GenomicHit) -> tuple[float, float, int, int, str, str, str]:
    return (-h.log_score, -h.alpha, h.start, h.end, h.motif_name, h.strand, h.sequence_id)


def _greedy_nonoverlap(hits: list[GenomicHit]) -> list[GenomicHit]:
    """Select non-overlapping intervals within a single bucket by descending score."""
    if len(hits) <= 1:
        return list(hits)
    ordered = sorted(hits, key=lambda h: (h.start, h.end))
    kept: list[GenomicHit] = []
    comp: list[GenomicHit] = [ordered[0]]
    comp_end = ordered[0].end

    def _resolve_component(group: list[GenomicHit]) -> None:
        if len(group) == 1:
            kept.append(group[0])
            return
        starts: list[int] = []
        ends: list[int] = []
        for h in sorted(group, key=_hit_rank_key):
            pos = bisect.bisect_left(starts, h.start)
            if pos > 0 and ends[pos - 1] > h.start:
                continue
            if pos < len(starts) and starts[pos] < h.end:
                continue
            starts.insert(pos, h.start)
            ends.insert(pos, h.end)
            kept.append(h)

    for h in ordered[1:]:
        if h.start >= comp_end:
            _resolve_component(comp)
            comp = [h]
            comp_end = h.end
        else:
            comp.append(h)
            if h.end > comp_end:
                comp_end = h.end
    _resolve_component(comp)
    return kept


def _project_annotations_unsorted(
    results: Iterable[tuple[str, list[Annotation]]],
    region_intervals: dict[str, tuple[str, int]],
    *,
    crop_offset: int = 0,
    peak_names: dict[str, str] | None = None,
) -> list[GenomicHit]:
    hits: list[GenomicHit] = []
    for seq_id, seq_anns in results:
        anchor = region_intervals.get(seq_id)
        if anchor is None:
            continue
        chrom, reg_start = anchor
        base = reg_start + crop_offset
        pname = peak_names.get(seq_id, "") if peak_names else ""
        for ann in seq_anns:
            hits.append(
                GenomicHit(
                    chrom=chrom,
                    start=base + ann.start,
                    end=base + ann.end,
                    motif_name=ann.motif_name,
                    strand=ann.strand,
                    alpha=ann.alpha,
                    log_score=ann.log_score,
                    sequence_id=seq_id,
                    rel_start=ann.start,
                    rel_end=ann.end,
                    peak_name=pname,
                    posterior_prob=ann.posterior_prob,
                    motif_occupancy=ann.motif_occupancy,
                    llr=ann.llr,
                    hit_cosine=ann.hit_cosine,
                )
            )
    return hits


def project_annotations_to_genome(
    results: Iterable[tuple[str, list[Annotation]]],
    region_intervals: dict[str, tuple[str, int]],
    *,
    crop_offset: int = 0,
    peak_names: dict[str, str] | None = None,
) -> list[GenomicHit]:
    """Project peak-local annotations onto 0-based half-open genomic coordinates."""
    hits = _project_annotations_unsorted(
        results, region_intervals, crop_offset=crop_offset, peak_names=peak_names
    )
    hits.sort(key=_hit_sort_key)
    return hits


class GenomicHitCollector:
    """Incrementally project and deduplicate genomic hits across streaming batches."""

    def __init__(
        self,
        region_intervals: dict[str, tuple[str, int]],
        *,
        crop_offset: int = 0,
        peak_names: dict[str, str] | None = None,
        mode: str = "exact",
    ) -> None:
        if mode not in VALID_DEDUP_MODES:
            raise ValueError(f"deduplicate mode must be one of {VALID_DEDUP_MODES}; got {mode!r}")
        self.region_intervals = region_intervals
        self.crop_offset = int(crop_offset)
        self.peak_names = peak_names
        self.mode = mode
        self.n_raw = 0
        self._best_by_key: dict[tuple[str, int, int, str, str], GenomicHit] = {}
        self._raw_hits: list[GenomicHit] = []

    def add_batch(self, results: Iterable[tuple[str, list[Annotation]]]) -> None:
        batch_hits = _project_annotations_unsorted(
            results,
            self.region_intervals,
            crop_offset=self.crop_offset,
            peak_names=self.peak_names,
        )
        self.n_raw += len(batch_hits)
        if self.mode == "exact":
            best = self._best_by_key
            for h in batch_hits:
                key = (h.chrom, h.start, h.end, h.motif_name, h.strand)
                prev = best.get(key)
                if prev is None or _hit_rank_key(h) < _hit_rank_key(prev):
                    best[key] = h
        else:
            self._raw_hits.extend(batch_hits)

    def finalize(self) -> list[GenomicHit]:
        if self.mode == "exact":
            out = list(self._best_by_key.values())
            out.sort(key=_hit_sort_key)
            return out
        return deduplicate_genomic_hits(self._raw_hits, mode=self.mode)


def deduplicate_genomic_hits(
    hits: Iterable[GenomicHit],
    *,
    mode: str = "exact",
) -> list[GenomicHit]:
    """Deduplicate genomic motif hits across overlapping peak windows.

    Parameters
    ----------
    hits:
        Iterable of :class:`GenomicHit` instances.
    mode:
        - ``"none"``: keep all hits (sorted by genomic coordinates).
        - ``"exact"``: keep the highest-scoring hit per unique
          ``(chrom, start, end, motif_name, strand)`` (Fi-NeMo ``hits_unique`` semantics).
        - ``"same_motif"``: resolve overlapping hits of the same ``motif_name`` on a
          chromosome greedily by ``(log_score, alpha)``.
        - ``"any_overlap"``: resolve all overlapping genomic hits on a chromosome
          greedily by ``(log_score, alpha)``, guaranteeing 0% genome-wide overlap.
    """
    if mode not in VALID_DEDUP_MODES:
        raise ValueError(f"deduplicate mode must be one of {VALID_DEDUP_MODES}; got {mode!r}")

    hit_list = list(hits)
    if mode == "none" or not hit_list:
        hit_list.sort(key=_hit_sort_key)
        return hit_list

    if mode == "exact":
        best_by_key: dict[tuple[str, int, int, str, str], GenomicHit] = {}
        for h in hit_list:
            key = (h.chrom, h.start, h.end, h.motif_name, h.strand)
            prev = best_by_key.get(key)
            if prev is None or _hit_rank_key(h) < _hit_rank_key(prev):
                best_by_key[key] = h
        out = list(best_by_key.values())
        out.sort(key=_hit_sort_key)
        return out

    buckets: dict[str | tuple[str, str], list[GenomicHit]] = defaultdict(list)
    if mode == "same_motif":
        for h in hit_list:
            buckets[(h.chrom, h.motif_name)].append(h)
    else:
        for h in hit_list:
            buckets[h.chrom].append(h)

    out = []
    for bucket in buckets.values():
        out.extend(_greedy_nonoverlap(bucket))
    out.sort(key=_hit_sort_key)
    return out


def write_genomic_hits_tsv(
    path: str | Path,
    hits: Iterable[GenomicHit],
    *,
    include_posteriors: bool | None = None,
    include_metrics: bool | None = None,
) -> None:
    """Write genomic motif hits to a tab-separated file (plain or ``.gz``)."""
    hit_list = list(hits)
    has_post = (
        include_posteriors
        if include_posteriors is not None
        else any(h.posterior_prob is not None or h.motif_occupancy is not None for h in hit_list)
    )
    has_metrics = (
        include_metrics
        if include_metrics is not None
        else any(h.llr is not None or h.hit_cosine is not None for h in hit_list)
    )
    cols = [
        "chr",
        "start",
        "end",
        "motif_name",
        "strand",
        "alpha",
        "log_score",
        "sequence_id",
        "rel_start",
        "rel_end",
        "peak_name",
    ]
    if has_metrics:
        cols.extend(["llr", "hit_cosine"])
    if has_post:
        cols.extend(["posterior_prob", "motif_occupancy"])
    with _open_write_text(path) as fh:
        fh.write("\t".join(cols) + "\n")
        if has_metrics and has_post:
            for h in hit_list:
                fh.write(
                    f"{h.chrom}\t{h.start}\t{h.end}\t{h.motif_name}\t{h.strand}"
                    f"\t{h.alpha:.6g}\t{h.log_score:.6g}\t{h.sequence_id}"
                    f"\t{h.rel_start}\t{h.rel_end}\t{h.peak_name}"
                    f"\t{_fmt_optional_float(h.llr)}"
                    f"\t{_fmt_optional_float(h.hit_cosine)}"
                    f"\t{_fmt_optional_float(h.posterior_prob)}"
                    f"\t{_fmt_optional_float(h.motif_occupancy)}\n"
                )
        elif has_metrics:
            for h in hit_list:
                fh.write(
                    f"{h.chrom}\t{h.start}\t{h.end}\t{h.motif_name}\t{h.strand}"
                    f"\t{h.alpha:.6g}\t{h.log_score:.6g}\t{h.sequence_id}"
                    f"\t{h.rel_start}\t{h.rel_end}\t{h.peak_name}"
                    f"\t{_fmt_optional_float(h.llr)}"
                    f"\t{_fmt_optional_float(h.hit_cosine)}\n"
                )
        elif has_post:
            for h in hit_list:
                fh.write(
                    f"{h.chrom}\t{h.start}\t{h.end}\t{h.motif_name}\t{h.strand}"
                    f"\t{h.alpha:.6g}\t{h.log_score:.6g}\t{h.sequence_id}"
                    f"\t{h.rel_start}\t{h.rel_end}\t{h.peak_name}"
                    f"\t{_fmt_optional_float(h.posterior_prob)}"
                    f"\t{_fmt_optional_float(h.motif_occupancy)}\n"
                )
        else:
            for h in hit_list:
                fh.write(
                    f"{h.chrom}\t{h.start}\t{h.end}\t{h.motif_name}\t{h.strand}"
                    f"\t{h.alpha:.6g}\t{h.log_score:.6g}\t{h.sequence_id}"
                    f"\t{h.rel_start}\t{h.rel_end}\t{h.peak_name}\n"
                )


def write_genomic_hits_bed(
    path: str | Path,
    hits: Iterable[GenomicHit],
) -> None:
    """Write genomic motif hits as UCSC BED6 (plain or ``.gz``; col 5 scaled ``0..1000``)."""
    with _open_write_text(path) as fh:
        for h in hits:
            score = min(1000, max(0, int(round(h.alpha * 100.0))))
            fh.write(f"{h.chrom}\t{h.start}\t{h.end}\t{h.motif_name}\t{score}\t{h.strand}\n")
