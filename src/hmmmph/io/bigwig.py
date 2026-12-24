"""Contribution BigWig + indexed FASTA loading for projected-mode attribution maps."""

from __future__ import annotations

import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import numpy as np

from hmmmph.io.annotations import (
    _open_text,
    load_region_intervals,
    load_region_intervals_bed,
)
from hmmmph.io.npz import _read_npy_header
from hmmmph.types import AttributionBatch, pack_bases_2bit

# ASCII lookup tables: A/a->0, C/c->1, G/g->2, T/t->3; N/other->0 with valid=False.
_ASCII_BASE = np.zeros(256, dtype=np.uint8)
_ASCII_VALID = np.zeros(256, dtype=np.bool_)
for _ch, _idx in (("A", 0), ("a", 0), ("C", 1), ("c", 1), ("G", 2), ("g", 2), ("T", 3), ("t", 3)):
    _ASCII_BASE[ord(_ch)] = _idx
    _ASCII_VALID[ord(_ch)] = True


def _build_fasta_index(fasta_path: Path) -> dict[str, tuple[int, int, int, int]]:
    """Build an in-memory ``.fai`` index ``{chrom: (length, offset, linebases, linewidth)}``."""
    size_bytes = fasta_path.stat().st_size
    if size_bytes > 50 * 1024 * 1024:
        print(
            f"Note: FASTA index '{fasta_path}.fai' not found; scanning {fasta_path.name} "
            f"({size_bytes / (1024 * 1024):.0f} MiB). Run 'samtools faidx {fasta_path}' "
            "for instant startup.",
            file=sys.stderr,
            flush=True,
        )

    idx: dict[str, tuple[int, int, int, int]] = {}
    cur_name: str | None = None
    cur_len = 0
    cur_offset = 0
    cur_linebases = 0
    cur_linewidth = 0
    saw_short_line = False

    with fasta_path.open("rb") as fh:
        while True:
            pos = fh.tell()
            line = fh.readline()
            if not line:
                break
            if line.startswith(b">"):
                if cur_name is not None:
                    idx[cur_name] = (cur_len, cur_offset, cur_linebases, cur_linewidth)
                header = line[1:].strip().split()
                if not header:
                    raise ValueError(f"Empty FASTA record header in '{fasta_path}' at byte {pos}")
                cur_name = header[0].decode("ascii")
                cur_len = 0
                cur_offset = 0
                cur_linebases = 0
                cur_linewidth = 0
                saw_short_line = False
                continue

            stripped = line.rstrip(b"\r\n")
            n_bases = len(stripped)
            if n_bases == 0:
                continue
            if cur_name is None:
                raise ValueError(f"FASTA sequence data before first '>' header in '{fasta_path}'")
            if cur_linebases == 0:
                cur_offset = pos
                cur_linebases = n_bases
                cur_linewidth = len(line)
            else:
                if saw_short_line or n_bases > cur_linebases:
                    raise ValueError(
                        f"FASTA '{fasta_path}' has non-uniform line widths in '{cur_name}'; "
                        "re-wrap to fixed line length or index with samtools faidx"
                    )
                if n_bases < cur_linebases:
                    saw_short_line = True
                elif len(line) != cur_linewidth:
                    raise ValueError(
                        f"FASTA '{fasta_path}' has mixed line endings in '{cur_name}'; "
                        "normalize line endings or index with samtools faidx"
                    )
            cur_len += n_bases

    if cur_name is not None:
        idx[cur_name] = (cur_len, cur_offset, cur_linebases, cur_linewidth)
    return idx


def load_fasta_index(fasta_path: str | Path) -> dict[str, tuple[int, int, int, int]]:
    """Load a FASTA ``.fai`` index (building it in memory if ``<fasta>.fai`` is absent).

    Returns ``{chrom: (length, byte_offset, linebases, linewidth)}``.
    """
    p = Path(fasta_path)
    if p.suffix.lower() in (".gz", ".bgz"):
        raise ValueError(
            f"Compressed FASTA files are not supported ('{p}'); "
            "decompress and optionally index with 'samtools faidx'."
        )
    if not p.exists():
        raise FileNotFoundError(f"FASTA file not found: {p}")

    fai_path = Path(f"{p}.fai")
    if fai_path.exists():
        idx: dict[str, tuple[int, int, int, int]] = {}
        with fai_path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 5:
                    raise ValueError(f"Malformed .fai entry in '{fai_path}': {line!r}")
                idx[parts[0]] = (int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
        return idx

    return _build_fasta_index(p)


def _peek_regions_npz_width(path: str | Path) -> int | None:
    """Infer uniform region width from a Fi-NeMo ``regions.npz`` without loading large arrays."""
    p = Path(path)
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as zf:
            names = set(zf.namelist())
            for member in ("sequences.npy", "contributions.npy"):
                if member in names:
                    with zf.open(member) as fh:
                        shape, _, _ = _read_npy_header(fh)
                        if len(shape) >= 2 and shape[-1] > 0:
                            return int(shape[-1])
            if "start.npy" in names and "end.npy" in names:
                with np.load(p) as data:
                    widths = np.asarray(data["end"], dtype=np.int64) - np.asarray(
                        data["start"], dtype=np.int64
                    )
                    if widths.size > 0 and int(widths[0]) > 0 and bool(np.all(widths == widths[0])):
                        return int(widths[0])
    return None


def _peek_regions_bed_width(path: str | Path) -> int | None:
    """Return the uniform interval width of a BED file, or ``None`` if widths vary."""
    uniform_w: int | None = None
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
            w = int(parts[2]) - int(parts[1])
            if w <= 0:
                return None
            if uniform_w is None:
                uniform_w = w
            elif w != uniform_w:
                return None
    return uniform_w


def resolve_bigwig_region_layout(
    *,
    regions_npz: str | Path | None = None,
    regions_bed: str | Path | None = None,
    region_width: int | None = None,
    crop_width: int | None = None,
    crop_offset: int | None = None,
) -> tuple[dict[str, tuple[str, int]], int, int]:
    """Load region anchors and resolve ``(region_intervals, window_len, crop_offset)``.

    Handles summit-centered narrowPeak/BED files (with ``--region-width``),
    uniform-width BED files, and Fi-NeMo ``regions.npz`` archives consistently
    across ``hmmmph annotate`` and ``hmmmph report``.
    """
    if regions_npz is not None and regions_bed is not None:
        raise ValueError("Provide either --regions-npz or --regions-bed, not both")
    if regions_npz is None and regions_bed is None:
        raise ValueError("BigWig attribution input requires --regions-bed or --regions-npz")

    if regions_npz is not None:
        region_intervals = load_region_intervals(regions_npz)
        raw_len = (
            int(region_width) if region_width is not None else _peek_regions_npz_width(regions_npz)
        )
    else:
        assert regions_bed is not None
        region_intervals = load_region_intervals_bed(regions_bed, region_width=region_width)
        raw_len = (
            int(region_width) if region_width is not None else _peek_regions_bed_width(regions_bed)
        )

    if crop_width is not None:
        window_len = int(crop_width)
        if window_len <= 0:
            raise ValueError(f"crop_width must be positive; got {crop_width}")
        if crop_offset is not None:
            resolved_offset = int(crop_offset)
        elif raw_len is not None:
            if window_len > raw_len:
                raise ValueError(f"crop_width ({window_len}) exceeds region width ({raw_len})")
            resolved_offset = (raw_len - window_len) // 2
        else:
            raise ValueError(
                "Cannot infer --crop-offset from variable-width regions; "
                "pass --region-width (e.g. 2114) or an explicit --crop-offset."
            )
    else:
        if raw_len is None:
            raise ValueError(
                "Cannot determine extraction window width from variable-width regions; "
                "pass --region-width (e.g. 1000 or 2114) or use uniform-width BED intervals."
            )
        window_len = int(raw_len)
        resolved_offset = int(crop_offset) if crop_offset is not None else 0

    return region_intervals, window_len, resolved_offset


def _select_bigwig_sids(
    region_intervals: dict[str, tuple[str, int]],
    indices: np.ndarray | None = None,
    max_examples: int | None = None,
) -> list[str]:
    """Select ordered sequence IDs from *region_intervals* applying *indices* and *max_examples*."""
    ordered_sids = list(region_intervals.keys())
    if indices is not None:
        idx_arr = np.asarray(indices)
        if idx_arr.dtype == np.bool_:
            if idx_arr.shape != (len(ordered_sids),):
                raise ValueError(
                    f"Boolean indices length ({idx_arr.shape[0]}) does not match "
                    f"number of regions ({len(ordered_sids)})"
                )
            selected_sids = [sid for sid, keep in zip(ordered_sids, idx_arr) if keep]
        else:
            selected_sids = [ordered_sids[int(i)] for i in idx_arr]
    else:
        selected_sids = ordered_sids

    if max_examples is not None:
        selected_sids = selected_sids[: max(0, int(max_examples))]
    return selected_sids


def _extract_bigwig_batch(
    reader: Any,
    bw_chroms: dict[str, int],
    read_bigwig_fn: Any,
    fasta_fh: IO[bytes],
    fai: dict[str, tuple[int, int, int, int]],
    p_fa: Path,
    region_intervals: dict[str, tuple[str, int]],
    selected_sids: list[str],
    *,
    window_len: int,
    crop_offset: int,
    n_jobs: int,
    out_dtype: np.dtype,
    projected_only: bool,
) -> AttributionBatch:
    """Extract one :class:`AttributionBatch` from open FASTA + ``BigWigReader`` handles."""
    n_seqs = len(selected_sids)
    n_bytes = (window_len + 3) >> 2
    if n_seqs == 0:
        empty_shape = (0, window_len) if projected_only else (0, 4, window_len)
        return AttributionBatch(
            attributions=np.zeros(empty_shape, dtype=out_dtype),
            packed_bases=np.zeros((0, n_bytes), dtype=np.uint8),
            sequence_ids=[],
        )

    base_indices = np.zeros((n_seqs, window_len), dtype=np.uint8)
    valid_mask = np.zeros((n_seqs, window_len), dtype=np.bool_)
    chroms_q: list[str] = []
    starts_q: list[int] = []

    for i, sid in enumerate(selected_sids):
        chrom, reg_start = region_intervals[sid]
        s = int(reg_start) + int(crop_offset)
        e = s + window_len
        chroms_q.append(chrom)
        starts_q.append(s)

        entry = fai.get(chrom)
        if entry is None:
            raise ValueError(f"Chromosome '{chrom}' (region '{sid}') not found in FASTA '{p_fa}'")
        clen, offset, linebases, linewidth = entry
        read_s = max(0, s)
        read_e = min(clen, e)
        if read_s >= read_e:
            continue

        line_idx_s, col_s = divmod(read_s, linebases)
        line_idx_e, col_e = divmod(read_e - 1, linebases)
        byte_start = offset + line_idx_s * linewidth + col_s
        byte_end = offset + line_idx_e * linewidth + col_e + 1
        fasta_fh.seek(byte_start)
        raw = fasta_fh.read(byte_end - byte_start)
        if linewidth > linebases:
            raw = raw.replace(b"\n", b"").replace(b"\r", b"")
        n_read = read_e - read_s
        arr = np.frombuffer(raw[:n_read], dtype=np.uint8)
        dst_lo = read_s - s
        dst_hi = dst_lo + arr.size
        base_indices[i, dst_lo:dst_hi] = _ASCII_BASE[arr]
        valid_mask[i, dst_lo:dst_hi] = _ASCII_VALID[arr]

    packed_bases = pack_bases_2bit(base_indices)
    if projected_only:
        del base_indices

    in_rows: list[int] = []
    in_chroms: list[str] = []
    in_starts: list[int] = []
    clipped_rows: list[tuple[int, str, int, int, int]] = []

    for i, (chrom, s) in enumerate(zip(chroms_q, starts_q)):
        bw_len = bw_chroms.get(chrom)
        if bw_len is None:
            continue
        e = s + window_len
        if s >= 0 and e <= bw_len:
            in_rows.append(i)
            in_chroms.append(chrom)
            in_starts.append(s)
        else:
            rs = max(0, s)
            re = min(bw_len, e)
            if rs < re:
                clipped_rows.append((i, chrom, rs, re - rs, rs - s))

    if len(in_rows) == n_seqs:
        vals = read_bigwig_fn(
            reader,
            in_chroms,
            in_starts,
            width=window_len,
            n_jobs=max(1, int(n_jobs)),
            missing=0.0,
        )
        scalar_attr = np.nan_to_num(np.asarray(vals, dtype=np.float32), nan=0.0, copy=False)
    else:
        scalar_attr = np.zeros((n_seqs, window_len), dtype=np.float32)
        if in_rows:
            vals = read_bigwig_fn(
                reader,
                in_chroms,
                in_starts,
                width=window_len,
                n_jobs=max(1, int(n_jobs)),
                missing=0.0,
            )
            scalar_attr[np.asarray(in_rows, dtype=np.int64)] = np.nan_to_num(
                np.asarray(vals, dtype=np.float32), nan=0.0, copy=False
            )

    for i, chrom, rs, sub_w, dst_lo in clipped_rows:
        sub = read_bigwig_fn(reader, [chrom], [rs], width=sub_w, n_jobs=1, missing=0.0)
        scalar_attr[i, dst_lo : dst_lo + sub_w] = np.nan_to_num(
            np.asarray(sub[0], dtype=np.float32), nan=0.0
        )

    # Zero out positions where FASTA base is N or out-of-bounds (matches OHE-masked .npz)
    scalar_attr[~valid_mask] = 0.0
    del valid_mask

    if projected_only:
        return AttributionBatch(
            attributions=np.ascontiguousarray(scalar_attr, dtype=out_dtype),
            packed_bases=packed_bases,
            sequence_ids=selected_sids,
        )

    attr_4 = np.zeros((n_seqs, 4, window_len), dtype=out_dtype)
    row_idx = np.arange(n_seqs, dtype=np.int64)[:, None]
    col_idx = np.arange(window_len, dtype=np.int64)[None, :]
    attr_4[row_idx, base_indices, col_idx] = scalar_attr

    return AttributionBatch(
        attributions=attr_4,
        packed_bases=packed_bases,
        sequence_ids=selected_sids,
    )


def sample_calibration_from_bigwig(
    attr_bw: str | Path,
    fasta_path: str | Path,
    region_intervals: dict[str, tuple[str, int]],
    *,
    window_len: int,
    crop_offset: int = 0,
    indices: np.ndarray | None = None,
    max_examples: int | None = None,
    max_windows: int = 20_000,
    seed: int = 0,
    n_jobs: int = 4,
    compute_bg_freqs: bool = True,
    fasta_index: dict[str, tuple[int, int, int, int]] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Compute exact out-of-core calibration samples and ``bg_freqs`` from BigWig + FASTA.

    Produces 0-ULP bit-for-bit identical ``(bg_windows, bg_proj_windows, bg_freqs)``
    to running :func:`sample_bg_windows`, :func:`sample_projected_bg_windows`, and
    :func:`estimate_bg_freqs` on a full in-memory :class:`AttributionBatch`, while
    querying only ``<= max_windows`` single-bp BigWig positions (``width=1``).
    """
    if window_len <= 0:
        raise ValueError(f"window_len must be positive; got {window_len}")

    selected_sids = _select_bigwig_sids(
        region_intervals, indices=indices, max_examples=max_examples
    )
    n_seqs = len(selected_sids)
    total = n_seqs * window_len
    if total == 0:
        return [], [], np.full(4, 0.25, dtype=np.float64)

    if total <= max_windows:
        chosen = np.arange(total, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(total, size=max_windows, replace=False)

    m_chosen = int(chosen.size)
    map_idx = chosen // window_len
    cols = chosen % window_len
    order = np.argsort(map_idx, kind="mergesort")
    sorted_rows = map_idx[order]
    sorted_cols = cols[order]

    p_fa = Path(fasta_path)
    fai = load_fasta_index(p_fa) if fasta_index is None else fasta_index
    chosen_bases = np.zeros(m_chosen, dtype=np.uint8)
    chosen_valid = np.zeros(m_chosen, dtype=np.bool_)
    counts = np.zeros(4, dtype=np.int64)

    with p_fa.open("rb") as fasta_fh:
        if compute_bg_freqs:
            ptr = 0
            for i, sid in enumerate(selected_sids):
                chrom, reg_start = region_intervals[sid]
                entry = fai.get(chrom)
                if entry is None:
                    raise ValueError(
                        f"Chromosome '{chrom}' (region '{sid}') not found in FASTA '{p_fa}'"
                    )
                clen, offset, linebases, linewidth = entry
                s = int(reg_start) + int(crop_offset)
                e = s + window_len
                read_s = max(0, s)
                read_e = min(clen, e)
                if read_s >= read_e:
                    counts[0] += window_len
                    while ptr < m_chosen and int(sorted_rows[ptr]) == i:
                        ptr += 1
                    continue

                line_idx_s, col_s = divmod(read_s, linebases)
                line_idx_e, col_e = divmod(read_e - 1, linebases)
                byte_start = offset + line_idx_s * linewidth + col_s
                byte_end = offset + line_idx_e * linewidth + col_e + 1
                fasta_fh.seek(byte_start)
                raw = fasta_fh.read(byte_end - byte_start)
                if linewidth > linebases:
                    raw = raw.replace(b"\n", b"").replace(b"\r", b"")
                n_read = read_e - read_s
                arr = np.frombuffer(raw[:n_read], dtype=np.uint8)
                counts += np.bincount(_ASCII_BASE[arr], minlength=4)
                counts[0] += window_len - arr.size

                dst_lo = read_s - s
                dst_hi = dst_lo + arr.size
                while ptr < m_chosen and int(sorted_rows[ptr]) == i:
                    c = int(sorted_cols[ptr])
                    if dst_lo <= c < dst_hi:
                        ch = int(arr[c - dst_lo])
                        chosen_bases[ptr] = _ASCII_BASE[ch]
                        chosen_valid[ptr] = _ASCII_VALID[ch]
                    ptr += 1
        else:
            for ptr in range(m_chosen):
                sid = selected_sids[int(sorted_rows[ptr])]
                chrom, reg_start = region_intervals[sid]
                entry = fai.get(chrom)
                if entry is None:
                    raise ValueError(
                        f"Chromosome '{chrom}' (region '{sid}') not found in FASTA '{p_fa}'"
                    )
                clen, offset, linebases, linewidth = entry
                pos = int(reg_start) + int(crop_offset) + int(sorted_cols[ptr])
                if 0 <= pos < clen:
                    line_idx, col_in_line = divmod(pos, linebases)
                    fasta_fh.seek(offset + line_idx * linewidth + col_in_line)
                    b_raw = fasta_fh.read(1)
                    if b_raw:
                        ch = b_raw[0]
                        chosen_bases[ptr] = _ASCII_BASE[ch]
                        chosen_valid[ptr] = _ASCII_VALID[ch]

    from figwig import BigWigReader, read_bigwig

    reader = BigWigReader(attr_bw)
    bw_chroms = reader.chrom_sizes

    q_dst: list[int] = []
    q_chroms: list[str] = []
    q_starts: list[int] = []
    for ptr in range(m_chosen):
        if not chosen_valid[ptr]:
            continue
        sid = selected_sids[int(sorted_rows[ptr])]
        chrom, reg_start = region_intervals[sid]
        bw_len = bw_chroms.get(chrom)
        if bw_len is None:
            continue
        pos = int(reg_start) + int(crop_offset) + int(sorted_cols[ptr])
        if 0 <= pos < bw_len:
            q_dst.append(ptr)
            q_chroms.append(chrom)
            q_starts.append(pos)

    vals_sorted = np.zeros(m_chosen, dtype=np.float64)
    if q_dst:
        vals = read_bigwig(
            reader,
            q_chroms,
            q_starts,
            width=1,
            n_jobs=max(1, int(n_jobs)),
            missing=0.0,
        )
        vals_f32 = np.nan_to_num(
            np.asarray(vals, dtype=np.float32).reshape(-1), nan=0.0, copy=False
        )
        vals_sorted[np.asarray(q_dst, dtype=np.int64)] = vals_f32.astype(np.float64)

    sampled_proj = np.zeros(m_chosen, dtype=np.float64)
    sampled_proj[order] = vals_sorted
    bases_orig = np.zeros(m_chosen, dtype=np.uint8)
    bases_orig[order] = chosen_bases
    sampled_hyp = np.zeros((4, m_chosen), dtype=np.float64)
    sampled_hyp[bases_orig, np.arange(m_chosen, dtype=np.int64)] = sampled_proj

    if compute_bg_freqs and counts.sum() > 0:
        counts_f = counts.astype(np.float64) + 1e-6
        bg_freqs = counts_f / counts_f.sum()
    else:
        bg_freqs = np.full(4, 0.25, dtype=np.float64)

    return [sampled_hyp], [sampled_proj.reshape(1, -1)], bg_freqs


def iter_attribution_batches_from_bigwig(
    attr_bw: str | Path,
    fasta_path: str | Path,
    region_intervals: dict[str, tuple[str, int]],
    *,
    window_len: int,
    crop_offset: int = 0,
    batch_size: int = 16384,
    indices: np.ndarray | None = None,
    max_examples: int | None = None,
    n_jobs: int = 4,
    dtype: np.dtype | type = np.float32,
    projected_only: bool = False,
    fasta_index: dict[str, tuple[int, int, int, int]] | None = None,
) -> Iterator[AttributionBatch]:
    """Stream projected attribution batches from a contribution BigWig and indexed FASTA.

    Opens the FASTA handle, ``.fai`` index, and ``figwig.BigWigReader`` once and
    yields :class:`AttributionBatch` chunks of at most *batch_size* sequences so
    peak RAM stays bounded for genome-scale region sets.
    """
    if window_len <= 0:
        raise ValueError(f"window_len must be positive; got {window_len}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive; got {batch_size}")

    selected_sids = _select_bigwig_sids(
        region_intervals, indices=indices, max_examples=max_examples
    )
    if not selected_sids:
        return

    out_dtype = np.dtype(dtype)
    p_fa = Path(fasta_path)
    fai = load_fasta_index(p_fa) if fasta_index is None else fasta_index

    from figwig import BigWigReader, read_bigwig

    reader = BigWigReader(attr_bw)
    bw_chroms = reader.chrom_sizes

    with p_fa.open("rb") as fasta_fh:
        for pos in range(0, len(selected_sids), batch_size):
            yield _extract_bigwig_batch(
                reader,
                bw_chroms,
                read_bigwig,
                fasta_fh,
                fai,
                p_fa,
                region_intervals,
                selected_sids[pos : pos + batch_size],
                window_len=window_len,
                crop_offset=crop_offset,
                n_jobs=n_jobs,
                out_dtype=out_dtype,
                projected_only=projected_only,
            )


def load_attribution_batch_from_bigwig(
    attr_bw: str | Path,
    fasta_path: str | Path,
    region_intervals: dict[str, tuple[str, int]],
    *,
    window_len: int,
    crop_offset: int = 0,
    indices: np.ndarray | None = None,
    max_examples: int | None = None,
    n_jobs: int = 4,
    dtype: np.dtype | type = np.float32,
    projected_only: bool = False,
    fasta_index: dict[str, tuple[int, int, int, int]] | None = None,
) -> AttributionBatch:
    """Load projected attribution maps from a contribution BigWig and indexed FASTA.

    Reads 2-bit DNA sequences from *fasta_path* (using ``<fasta>.fai`` when
    present) and scalar observed-base attribution tracks from *attr_bw* via
    ``figwig``. When *projected_only* is True, stores scalar observed-base scores
    directly in a compact 2-D ``(n, window_len)`` :class:`AttributionBatch`
    (4× smaller memory footprint); otherwise scatters into ``(n, 4, window_len)``.
    """
    if window_len <= 0:
        raise ValueError(f"window_len must be positive; got {window_len}")

    out_dtype = np.dtype(dtype)
    selected_sids = _select_bigwig_sids(
        region_intervals, indices=indices, max_examples=max_examples
    )
    if not selected_sids:
        n_bytes = (window_len + 3) >> 2
        empty_shape = (0, window_len) if projected_only else (0, 4, window_len)
        return AttributionBatch(
            attributions=np.zeros(empty_shape, dtype=out_dtype),
            packed_bases=np.zeros((0, n_bytes), dtype=np.uint8),
            sequence_ids=[],
        )

    p_fa = Path(fasta_path)
    fai = load_fasta_index(p_fa) if fasta_index is None else fasta_index

    from figwig import BigWigReader, read_bigwig

    reader = BigWigReader(attr_bw)
    bw_chroms = reader.chrom_sizes

    with p_fa.open("rb") as fasta_fh:
        return _extract_bigwig_batch(
            reader,
            bw_chroms,
            read_bigwig,
            fasta_fh,
            fai,
            p_fa,
            region_intervals,
            selected_sids,
            window_len=window_len,
            crop_offset=crop_offset,
            n_jobs=n_jobs,
            out_dtype=out_dtype,
            projected_only=projected_only,
        )
