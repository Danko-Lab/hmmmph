"""NumPy ``.npz`` streaming and attribution-array I/O."""

from __future__ import annotations

import importlib
import sys
import zipfile
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import IO

import numba
import numpy as np
from numpy.lib import format as np_format

from hmmmph.types import (
    _INDEX_TO_ASCII,
    AttributionBatch,
    AttributionMap,
    pack_bases_2bit,
    unpack_bases_2bit_1d,
)


@numba.njit(cache=True, nogil=True)
def _pack_ohe_chunk_2bit(
    ohe_chunk: np.ndarray,
    offset: int,
    out_len: int,
    out_packed: np.ndarray,
    out_row_start: int,
) -> None:
    """Fused argmax + 2-bit DNA byte-packing directly from an OHE chunk ``(B, 4, N)``."""
    B = ohe_chunk.shape[0]
    n_bytes = (out_len + 3) >> 2
    for i in range(B):
        dst_row = out_row_start + i
        for b_idx in range(n_bytes):
            byte_val = 0
            base_pos = offset + (b_idx << 2)
            rem = out_len - (b_idx << 2)
            if rem > 4:
                rem = 4
            for r in range(rem):
                p = base_pos + r
                v0 = ohe_chunk[i, 0, p]
                v1 = ohe_chunk[i, 1, p]
                v2 = ohe_chunk[i, 2, p]
                v3 = ohe_chunk[i, 3, p]
                best_b = 0
                best_v = v0
                if v1 > best_v:
                    best_v = v1
                    best_b = 1
                if v2 > best_v:
                    best_v = v2
                    best_b = 2
                if v3 > best_v:
                    best_v = v3
                    best_b = 3
                byte_val |= best_b << (r << 1)
            out_packed[dst_row, b_idx] = byte_val


@numba.njit(cache=True, nogil=True)
def _pack_ohe_and_project_chunk(
    attr_chunk: np.ndarray,
    ohe_chunk: np.ndarray,
    offset: int,
    out_len: int,
    out_attr: np.ndarray,
    out_packed: np.ndarray,
    out_row_start: int,
) -> None:
    """Fused OHE 2-bit packing + observed-base scalar projection into ``(n, out_len)``."""
    B = ohe_chunk.shape[0]
    n_bytes = (out_len + 3) >> 2
    for i in range(B):
        dst_row = out_row_start + i
        for b_idx in range(n_bytes):
            byte_val = 0
            dst_base = b_idx << 2
            base_pos = offset + dst_base
            rem = out_len - dst_base
            if rem > 4:
                rem = 4
            for r in range(rem):
                p = base_pos + r
                v0 = ohe_chunk[i, 0, p]
                v1 = ohe_chunk[i, 1, p]
                v2 = ohe_chunk[i, 2, p]
                v3 = ohe_chunk[i, 3, p]
                best_b = 0
                best_v = v0
                if v1 > best_v:
                    best_v = v1
                    best_b = 1
                if v2 > best_v:
                    best_v = v2
                    best_b = 2
                if v3 > best_v:
                    best_v = v3
                    best_b = 3
                byte_val |= best_b << (r << 1)
                out_attr[dst_row, dst_base + r] = attr_chunk[i, best_b, p]
            out_packed[dst_row, b_idx] = byte_val


def _read_exact(fh: IO[bytes], n_bytes: int) -> bytes:
    """Read exactly *n_bytes* from a binary stream (handling short ZipExtFile reads)."""
    if n_bytes <= 0:
        return b""
    buf = fh.read(n_bytes)
    if len(buf) == n_bytes:
        return buf
    chunks = [buf]
    got = len(buf)
    while got < n_bytes:
        piece = fh.read(n_bytes - got)
        if not piece:
            break
        chunks.append(piece)
        got += len(piece)
    return b"".join(chunks)


def _select_npz_member(
    zf: zipfile.ZipFile,
    path: str | Path,
    label: str,
    *,
    key: str | None = None,
    warn_fallback: bool = True,
) -> str:
    """Select the target ``.npy`` member from an open ``.npz`` ZipFile."""
    npy_names = [n for n in zf.namelist() if n.endswith(".npy")]
    if not npy_names:
        raise ValueError(f"{label} file '{path}' contains no arrays")
    if key is not None:
        target = f"{key}.npy"
        if target not in npy_names:
            raise ValueError(
                f"Key '{key}' not found in '{path}'; available: {[n[:-4] for n in npy_names]}"
            )
        return target
    if "arr_0.npy" in npy_names:
        return "arr_0.npy"
    keys = [n[:-4] for n in npy_names]
    if warn_fallback:
        print(
            f"Warning: {label} file '{path}' has no 'arr_0' key; "
            f"using first key '{keys[0]}'. Keys present: {keys}",
            file=sys.stderr,
        )
    return npy_names[0]


def _read_npy_header(fh: IO[bytes]) -> tuple[tuple[int, ...], bool, np.dtype]:
    """Read ``(shape, fortran_order, dtype)`` from an open ``.npy`` stream."""
    version = np_format.read_magic(fh)
    if version == (1, 0):
        return np_format.read_array_header_1_0(fh)
    if version == (2, 0):
        return np_format.read_array_header_2_0(fh)
    read_header = getattr(np_format, "_read_array_header", None)
    if read_header is None:
        format_impl = importlib.import_module("numpy.lib._format_impl")
        read_header = getattr(format_impl, "_read_array_header")
    return read_header(fh, version)


def _compute_max_rows(indices: np.ndarray | None, max_examples: int | None) -> int | None:
    """Return the minimum leading row prefix needed from an archive, or ``None``."""
    if indices is None:
        return int(max_examples) if max_examples is not None else None
    idx_arr = np.asarray(indices)
    if idx_arr.dtype != np.bool_ and idx_arr.size > 0:
        idx_int = idx_arr.astype(np.int64, copy=False)
        if int(np.min(idx_int)) >= 0:
            return int(np.max(idx_int)) + 1
    return None


def _resolve_crop_bounds(seq_len: int, crop_width: int | None) -> tuple[int, int]:
    """Return ``(offset, out_len)`` for an optional centered crop of *crop_width*."""
    if crop_width is None:
        return 0, seq_len
    if crop_width <= 0 or crop_width > seq_len:
        raise ValueError(f"crop_width must be in [1, {seq_len}]; got {crop_width}")
    return (seq_len - crop_width) // 2, crop_width


def _load_npz_array(
    path: str | Path,
    label: str,
    *,
    key: str | None = None,
    max_rows: int | None = None,
    min_ndim: int = 1,
    warn_fallback: bool = True,
) -> np.ndarray:
    """Load an array from an ``.npz`` file, streaming only *max_rows* when possible."""
    p = Path(path)
    if max_rows is not None and max_rows >= 0 and zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as zf:
            member = _select_npz_member(zf, path, label, key=key, warn_fallback=warn_fallback)
            with zf.open(member) as fh:
                shape, fortran, dtype = _read_npy_header(fh)
                if not fortran and len(shape) >= min_ndim and max_rows < shape[0]:
                    row_elems = int(np.prod(shape[1:], dtype=np.int64))
                    n_bytes = int(max_rows) * row_elems * dtype.itemsize
                    raw = _read_exact(fh, n_bytes)
                    return np.frombuffer(raw, dtype=dtype).reshape((max_rows, *shape[1:])).copy()

    with np.load(p) as data:
        keys = list(data.keys())
        if not keys:
            raise ValueError(f"{label} file '{path}' contains no arrays")
        if key is not None:
            if key not in data:
                raise ValueError(f"Key '{key}' not found in '{path}'; available: {keys}")
            return np.asarray(data[key])
        if "arr_0" in data:
            return np.asarray(data["arr_0"])
        if warn_fallback:
            print(
                f"Warning: {label} file '{path}' has no 'arr_0' key; "
                f"using first key '{keys[0]}'. Keys present: {keys}",
                file=sys.stderr,
            )
        return np.asarray(data[keys[0]])


def _validate_attr_ohe_shapes(shape_a: tuple[int, ...], shape_o: tuple[int, ...]) -> None:
    """Validate that attr and ohe arrays share shape ``(n, 4, N)``."""
    if len(shape_a) != 3:
        raise ValueError(f"attr array must be 3-D (n, 4, N); got shape {shape_a}")
    if len(shape_o) != 3:
        raise ValueError(f"ohe array must be 3-D (n, 4, N); got shape {shape_o}")
    if shape_a[1] != 4:
        raise ValueError(f"attr array must have 4 channels (axis 1); got shape {shape_a}")
    if shape_o[1] != 4:
        raise ValueError(f"ohe array must have 4 channels (axis 1); got shape {shape_o}")
    if shape_a != shape_o:
        raise ValueError(
            f"attr and ohe arrays must have the same shape; got {shape_a} and {shape_o}"
        )


def _warn_if_projected(
    attr_path: str | Path,
    attr_sample: np.ndarray,
    ohe_sample: np.ndarray,
) -> None:
    """Emit a stderr warning when *attr_sample* looks like OHE-masked projected scores."""
    if is_projected_attribution_array(attr_sample, ohe_sample):
        print(
            f"Warning: attr file '{attr_path}' appears to contain OHE-masked "
            "projected contribution scores (unobserved channels are >99% zero). "
            "Use --attr-mode projected (or supply dense hypothetical attributions "
            "for hypothetical/hybrid modes).",
            file=sys.stderr,
        )


def is_projected_attribution_array(
    attr_data: np.ndarray,
    ohe_data: np.ndarray,
    max_examples: int = 64,
) -> bool:
    """Return True if *attr_data* looks like OHE-masked projected attributions.

    Projected (actual) contribution arrays are nonzero only on the observed
    base channel (``ohe_data != 0``) and identically zero on the three
    unobserved channels. Dense hypothetical contribution arrays carry nonzero
    counterfactual scores on the unobserved channels.
    """
    if attr_data.shape[0] == 0 or attr_data.shape[2] == 0:
        return False

    n_check = min(attr_data.shape[0], max_examples)
    attr_sample = attr_data[:n_check]
    ohe_sample = ohe_data[:n_check]

    on_mask = ohe_sample != 0
    off_mask = ~on_mask
    if not np.any(on_mask) or not np.any(off_mask):
        return False

    if not bool(np.any(attr_sample[on_mask] != 0.0)):
        return False

    return float(np.mean(attr_sample[off_mask] == 0.0)) > 0.99


def peek_npz_shape(path: str | Path) -> tuple[int, ...]:
    """Return the shape of the leading array in an ``.npz`` without reading its data."""
    p = Path(path)
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as zf:
            member = _select_npz_member(zf, path, "NPZ", warn_fallback=False)
            with zf.open(member) as fh:
                shape, _, _ = _read_npy_header(fh)
                return tuple(int(d) for d in shape)
    with np.load(p) as data:
        key = "arr_0" if "arr_0" in data else list(data.keys())[0]
        return tuple(int(d) for d in data[key].shape)


def peek_npz_seq_len(path: str | Path) -> int:
    """Return the sequence length (last axis) of the leading array in an npz without reading it."""
    return int(peek_npz_shape(path)[-1])


def is_npz_seekable(path: str | Path) -> bool:
    """Return True if the leading ``.npy`` member of an ``.npz`` is uncompressed & C-order."""
    p = Path(path)
    if not zipfile.is_zipfile(p):
        return False
    with zipfile.ZipFile(p) as zf:
        member = _select_npz_member(zf, path, "NPZ", warn_fallback=False)
        info = zf.getinfo(member)
        if info.compress_type != zipfile.ZIP_STORED:
            return False
        with zf.open(member) as fh:
            if not fh.seekable():
                return False
            _, fortran, _ = _read_npy_header(fh)
            return not fortran


def _warmup_npz_packers(
    seq_len: int,
    offset: int,
    out_len: int,
    dtype_a: np.dtype,
    dtype_o: np.dtype,
    out_dtype: np.dtype,
    projected_only: bool,
) -> tuple[bool, bool, np.dtype, np.dtype]:
    """Warm up Numba OHE/projection packers once before concurrent streaming."""
    need_cast_a = dtype_a == np.float16
    need_cast_o = dtype_o == np.float16
    a_numba_dtype = out_dtype if need_cast_a else dtype_a
    o_numba_dtype = np.dtype(np.float32) if need_cast_o else dtype_o
    n_bytes = (out_len + 3) >> 2
    dummy_packed = np.empty((1, n_bytes), dtype=np.uint8)
    if projected_only:
        dummy_attr = np.empty((1, out_len), dtype=out_dtype)
        _pack_ohe_and_project_chunk(
            np.zeros((1, 4, seq_len), dtype=a_numba_dtype),
            np.zeros((1, 4, seq_len), dtype=o_numba_dtype),
            offset,
            out_len,
            dummy_attr,
            dummy_packed,
            0,
        )
    else:
        _pack_ohe_chunk_2bit(
            np.zeros((1, 4, seq_len), dtype=o_numba_dtype),
            offset,
            out_len,
            dummy_packed,
            0,
        )
    return need_cast_a, need_cast_o, a_numba_dtype, o_numba_dtype


def _read_npz_batch_from_streams(
    fh_attr: IO[bytes],
    fh_ohe: IO[bytes],
    n_take: int,
    seq_len: int,
    dtype_a: np.dtype,
    dtype_o: np.dtype,
    offset: int,
    out_len: int,
    out_dtype: np.dtype,
    projected_only: bool,
    step: int,
    io_pool: ThreadPoolExecutor,
    need_cast_a: bool,
    need_cast_o: bool,
    a_numba_dtype: np.dtype,
    o_numba_dtype: np.dtype,
    *,
    seq_id_start: int = 0,
    warn_projected_path: str | Path | None = None,
) -> AttributionBatch:
    """Read *n_take* contiguous rows from open ``.npy`` streams into a batch."""
    row_elems = 4 * seq_len
    a_row_bytes = row_elems * dtype_a.itemsize
    o_row_bytes = row_elems * dtype_o.itemsize
    out_packed = np.empty((n_take, (out_len + 3) >> 2), dtype=np.uint8)

    if projected_only:
        out_attr = np.empty((n_take, out_len), dtype=out_dtype)
        pos = 0
        while pos < n_take:
            take = min(step, n_take - pos)
            f_a = io_pool.submit(_read_exact, fh_attr, take * a_row_bytes)
            f_o = io_pool.submit(_read_exact, fh_ohe, take * o_row_bytes)
            chunk_a = np.frombuffer(f_a.result(), dtype=dtype_a).reshape((take, 4, seq_len))
            chunk_o = np.frombuffer(f_o.result(), dtype=dtype_o).reshape((take, 4, seq_len))
            if need_cast_a:
                chunk_a = chunk_a.astype(a_numba_dtype, copy=False)
            if need_cast_o:
                chunk_o = chunk_o.astype(o_numba_dtype, copy=False)
            _pack_ohe_and_project_chunk(
                chunk_a, chunk_o, offset, out_len, out_attr, out_packed, pos
            )
            pos += take
        return AttributionBatch(
            attributions=out_attr,
            packed_bases=out_packed,
            sequence_ids=[str(i) for i in range(seq_id_start, seq_id_start + n_take)],
        )

    out_attr = np.empty((n_take, 4, out_len), dtype=out_dtype)
    first_attr_sample: list[np.ndarray] = []
    first_ohe_sample: list[np.ndarray] = []
    check_proj = warn_projected_path is not None

    def _stream_attr() -> None:
        pos_a = 0
        while pos_a < n_take:
            take = min(step, n_take - pos_a)
            raw_a = _read_exact(fh_attr, take * a_row_bytes)
            chunk_a = np.frombuffer(raw_a, dtype=dtype_a).reshape((take, 4, seq_len))
            chunk_a_crop = (
                chunk_a[:, :, offset : offset + out_len]
                if (offset != 0 or out_len != seq_len)
                else chunk_a
            )
            if check_proj and pos_a == 0:
                first_attr_sample.append(chunk_a_crop[:64].copy())
            out_attr[pos_a : pos_a + take] = chunk_a_crop
            pos_a += take

    def _stream_ohe() -> None:
        pos_o = 0
        while pos_o < n_take:
            take = min(step, n_take - pos_o)
            raw_o = _read_exact(fh_ohe, take * o_row_bytes)
            chunk_o = np.frombuffer(raw_o, dtype=dtype_o).reshape((take, 4, seq_len))
            if check_proj and pos_o == 0:
                chunk_o_crop = (
                    chunk_o[:, :, offset : offset + out_len]
                    if (offset != 0 or out_len != seq_len)
                    else chunk_o
                )
                first_ohe_sample.append(chunk_o_crop[:64].copy())
            if need_cast_o:
                chunk_o = chunk_o.astype(o_numba_dtype, copy=False)
            _pack_ohe_chunk_2bit(chunk_o, offset, out_len, out_packed, pos_o)
            pos_o += take

    f_a = io_pool.submit(_stream_attr)
    f_o = io_pool.submit(_stream_ohe)
    f_a.result()
    f_o.result()

    if warn_projected_path is not None and first_attr_sample and first_ohe_sample:
        _warn_if_projected(warn_projected_path, first_attr_sample[0], first_ohe_sample[0])

    return AttributionBatch(
        attributions=out_attr,
        packed_bases=out_packed,
        sequence_ids=[str(i) for i in range(seq_id_start, seq_id_start + n_take)],
    )


def sample_attribution_batch_npz(
    attr_path: str | Path,
    ohe_path: str | Path,
    row_ranges: Sequence[tuple[int, int]],
    *,
    crop_width: int | None = None,
    dtype: np.dtype | type = np.float32,
    chunk_rows: int = 2048,
    projected_only: bool = False,
) -> AttributionBatch:
    """Read selected ``(start, end)`` row blocks from uncompressed seekable ``.npz`` files."""
    out_dtype = np.dtype(dtype)
    p_attr = Path(attr_path)
    p_ohe = Path(ohe_path)

    with zipfile.ZipFile(p_attr) as zf_attr, zipfile.ZipFile(p_ohe) as zf_ohe:
        m_attr = _select_npz_member(zf_attr, attr_path, "attr", warn_fallback=False)
        m_ohe = _select_npz_member(zf_ohe, ohe_path, "ohe", warn_fallback=False)
        if (
            zf_attr.getinfo(m_attr).compress_type != zipfile.ZIP_STORED
            or zf_ohe.getinfo(m_ohe).compress_type != zipfile.ZIP_STORED
        ):
            raise ValueError("sample_attribution_batch_npz requires uncompressed ZIP_STORED npz")
        with zf_attr.open(m_attr) as fh_attr, zf_ohe.open(m_ohe) as fh_ohe:
            if not fh_attr.seekable() or not fh_ohe.seekable():
                raise ValueError(
                    "sample_attribution_batch_npz requires uncompressed ZIP_STORED npz"
                )
            shape_a, fortran_a, dtype_a = _read_npy_header(fh_attr)
            shape_o, fortran_o, dtype_o = _read_npy_header(fh_ohe)
            _validate_attr_ohe_shapes(shape_a, shape_o)
            if fortran_a or fortran_o:
                raise ValueError("sample_attribution_batch_npz requires C-order arrays")

            n_total, _, seq_len = shape_a
            offset, out_len = _resolve_crop_bounds(seq_len, crop_width)
            data_start_a = fh_attr.tell()
            data_start_o = fh_ohe.tell()
            row_elems = 4 * seq_len
            a_row_bytes = row_elems * dtype_a.itemsize
            o_row_bytes = row_elems * dtype_o.itemsize

            valid_ranges: list[tuple[int, int]] = []
            for r_start, r_end in row_ranges:
                s = max(0, int(r_start))
                e = min(n_total, int(r_end))
                if e > s:
                    valid_ranges.append((s, e))

            n_out = sum(e - s for s, e in valid_ranges)
            out_packed = np.empty((n_out, (out_len + 3) >> 2), dtype=np.uint8)
            if projected_only:
                out_attr = np.empty((n_out, out_len), dtype=out_dtype)
            else:
                out_attr = np.empty((n_out, 4, out_len), dtype=out_dtype)
            if n_out == 0:
                return AttributionBatch(
                    attributions=out_attr, packed_bases=out_packed, sequence_ids=[]
                )

            need_cast_a, need_cast_o, a_numba_dtype, o_numba_dtype = _warmup_npz_packers(
                seq_len, offset, out_len, dtype_a, dtype_o, out_dtype, projected_only
            )
            step = max(1, int(chunk_rows))
            seq_ids: list[str] = []
            dst_pos = 0
            with ThreadPoolExecutor(max_workers=2) as io_pool:
                for r_start, r_end in valid_ranges:
                    fh_attr.seek(data_start_a + r_start * a_row_bytes)
                    fh_ohe.seek(data_start_o + r_start * o_row_bytes)
                    rem = r_end - r_start
                    cur_src = r_start
                    while rem > 0:
                        take = min(step, rem)
                        f_a = io_pool.submit(_read_exact, fh_attr, take * a_row_bytes)
                        f_o = io_pool.submit(_read_exact, fh_ohe, take * o_row_bytes)
                        chunk_a = np.frombuffer(f_a.result(), dtype=dtype_a).reshape(
                            (take, 4, seq_len)
                        )
                        chunk_o = np.frombuffer(f_o.result(), dtype=dtype_o).reshape(
                            (take, 4, seq_len)
                        )
                        if projected_only:
                            if need_cast_a:
                                chunk_a = chunk_a.astype(a_numba_dtype, copy=False)
                            if need_cast_o:
                                chunk_o = chunk_o.astype(o_numba_dtype, copy=False)
                            _pack_ohe_and_project_chunk(
                                chunk_a, chunk_o, offset, out_len, out_attr, out_packed, dst_pos
                            )
                        else:
                            chunk_a_crop = (
                                chunk_a[:, :, offset : offset + out_len]
                                if (offset != 0 or out_len != seq_len)
                                else chunk_a
                            )
                            out_attr[dst_pos : dst_pos + take] = chunk_a_crop
                            if need_cast_o:
                                chunk_o = chunk_o.astype(o_numba_dtype, copy=False)
                            _pack_ohe_chunk_2bit(chunk_o, offset, out_len, out_packed, dst_pos)
                        seq_ids.extend(str(i) for i in range(cur_src, cur_src + take))
                        dst_pos += take
                        cur_src += take
                        rem -= take

            return AttributionBatch(
                attributions=out_attr,
                packed_bases=out_packed,
                sequence_ids=seq_ids,
            )


def iter_attribution_batches(
    attr_path: str | Path,
    ohe_path: str | Path,
    *,
    batch_size: int = 16384,
    indices: np.ndarray | None = None,
    max_examples: int | None = None,
    crop_width: int | None = None,
    warn_projected: bool = True,
    dtype: np.dtype | type = np.float32,
    chunk_rows: int = 2048,
    projected_only: bool = False,
) -> Iterator[AttributionBatch]:
    """Stream attribution maps from ``.npz`` files as fixed-size :class:`AttributionBatch` chunks.

    When *indices* is ``None`` and both inputs are standard C-order ``.npz`` zip
    archives, each yielded batch is read directly from the open zip streams so
    peak memory stays proportional to *batch_size* rather than total dataset size.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive; got {batch_size}")

    out_dtype = np.dtype(dtype)
    p_attr = Path(attr_path)
    p_ohe = Path(ohe_path)
    step = max(1, int(chunk_rows))

    if indices is None and zipfile.is_zipfile(p_attr) and zipfile.is_zipfile(p_ohe):
        with zipfile.ZipFile(p_attr) as zf_attr, zipfile.ZipFile(p_ohe) as zf_ohe:
            m_attr = _select_npz_member(zf_attr, attr_path, "attr")
            m_ohe = _select_npz_member(zf_ohe, ohe_path, "ohe")
            with zf_attr.open(m_attr) as fh_attr, zf_ohe.open(m_ohe) as fh_ohe:
                shape_a, fortran_a, dtype_a = _read_npy_header(fh_attr)
                shape_o, fortran_o, dtype_o = _read_npy_header(fh_ohe)
                _validate_attr_ohe_shapes(shape_a, shape_o)

                if not fortran_a and not fortran_o:
                    n_total, _, seq_len = shape_a
                    n_out = (
                        n_total if max_examples is None else min(n_total, max(0, int(max_examples)))
                    )
                    offset, out_len = _resolve_crop_bounds(seq_len, crop_width)
                    if n_out == 0:
                        return

                    need_cast_a, need_cast_o, a_numba_dtype, o_numba_dtype = _warmup_npz_packers(
                        seq_len, offset, out_len, dtype_a, dtype_o, out_dtype, projected_only
                    )
                    with ThreadPoolExecutor(max_workers=2) as io_pool:
                        pos = 0
                        while pos < n_out:
                            take = min(batch_size, n_out - pos)
                            yield _read_npz_batch_from_streams(
                                fh_attr,
                                fh_ohe,
                                take,
                                seq_len,
                                dtype_a,
                                dtype_o,
                                offset,
                                out_len,
                                out_dtype,
                                projected_only,
                                step,
                                io_pool,
                                need_cast_a,
                                need_cast_o,
                                a_numba_dtype,
                                o_numba_dtype,
                                seq_id_start=pos,
                                warn_projected_path=(
                                    attr_path if (warn_projected and pos == 0) else None
                                ),
                            )
                            pos += take
                    return

    # General fallback (explicit indices or Fortran-ordered / non-zip inputs)
    full = load_attribution_batch(
        attr_path,
        ohe_path,
        indices=indices,
        max_examples=max_examples,
        crop_width=crop_width,
        warn_projected=warn_projected,
        dtype=dtype,
        chunk_rows=chunk_rows,
        projected_only=projected_only,
    )
    n_seqs = full.n_sequences
    seq_ids = full.sequence_ids or [str(i) for i in range(n_seqs)]
    for pos in range(0, n_seqs, batch_size):
        end = min(pos + batch_size, n_seqs)
        yield AttributionBatch(
            attributions=np.ascontiguousarray(full.attributions[pos:end]),
            packed_bases=np.ascontiguousarray(full.packed_bases[pos:end]),
            sequence_ids=seq_ids[pos:end],
        )


def load_attribution_batch(
    attr_path: str | Path,
    ohe_path: str | Path,
    indices: np.ndarray | None = None,
    *,
    max_examples: int | None = None,
    crop_width: int | None = None,
    warn_projected: bool = True,
    dtype: np.dtype | type = np.float32,
    chunk_rows: int = 2048,
    projected_only: bool = False,
) -> AttributionBatch:
    """Load attribution maps into a compact contiguous :class:`AttributionBatch`.

    Streams chunks directly from ``.npz`` zip archives when *indices* is ``None``,
    cropping on the fly into a single pre-allocated ``(n, 4, L)`` array (or
    2-D ``(n, L)`` observed-base scalar array when *projected_only* is True) and
    2-bit packed base array. This avoids materializing full uncropped arrays,
    ``float64`` copies, or per-sequence Python strings.
    """
    out_dtype = np.dtype(dtype)
    p_attr = Path(attr_path)
    p_ohe = Path(ohe_path)

    # Fast streaming path when reading leading/all rows from standard .npz archives
    if indices is None and zipfile.is_zipfile(p_attr) and zipfile.is_zipfile(p_ohe):
        with zipfile.ZipFile(p_attr) as zf_attr, zipfile.ZipFile(p_ohe) as zf_ohe:
            m_attr = _select_npz_member(zf_attr, attr_path, "attr")
            m_ohe = _select_npz_member(zf_ohe, ohe_path, "ohe")
            with zf_attr.open(m_attr) as fh_attr, zf_ohe.open(m_ohe) as fh_ohe:
                shape_a, fortran_a, dtype_a = _read_npy_header(fh_attr)
                shape_o, fortran_o, dtype_o = _read_npy_header(fh_ohe)
                _validate_attr_ohe_shapes(shape_a, shape_o)

                if not fortran_a and not fortran_o:
                    n_total, _, seq_len = shape_a
                    n_out = (
                        n_total if max_examples is None else min(n_total, max(0, int(max_examples)))
                    )
                    offset, out_len = _resolve_crop_bounds(seq_len, crop_width)
                    if n_out == 0:
                        empty_shape = (0, out_len) if projected_only else (0, 4, out_len)
                        return AttributionBatch(
                            attributions=np.empty(empty_shape, dtype=out_dtype),
                            packed_bases=np.empty((0, (out_len + 3) >> 2), dtype=np.uint8),
                            sequence_ids=[],
                        )

                    need_cast_a, need_cast_o, a_numba_dtype, o_numba_dtype = _warmup_npz_packers(
                        seq_len, offset, out_len, dtype_a, dtype_o, out_dtype, projected_only
                    )
                    with ThreadPoolExecutor(max_workers=2) as io_pool:
                        return _read_npz_batch_from_streams(
                            fh_attr,
                            fh_ohe,
                            n_out,
                            seq_len,
                            dtype_a,
                            dtype_o,
                            offset,
                            out_len,
                            out_dtype,
                            projected_only,
                            max(1, int(chunk_rows)),
                            io_pool,
                            need_cast_a,
                            need_cast_o,
                            a_numba_dtype,
                            o_numba_dtype,
                            seq_id_start=0,
                            warn_projected_path=attr_path if warn_projected else None,
                        )

    # General path (explicit indices or Fortran-ordered / non-zip inputs)
    max_rows = _compute_max_rows(indices, max_examples)
    attr_data = _load_npz_array(attr_path, "attr", max_rows=max_rows)
    ohe_data = _load_npz_array(ohe_path, "ohe", max_rows=max_rows)
    _validate_attr_ohe_shapes(attr_data.shape, ohe_data.shape)

    if indices is not None:
        idx_arr = np.asarray(indices)
        attr_data = attr_data[idx_arr]
        ohe_data = ohe_data[idx_arr]
        if idx_arr.dtype == np.bool_:
            seq_ids = [str(int(i)) for i in np.flatnonzero(idx_arr)]
        else:
            seq_ids = [str(int(i)) for i in idx_arr]
    else:
        seq_ids = [str(i) for i in range(attr_data.shape[0])]

    if max_examples is not None:
        attr_data = attr_data[:max_examples]
        ohe_data = ohe_data[:max_examples]
        seq_ids = seq_ids[:max_examples]

    if crop_width is not None:
        offset, out_len = _resolve_crop_bounds(attr_data.shape[2], crop_width)
        attr_data = attr_data[:, :, offset : offset + out_len]
        ohe_data = ohe_data[:, :, offset : offset + out_len]

    if warn_projected and not projected_only:
        _warn_if_projected(attr_path, attr_data, ohe_data)

    bases = ohe_data.argmax(axis=1).astype(np.uint8, copy=False)
    out_packed = pack_bases_2bit(bases)
    if projected_only:
        n_rows, _, n_cols = attr_data.shape
        if n_rows == 0 or n_cols == 0:
            out_attr = np.zeros((n_rows, n_cols), dtype=out_dtype)
        else:
            row_idx = np.arange(n_rows, dtype=np.int64)[:, None]
            col_idx = np.arange(n_cols, dtype=np.int64)[None, :]
            out_attr = np.ascontiguousarray(attr_data[row_idx, bases, col_idx], dtype=out_dtype)
    else:
        out_attr = np.ascontiguousarray(attr_data, dtype=out_dtype)
    return AttributionBatch(
        attributions=out_attr,
        packed_bases=out_packed,
        sequence_ids=seq_ids,
    )


def load_attribution_maps(
    attr_path: str | Path,
    ohe_path: str | Path,
    indices: np.ndarray | None = None,
    *,
    max_examples: int | None = None,
    crop_width: int | None = None,
    warn_projected: bool = True,
) -> list[AttributionMap]:
    """Load AttributionMap objects from ``.npz`` files.

    Both files are expected to contain a single array under ``arr_0`` with
    shape ``(n_examples, 4, seq_len)``, matching standard genomics attribution
    pipelines (e.g. BPNet / ChromBPNet). Delegates to :func:`load_attribution_batch`
    so prefix streaming and centered cropping apply automatically.
    """
    batch = load_attribution_batch(
        attr_path,
        ohe_path,
        indices=indices,
        max_examples=max_examples,
        crop_width=crop_width,
        warn_projected=warn_projected,
        dtype=np.float64,
    )
    seq_len = batch.seq_len
    base_buf = np.empty(seq_len, dtype=np.uint8)
    maps: list[AttributionMap] = []
    for i in range(batch.n_sequences):
        unpack_bases_2bit_1d(batch.packed_bases[i], seq_len, base_buf)
        seq = _INDEX_TO_ASCII[base_buf].tobytes().decode("ascii")
        maps.append(AttributionMap(sequence=seq, attributions=batch.attributions[i].copy()))
    return maps
