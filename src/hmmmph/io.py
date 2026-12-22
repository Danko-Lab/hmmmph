"""
I/O helpers: load motifs from TFModisco HDF5, seqlet windows for sigma2 estimation,
attribution maps from npz files, and write annotations to TSV.
"""

from __future__ import annotations

import bisect
import csv
import gzip
import importlib
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import IO, Iterable, TextIO

import h5py
import numpy as np
from numpy.lib import format as np_format

from hmmmph.types import (
    _INDEX_TO_ASCII,
    Annotation,
    AttributionBatch,
    AttributionMap,
    Motif,
    SeqletInterval,
    pack_bases_2bit,
)

try:
    import numba as _numba

    _njit_io = _numba.njit(cache=True, nogil=True)
except ImportError:

    def _njit_io(fn):
        return fn


def _pack_ohe_chunk_2bit_scalar(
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
                    best_b = 3
                byte_val |= best_b << (r << 1)
            out_packed[dst_row, b_idx] = byte_val


_pack_ohe_chunk_2bit = _njit_io(_pack_ohe_chunk_2bit_scalar)


def _read_exact(fh, n_bytes: int) -> bytes:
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


def _select_npz_member(zf: zipfile.ZipFile, path: str | Path, label: str) -> str:
    """Select 'arr_0.npy' (or first .npy member with warning) from an open ZipFile."""
    npy_names = [n for n in zf.namelist() if n.endswith(".npy")]
    if not npy_names:
        raise ValueError(f"{label} file '{path}' contains no arrays")
    if "arr_0.npy" in npy_names:
        return "arr_0.npy"
    keys = [n[:-4] for n in npy_names]
    print(
        f"Warning: {label} file '{path}' has no 'arr_0' key; "
        f"using first key '{keys[0]}'. Keys present: {keys}",
        file=sys.stderr,
    )
    return npy_names[0]


def _open_text(path: str | Path) -> TextIO:
    """Open a plain or gzip-compressed text file for reading."""
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", newline="")
    return p.open(newline="")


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


def _load_npz_array(
    path: str | Path,
    label: str,
    *,
    max_rows: int | None = None,
) -> np.ndarray:
    """Load an array from an npz file, preferring 'arr_0' and falling back to the first key.

    When *max_rows* is provided and smaller than the leading dimension of a
    C-contiguous array, only the first *max_rows* rows are read from the zip
    stream to avoid decompressing multi-gigabyte archives into RAM.
    """
    p = Path(path)
    if max_rows is not None and max_rows >= 0 and zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as zf:
            npy_names = [n for n in zf.namelist() if n.endswith(".npy")]
            if not npy_names:
                raise ValueError(f"{label} file '{path}' contains no arrays")
            if "arr_0.npy" in npy_names:
                member = "arr_0.npy"
            else:
                member = npy_names[0]
                keys = [n[:-4] for n in npy_names]
                print(
                    f"Warning: {label} file '{path}' has no 'arr_0' key; "
                    f"using first key '{keys[0]}'. Keys present: {keys}",
                    file=sys.stderr,
                )
            with zf.open(member) as fh:
                shape, fortran, dtype = _read_npy_header(fh)
                if not fortran and len(shape) >= 1 and max_rows < shape[0]:
                    row_elems = int(np.prod(shape[1:], dtype=np.int64))
                    n_bytes = int(max_rows) * row_elems * dtype.itemsize
                    raw = fh.read(n_bytes)
                    return np.frombuffer(raw, dtype=dtype).reshape((max_rows, *shape[1:])).copy()

    with np.load(path) as data:
        keys = list(data.keys())
        if not keys:
            raise ValueError(f"{label} file '{path}' contains no arrays")
        if "arr_0" in data:
            return data["arr_0"]
        print(
            f"Warning: {label} file '{path}' has no 'arr_0' key; "
            f"using first key '{keys[0]}'. Keys present: {keys}",
            file=sys.stderr,
        )
        return data[keys[0]]


def _sorted_pattern_keys(group: h5py.Group) -> list[str]:
    """Return pattern keys sorted numerically (pattern_0, pattern_1, ..., pattern_10, ...)."""
    keys = list(group.keys())
    return sorted(keys, key=lambda k: int(k.split("_")[-1]))


def load_motifs(
    h5_path: str | Path,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
) -> list[Motif]:
    """Load Motif objects from a TFModisco HDF5 output file.

    Each pattern in ``pos_patterns`` and ``neg_patterns`` becomes one
    :class:`~hmmmph.types.Motif`. Pattern arrays are stored as ``(L, 4)``
    in the file and are transposed to ``(4, L)`` to match the package
    convention.

    Naming convention: ``"{prefix}_pattern_{n}"`` where prefix is ``"pos"``
    or ``"neg"`` depending on which group the pattern comes from.

    Parameters
    ----------
    h5_path : str or Path
        Path to the TFModisco ``.h5`` output file.
    pattern_groups : tuple[str, ...]
        HDF5 group names to load from. Default loads both pos and neg patterns.
        Pass ``("pos_patterns",)`` to load only positive patterns.

    Returns
    -------
    list[Motif]
        One Motif per pattern, in the order pos_patterns then neg_patterns,
        each group sorted numerically by pattern index.
    """
    motifs: list[Motif] = []
    with h5py.File(h5_path, "r") as f:
        for group_name in pattern_groups:
            if group_name not in f:
                continue
            prefix = "pos" if "pos" in group_name else "neg"
            for pattern_key in _sorted_pattern_keys(f[group_name]):
                p = f[group_name][pattern_key]
                for key in ("sequence", "hypothetical_contribs"):
                    if key not in p:
                        raise ValueError(
                            f"Pattern '{pattern_key}' in '{group_name}' is missing "
                            f"required dataset '{key}'"
                        )
                    arr = p[key]
                    if arr.ndim != 2 or arr.shape[1] != 4:
                        raise ValueError(
                            f"Pattern '{pattern_key}' dataset '{key}' must have shape "
                            f"(L, 4); got {arr.shape}"
                        )
                # Pattern arrays are (L, 4) — transpose to (4, L)
                pwm = np.array(p["sequence"], dtype=np.float64).T
                mhc = np.array(p["hypothetical_contribs"], dtype=np.float64).T
                contrib: np.ndarray | None = None
                if "contrib_scores" in p:
                    c_arr = p["contrib_scores"]
                    if c_arr.ndim == 2 and c_arr.shape == p["sequence"].shape:
                        contrib = np.array(c_arr, dtype=np.float64).T
                n_seqlets: int | None = None
                seqlets_grp = p.get("seqlets")
                if seqlets_grp is not None:
                    if "example_idx" in seqlets_grp:
                        n_seqlets = int(seqlets_grp["example_idx"].shape[0])
                    elif "hypothetical_contribs" in seqlets_grp:
                        n_seqlets = int(seqlets_grp["hypothetical_contribs"].shape[0])
                motifs.append(
                    Motif(
                        name=f"{prefix}_{pattern_key}",
                        pwm=pwm,
                        mean_hyp_contrib=mhc,
                        n_seqlets=n_seqlets,
                        contrib_scores=contrib,
                    )
                )
    return motifs


def contribution_support_span(track: np.ndarray, threshold: float = 0.3) -> tuple[int, int]:
    """Return CWM-supported span using sum(abs(track)) per motif column.

    This mirrors the common TF-MoDISco/Fi-NeMo display and hit-calling trim
    convention: keep columns whose summed absolute contribution is at least
    ``threshold * max_column_support``. ``threshold <= 0`` disables trimming.
    All-zero tracks fall back to the full span.
    """
    if track.ndim != 2 or track.shape[0] != 4:
        raise ValueError(f"track must have shape (4, L), got {track.shape}")

    length = track.shape[1]
    if threshold <= 0.0:
        return 0, length

    support = np.sum(np.abs(track), axis=0)
    max_support = float(support.max()) if support.size else 0.0
    if max_support <= 0.0:
        return 0, length

    idx = np.flatnonzero(support >= threshold * max_support)
    if idx.size == 0:
        return 0, length
    return int(idx[0]), int(idx[-1] + 1)


def trim_motifs_by_contrib_scores(
    h5_path: str | Path,
    motifs: list[Motif],
    threshold: float = 0.3,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
) -> tuple[list[Motif], dict[str, tuple[int, int]], dict[str, str]]:
    """Trim decoding motifs using ``contrib_scores`` support when available.

    The trim span is computed from per-pattern ``contrib_scores`` using
    :func:`contribution_support_span`. If ``contrib_scores`` is absent for a
    pattern, the motif's ``mean_hyp_contrib`` is used as a fallback support
    track. The returned motifs preserve names and ordering, and both PWM and
    hypothetical contribution templates are cropped to the same span.
    """
    motif_by_name = {m.name: m for m in motifs}
    trim_tracks: dict[str, np.ndarray] = {}
    trim_sources: dict[str, str] = {}

    with h5py.File(h5_path, "r") as f:
        for group_name in pattern_groups:
            if group_name not in f:
                continue
            prefix = "pos" if "pos" in group_name else "neg"
            for pattern_key in _sorted_pattern_keys(f[group_name]):
                name = f"{prefix}_{pattern_key}"
                if name not in motif_by_name:
                    continue
                p = f[group_name][pattern_key]
                if "contrib_scores" not in p:
                    continue
                arr = p["contrib_scores"]
                if arr.ndim != 2 or arr.shape[1] != 4:
                    raise ValueError(
                        f"Pattern '{pattern_key}' dataset 'contrib_scores' must have shape "
                        f"(L, 4); got {arr.shape}"
                    )
                trim_tracks[name] = np.array(arr, dtype=np.float64).T
                trim_sources[name] = "contrib_scores"

    trimmed: list[Motif] = []
    spans: dict[str, tuple[int, int]] = {}
    for motif in motifs:
        track = trim_tracks.get(motif.name)
        if track is None:
            track = motif.mean_hyp_contrib
            trim_sources[motif.name] = "hypothetical_contribs"
        if track.shape != motif.mean_hyp_contrib.shape:
            raise ValueError(
                f"Trim track for motif '{motif.name}' has shape {track.shape}; "
                f"expected {motif.mean_hyp_contrib.shape}"
            )

        start, end = contribution_support_span(track, threshold)
        spans[motif.name] = (start, end)
        cropped_contrib = (
            motif.contrib_scores[:, start:end].copy() if motif.contrib_scores is not None else None
        )
        trimmed.append(
            Motif(
                name=motif.name,
                pwm=motif.pwm[:, start:end].copy(),
                mean_hyp_contrib=motif.mean_hyp_contrib[:, start:end].copy(),
                strand=motif.strand,
                n_seqlets=motif.n_seqlets,
                contrib_scores=cropped_contrib,
            )
        )

    return trimmed, spans, trim_sources


def load_seqlet_windows(
    h5_path: str | Path,
    motifs: list[Motif] | None = None,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
) -> list[tuple[Motif, np.ndarray]]:
    """Extract per-seqlet attribution windows for sigma2 estimation.

    TFModisco stores per-seqlet ``hypothetical_contribs`` under each pattern's
    ``seqlets/`` sub-group as shape ``(n_seqlets, L, 4)``, already
    orientation-corrected (reverse-complemented where ``is_revcomp`` is True).
    This function reads those arrays directly — no re-extraction from the raw
    attribution maps is needed.

    Each window is transposed to ``(4, L)`` to match the package convention
    and can be passed directly to :func:`~hmmmph.params.fit_sigma2`.

    Parameters
    ----------
    h5_path : str or Path
        Path to the TFModisco ``.h5`` output file.
    motifs : list[Motif] or None
        If provided, only windows whose pattern name matches a motif in this
        list (by ``Motif.name``) are returned, and the matching Motif object
        is used in the output pairs. If ``None``, Motif objects are
        constructed on-the-fly from the pattern's own arrays.
    pattern_groups : tuple[str, ...]
        HDF5 groups to read from.

    Returns
    -------
    list[tuple[Motif, np.ndarray]]
        Each element is ``(motif, window)`` where ``window`` has shape
        ``(4, L)`` float64. Ready for use with
        :func:`~hmmmph.params.fit_sigma2`.
    """
    motif_lookup = {m.name: m for m in motifs} if motifs is not None else None

    windows: list[tuple[Motif, np.ndarray]] = []
    with h5py.File(h5_path, "r") as f:
        for group_name in pattern_groups:
            if group_name not in f:
                continue
            prefix = "pos" if "pos" in group_name else "neg"
            for pattern_key in _sorted_pattern_keys(f[group_name]):
                name = f"{prefix}_{pattern_key}"
                p = f[group_name][pattern_key]

                if motif_lookup is not None:
                    motif = motif_lookup.get(name)
                    if motif is None:
                        continue
                else:
                    pwm = np.array(p["sequence"], dtype=np.float64).T
                    mhc = np.array(p["hypothetical_contribs"], dtype=np.float64).T
                    motif = Motif(name=name, pwm=pwm, mean_hyp_contrib=mhc)

                if "seqlets" not in p or "hypothetical_contribs" not in p["seqlets"]:
                    raise ValueError(
                        f"Pattern '{pattern_key}' in '{group_name}' is missing "
                        f"'seqlets/hypothetical_contribs'"
                    )
                # seqlets/hypothetical_contribs: (n, L, 4) -> transpose each to (4, L)
                hyp = np.array(p["seqlets"]["hypothetical_contribs"], dtype=np.float64)
                if hyp.ndim != 3 or hyp.shape[2] != 4:
                    raise ValueError(
                        f"Pattern '{pattern_key}' seqlets/hypothetical_contribs must have "
                        f"shape (n, L, 4); got {hyp.shape}"
                    )
                if motif_lookup is None:
                    pattern_L = p["sequence"].shape[0]
                    if hyp.shape[1] != pattern_L:
                        raise ValueError(
                            f"Pattern '{pattern_key}' seqlet L={hyp.shape[1]} does not "
                            f"match pattern L={pattern_L}"
                        )
                for i in range(hyp.shape[0]):
                    windows.append((motif, hyp[i].T))

    return windows


def load_contrib_scores(
    h5_path: str | Path,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
) -> dict[str, np.ndarray]:
    """Load per-pattern actual contribution score arrays from a TFModisco H5 file.

    Parameters
    ----------
    h5_path : str or Path
        Path to the TFModisco ``.h5`` output file.
    pattern_groups : tuple[str, ...]
        HDF5 groups to read from.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from motif name to ``contrib_scores`` array of shape ``(4, L)``.
        Patterns missing the dataset are silently omitted.
    """
    scores: dict[str, np.ndarray] = {}
    with h5py.File(h5_path, "r") as f:
        for group_name in pattern_groups:
            if group_name not in f:
                continue
            prefix = "pos" if "pos" in group_name else "neg"
            for pattern_key in _sorted_pattern_keys(f[group_name]):
                name = f"{prefix}_{pattern_key}"
                p = f[group_name][pattern_key]
                if "contrib_scores" in p:
                    scores[name] = np.array(p["contrib_scores"], dtype=np.float64).T
    return scores


def load_seqlet_counts(
    h5_path: str | Path,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
) -> dict[str, int]:
    """Return the number of TFModisco seqlets per motif.

    Parameters
    ----------
    h5_path : str or Path
        Path to the TFModisco ``.h5`` output file.
    pattern_groups : tuple[str, ...]
        HDF5 groups to read from.

    Returns
    -------
    dict[str, int]
        Mapping from motif name (e.g. ``"pos_pattern_0"``) to seqlet count.
        Patterns with no seqlet data get count 0.
    """
    counts: dict[str, int] = {}
    with h5py.File(h5_path, "r") as f:
        for group_name in pattern_groups:
            if group_name not in f:
                continue
            prefix = "pos" if "pos" in group_name else "neg"
            for pattern_key in _sorted_pattern_keys(f[group_name]):
                name = f"{prefix}_{pattern_key}"
                p = f[group_name][pattern_key]
                seqlets_grp = p.get("seqlets")
                if seqlets_grp is None:
                    counts[name] = 0
                elif "example_idx" in seqlets_grp:
                    counts[name] = int(seqlets_grp["example_idx"].shape[0])
                elif "hypothetical_contribs" in seqlets_grp:
                    counts[name] = int(seqlets_grp["hypothetical_contribs"].shape[0])
                else:
                    counts[name] = 0
    return counts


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

    has_on_signal = bool(np.any(attr_sample[on_mask] != 0.0))
    if not has_on_signal:
        return False

    off_zero_frac = float(np.mean(attr_sample[off_mask] == 0.0))
    return off_zero_frac > 0.99


def load_attribution_maps(
    attr_path: str | Path,
    ohe_path: str | Path,
    indices: np.ndarray | None = None,
    *,
    max_examples: int | None = None,
    crop_width: int | None = None,
    warn_projected: bool = True,
) -> list[AttributionMap]:
    """Load AttributionMap objects from npz files.

    Both files are expected to contain a single array under the key ``arr_0``
    with shape ``(n_examples, 4, seq_len)``, matching the output format of
    standard genomics attribution pipelines (e.g. BPNet / ChromBPNet).

    Parameters
    ----------
    attr_path : str or Path
        Path to the ``.npz`` file containing attribution maps.
        Array shape: ``(n, 4, N)`` float.
    ohe_path : str or Path
        Path to the ``.npz`` file containing one-hot encoded sequences.
        Array shape: ``(n, 4, N)`` int or float. Base order: A=0, C=1, G=2, T=3.
    indices : np.ndarray or None
        Optional 1-D integer array selecting a subset of examples. If None,
        all examples (or up to *max_examples*) are loaded.
    max_examples : int or None
        Optional maximum number of leading examples to read from the archives
        when *indices* is None (or after selecting *indices*). Streams only the
        needed prefix from compressed ``.npz`` files to save RAM.
    crop_width : int or None
        Optional central crop width along the sequence axis (e.g. ``1000`` to
        extract the central 1000 bp matching TFModisco seqlet coordinates from
        a 2114 bp attribution array).
    warn_projected : bool
        If True (default), warn on stderr when *attr_path* appears to be
        OHE-masked projected contribution scores.

    Returns
    -------
    list[AttributionMap]
        One AttributionMap per example, in order.
    """
    max_rows: int | None = None
    if indices is None and max_examples is not None:
        max_rows = int(max_examples)
    elif indices is not None:
        idx_arr = np.asarray(indices, dtype=np.int64)
        if idx_arr.size > 0 and int(np.min(idx_arr)) >= 0:
            max_rows = int(np.max(idx_arr)) + 1

    attr_data = _load_npz_array(attr_path, "attr", max_rows=max_rows)  # (n, 4, N)
    ohe_data = _load_npz_array(ohe_path, "ohe", max_rows=max_rows)  # (n, 4, N)

    if attr_data.ndim != 3:
        raise ValueError(f"attr array must be 3-D (n, 4, N); got shape {attr_data.shape}")
    if ohe_data.ndim != 3:
        raise ValueError(f"ohe array must be 3-D (n, 4, N); got shape {ohe_data.shape}")
    if attr_data.shape[1] != 4:
        raise ValueError(f"attr array must have 4 channels (axis 1); got shape {attr_data.shape}")
    if ohe_data.shape[1] != 4:
        raise ValueError(f"ohe array must have 4 channels (axis 1); got shape {ohe_data.shape}")
    if attr_data.shape != ohe_data.shape:
        raise ValueError(
            f"attr and ohe arrays must have the same shape; "
            f"got {attr_data.shape} and {ohe_data.shape}"
        )

    if indices is not None:
        attr_data = attr_data[indices]
        ohe_data = ohe_data[indices]
    if max_examples is not None:
        attr_data = attr_data[:max_examples]
        ohe_data = ohe_data[:max_examples]

    if crop_width is not None:
        seq_len = attr_data.shape[2]
        if crop_width <= 0 or crop_width > seq_len:
            raise ValueError(f"crop_width must be in [1, {seq_len}]; got {crop_width}")
        offset = (seq_len - crop_width) // 2
        attr_data = attr_data[:, :, offset : offset + crop_width]
        ohe_data = ohe_data[:, :, offset : offset + crop_width]

    if warn_projected and is_projected_attribution_array(attr_data, ohe_data):
        print(
            f"Warning: attr file '{attr_path}' appears to contain OHE-masked "
            "projected contribution scores (unobserved channels are >99% zero). "
            "Use --attr-mode projected (or supply dense hypothetical attributions "
            "for hypothetical/hybrid modes).",
            file=sys.stderr,
        )

    maps: list[AttributionMap] = []
    for attr, ohe in zip(attr_data, ohe_data):
        base_idx = ohe.argmax(axis=0)  # (N,) int
        seq = _INDEX_TO_ASCII[base_idx].tobytes().decode("ascii")
        maps.append(AttributionMap(sequence=seq, attributions=attr.astype(np.float64)))

    return maps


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
) -> AttributionBatch:
    """Load attribution maps into a compact contiguous :class:`AttributionBatch`.

    Streams chunks directly from ``.npz`` zip archives when *indices* is ``None``,
    cropping on the fly into a single pre-allocated ``(n, 4, L)`` array (default
    ``float32``) and ``(n, L)`` ``uint8`` base-index array. This avoids
    materializing full uncropped arrays, ``float64`` copies, or per-sequence
    Python objects/strings.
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

                if len(shape_a) != 3:
                    raise ValueError(f"attr array must be 3-D (n, 4, N); got shape {shape_a}")
                if len(shape_o) != 3:
                    raise ValueError(f"ohe array must be 3-D (n, 4, N); got shape {shape_o}")
                if shape_a[1] != 4:
                    raise ValueError(
                        f"attr array must have 4 channels (axis 1); got shape {shape_a}"
                    )
                if shape_o[1] != 4:
                    raise ValueError(
                        f"ohe array must have 4 channels (axis 1); got shape {shape_o}"
                    )
                if shape_a != shape_o:
                    raise ValueError(
                        f"attr and ohe arrays must have the same shape; got {shape_a} and {shape_o}"
                    )

                if not fortran_a and not fortran_o:
                    n_total, _, seq_len = shape_a
                    n_out = (
                        n_total if max_examples is None else min(n_total, max(0, int(max_examples)))
                    )
                    if crop_width is not None:
                        if crop_width <= 0 or crop_width > seq_len:
                            raise ValueError(
                                f"crop_width must be in [1, {seq_len}]; got {crop_width}"
                            )
                        offset = (seq_len - crop_width) // 2
                        out_len = crop_width
                    else:
                        offset = 0
                        out_len = seq_len

                    out_attr = np.empty((n_out, 4, out_len), dtype=out_dtype)
                    out_packed = np.empty((n_out, (out_len + 3) >> 2), dtype=np.uint8)

                    row_elems = 4 * seq_len
                    a_row_bytes = row_elems * dtype_a.itemsize
                    o_row_bytes = row_elems * dtype_o.itemsize
                    step = max(1, int(chunk_rows))
                    first_attr_sample: list[np.ndarray] = []
                    first_ohe_sample: list[np.ndarray] = []

                    def _stream_attr() -> None:
                        pos_a = 0
                        while pos_a < n_out:
                            take = min(step, n_out - pos_a)
                            raw_a = _read_exact(fh_attr, take * a_row_bytes)
                            chunk_a = np.frombuffer(raw_a, dtype=dtype_a).reshape(
                                (take, 4, seq_len)
                            )
                            chunk_a_crop = (
                                chunk_a[:, :, offset : offset + out_len]
                                if (offset != 0 or out_len != seq_len)
                                else chunk_a
                            )
                            if warn_projected and pos_a == 0:
                                first_attr_sample.append(chunk_a_crop[:64].copy())
                            out_attr[pos_a : pos_a + take] = chunk_a_crop
                            pos_a += take

                    def _stream_ohe() -> None:
                        pos_o = 0
                        while pos_o < n_out:
                            take = min(step, n_out - pos_o)
                            raw_o = _read_exact(fh_ohe, take * o_row_bytes)
                            chunk_o = np.frombuffer(raw_o, dtype=dtype_o).reshape(
                                (take, 4, seq_len)
                            )
                            if warn_projected and pos_o == 0:
                                chunk_o_crop = (
                                    chunk_o[:, :, offset : offset + out_len]
                                    if (offset != 0 or out_len != seq_len)
                                    else chunk_o
                                )
                                first_ohe_sample.append(chunk_o_crop[:64].copy())
                            _pack_ohe_chunk_2bit(chunk_o, offset, out_len, out_packed, pos_o)
                            pos_o += take

                    # Warm up Numba packer before concurrent streaming
                    if n_out > 0:
                        _pack_ohe_chunk_2bit(
                            np.zeros((1, 4, seq_len), dtype=dtype_o),
                            offset,
                            out_len,
                            out_packed[:1],
                            0,
                        )
                    with ThreadPoolExecutor(max_workers=2) as io_pool:
                        f_a = io_pool.submit(_stream_attr)
                        f_o = io_pool.submit(_stream_ohe)
                        f_a.result()
                        f_o.result()

                    if (
                        warn_projected
                        and first_attr_sample
                        and first_ohe_sample
                        and is_projected_attribution_array(
                            first_attr_sample[0], first_ohe_sample[0]
                        )
                    ):
                        print(
                            f"Warning: attr file '{attr_path}' appears to contain "
                            "OHE-masked projected contribution scores (unobserved "
                            "channels are >99% zero). Use --attr-mode projected "
                            "(or supply dense hypothetical attributions for "
                            "hypothetical/hybrid modes).",
                            file=sys.stderr,
                        )

                    seq_ids = [str(i) for i in range(n_out)]
                    return AttributionBatch(
                        attributions=out_attr,
                        packed_bases=out_packed,
                        sequence_ids=seq_ids,
                    )

    # General path (explicit indices or Fortran-ordered / non-zip inputs)
    max_rows: int | None = None
    if indices is None and max_examples is not None:
        max_rows = int(max_examples)
    elif indices is not None:
        idx_arr = np.asarray(indices, dtype=np.int64)
        if idx_arr.size > 0 and int(np.min(idx_arr)) >= 0:
            max_rows = int(np.max(idx_arr)) + 1

    attr_data = _load_npz_array(attr_path, "attr", max_rows=max_rows)
    ohe_data = _load_npz_array(ohe_path, "ohe", max_rows=max_rows)

    if attr_data.ndim != 3:
        raise ValueError(f"attr array must be 3-D (n, 4, N); got shape {attr_data.shape}")
    if ohe_data.ndim != 3:
        raise ValueError(f"ohe array must be 3-D (n, 4, N); got shape {ohe_data.shape}")
    if attr_data.shape[1] != 4:
        raise ValueError(f"attr array must have 4 channels (axis 1); got shape {attr_data.shape}")
    if ohe_data.shape[1] != 4:
        raise ValueError(f"ohe array must have 4 channels (axis 1); got shape {ohe_data.shape}")
    if attr_data.shape != ohe_data.shape:
        raise ValueError(
            f"attr and ohe arrays must have the same shape; "
            f"got {attr_data.shape} and {ohe_data.shape}"
        )

    if indices is not None:
        idx_list = np.asarray(indices, dtype=np.int64)
        attr_data = attr_data[idx_list]
        ohe_data = ohe_data[idx_list]
        seq_ids = [str(int(i)) for i in idx_list]
    else:
        seq_ids = [str(i) for i in range(attr_data.shape[0])]

    if max_examples is not None:
        attr_data = attr_data[:max_examples]
        ohe_data = ohe_data[:max_examples]
        seq_ids = seq_ids[:max_examples]

    if crop_width is not None:
        seq_len = attr_data.shape[2]
        if crop_width <= 0 or crop_width > seq_len:
            raise ValueError(f"crop_width must be in [1, {seq_len}]; got {crop_width}")
        offset = (seq_len - crop_width) // 2
        attr_data = attr_data[:, :, offset : offset + crop_width]
        ohe_data = ohe_data[:, :, offset : offset + crop_width]

    if warn_projected and is_projected_attribution_array(attr_data, ohe_data):
        print(
            f"Warning: attr file '{attr_path}' appears to contain OHE-masked "
            "projected contribution scores (unobserved channels are >99% zero). "
            "Use --attr-mode projected (or supply dense hypothetical attributions "
            "for hypothetical/hybrid modes).",
            file=sys.stderr,
        )

    out_attr = np.ascontiguousarray(attr_data, dtype=out_dtype)
    out_packed = pack_bases_2bit(ohe_data.argmax(axis=1).astype(np.uint8, copy=False))
    return AttributionBatch(
        attributions=out_attr,
        packed_bases=out_packed,
        sequence_ids=seq_ids,
    )


def write_annotations(
    path: str | Path,
    results: Iterable[tuple[str, list[Annotation]]],
) -> None:
    """Write annotations to a tab-separated file.

    Sequences with no annotations are silently omitted.

    Parameters
    ----------
    path : str or Path
        Output file path. Created or overwritten.
    results : Iterable[tuple[str, list[Annotation]]]
        Each element is ``(sequence_id, annotations)`` where ``sequence_id``
        is a string identifier for the sequence and ``annotations`` is the
        list returned by :func:`~hmmmph.viterbi.viterbi` or
        :func:`~hmmmph.viterbi.annotate`.

    Output columns
    --------------
    sequence_id, motif_name, strand, start, end, alpha, log_score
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
    """Load per-region genomic start coordinates from a Fi-NeMo ``regions.npz`` archive.

    Returns a mapping from ``str(peak_id)`` (or stringified 0-based index when
    ``peak_id`` is absent) to integer genomic window start.
    """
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
    """Load per-region ``(chrom, start)`` genomic anchors from a Fi-NeMo ``regions.npz``.

    Useful when mapping genomic hits from ``hits_unique.tsv.gz`` (which
    deduplicates hits across overlapping peaks) back onto every evaluated peak
    window that contains the genomic hit.
    """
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


def peek_npz_seq_len(path: str | Path) -> int:
    """Return the sequence length (last axis) of the leading array in an npz without reading it."""
    p = Path(path)
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as zf:
            npy_names = [n for n in zf.namelist() if n.endswith(".npy")]
            if not npy_names:
                raise ValueError(f"NPZ file '{path}' contains no arrays")
            member = "arr_0.npy" if "arr_0.npy" in npy_names else npy_names[0]
            with zf.open(member) as fh:
                shape, _, _ = _read_npy_header(fh)
                return int(shape[-1])
    with np.load(path) as data:
        key = "arr_0" if "arr_0" in data else list(data.keys())[0]
        return int(data[key].shape[-1])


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

    Supports standard Fi-NeMo column conventions:
    - sequence ID: ``peak_id``, ``example_idx``, ``seq_idx``, or ``sequence_id``
      (or explicit *seq_id_col*)
    - coordinates: ``start``/``end`` (fallback ``start_untrimmed``/``end_untrimmed``)
    - motif name: ``motif_name`` (normalized via :func:`normalize_finemo_motif_name`)
    - strand: ``strand`` (defaults to ``"+"``)
    - amplitude/score: ``hit_coefficient`` (fallback ``hit_importance`` / ``alpha``)

    When Fi-NeMo hits use genomic coordinates:
    - Supply *region_intervals* (from :func:`load_region_intervals`) together
      with *window_width* (and optional *crop_offset*) to project every genomic
      hit onto **all** target regions whose cropped window contains it. This is
      essential for ``hits_unique.tsv.gz`` where Fi-NeMo deduplicates hits
      across overlapping peaks!
    - Alternatively, supply *region_starts* (from :func:`load_region_starts`)
      to convert each row using only its own ``peak_id``.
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
                alpha = float(row[alpha_col]) if alpha_col is not None and row[alpha_col] else 1.0
                score = float(row[score_col]) if score_col is not None and row[score_col] else 0.0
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
            motif_name = normalize_finemo_motif_name(row["motif_name"])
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
            alpha = float(row[alpha_col]) if alpha_col is not None and row[alpha_col] else 1.0
            score = float(row[score_col]) if score_col is not None and row[score_col] else 0.0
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


def load_seqlet_intervals(
    h5_path: str | Path,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
    trim_spans: dict[str, tuple[int, int]] | None = None,
    allowed_seq_ids: set[str] | None = None,
) -> list[SeqletInterval]:
    """Load TFModisco seqlet genomic/sequence intervals from an H5 file.

    When *trim_spans* is provided (mapping ``motif_name -> (trim_start, trim_end)``
    within the untrimmed pattern), each seqlet's coordinates are cropped to the
    exact trimmed core span, accounting for ``is_revcomp`` orientation.
    """
    intervals: list[SeqletInterval] = []
    with h5py.File(h5_path, "r") as f:
        for group_name in pattern_groups:
            if group_name not in f:
                continue
            prefix = "pos" if "pos" in group_name else "neg"
            for pattern_key in _sorted_pattern_keys(f[group_name]):
                name = f"{prefix}_{pattern_key}"
                p = f[group_name][pattern_key]
                seqlets = p.get("seqlets")
                if seqlets is None:
                    continue
                if not all(k in seqlets for k in ("example_idx", "start", "end")):
                    continue

                ex_ids = np.asarray(seqlets["example_idx"])
                starts = np.asarray(seqlets["start"], dtype=np.int64)
                ends = np.asarray(seqlets["end"], dtype=np.int64)
                if "is_revcomp" in seqlets:
                    revcomps = np.asarray(seqlets["is_revcomp"], dtype=bool)
                else:
                    revcomps = np.zeros(ex_ids.shape[0], dtype=bool)

                span = trim_spans.get(name) if trim_spans is not None else None
                for ex, s, e, rc in zip(ex_ids, starts, ends, revcomps):
                    seq_id = str(int(ex))
                    if allowed_seq_ids is not None and seq_id not in allowed_seq_ids:
                        continue
                    s_i = int(s)
                    e_i = int(e)
                    if span is not None:
                        ts, te = span
                        if bool(rc):
                            core_s = e_i - te
                            core_e = e_i - ts
                        else:
                            core_s = s_i + ts
                            core_e = s_i + te
                    else:
                        core_s, core_e = s_i, e_i
                    if core_e <= core_s:
                        continue
                    intervals.append(
                        SeqletInterval(
                            sequence_id=seq_id,
                            motif_name=name,
                            start=core_s,
                            end=core_e,
                            strand="-" if bool(rc) else "+",
                        )
                    )
    return intervals
