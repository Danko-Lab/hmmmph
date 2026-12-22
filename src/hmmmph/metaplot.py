"""Hit-centered signal metaplot computation for stranded and unstranded assays."""

from __future__ import annotations

import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.lib import format as np_format

from hmmmph.types import Annotation


@dataclass(frozen=True)
class MotifMetaplot:
    """Aggregated hit-centered signal profile around instances of a single motif.

    All hits are oriented 5' -> 3' in the motif's canonical direction:
    - For **unstranded** assays (e.g. ATAC-seq, DNase-seq, ChIP-seq), minus-strand
      hits are reversed left-to-right; ``sense`` holds the mean profile and
      ``antisense`` is ``None``.
    - For **stranded** assays (e.g. PRO-cap, PRO-seq, GRO-cap), minus-strand hits
      are reversed left-to-right *and* have their plus/minus channels swapped so
      ``sense`` is always the same-strand signal (non-negative magnitude) and
      ``antisense`` is always the opposite-strand signal (non-negative magnitude,
      plotted downward as ``-antisense``).
    """

    motif_name: str
    flank: int
    motif_length: int
    stranded: bool
    n_hits_used: int
    sense: np.ndarray
    sense_sem: np.ndarray
    antisense: np.ndarray | None = None
    antisense_sem: np.ndarray | None = None

    @property
    def positions(self) -> np.ndarray:
        """Relative base-pair coordinates ``[-flank, ..., flank - 1]``."""
        return np.arange(-self.flank, self.flank, dtype=np.float64)


def _hit_window_bounds(start: int, end: int, strand: str, flank: int) -> tuple[int, int]:
    """Return ``(lo, hi)`` of width ``2 * flank`` centered on ``[start, end)``.

    Uses exact parity so reversing ``[lo, hi)`` for ``strand == "-"`` aligns
    both even- and odd-length motifs to the exact same relative column range
    ``[flank - L // 2, flank - L // 2 + L)``.
    """
    center = (start + end + 1) // 2 if strand == "-" else (start + end) // 2
    return center - flank, center + flank


def load_signal_npz(
    path: str | Path,
    *,
    key: str | None = None,
    indices: np.ndarray | None = None,
    max_examples: int | None = None,
    crop_width: int | None = None,
) -> tuple[np.ndarray, bool]:
    """Load a per-sequence assay signal array from an ``.npz`` archive.

    Accepted shapes:
    - ``(n, N)`` or ``(n, 1, N)``: unstranded signal -> returns ``((n, N), False)``
    - ``(n, 2, N)``: stranded signal (ch 0 = ``+``, ch 1 = ``-``) -> returns ``((n, 2, N), True)``
    """
    p = Path(path)
    max_rows: int | None = None
    if indices is None and max_examples is not None:
        max_rows = int(max_examples)
    elif indices is not None:
        idx_arr = np.asarray(indices, dtype=np.int64)
        if idx_arr.size > 0 and int(idx_arr.min()) >= 0:
            max_rows = int(idx_arr.max()) + 1

    arr: np.ndarray | None = None
    if max_rows is not None and max_rows >= 0 and zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as zf:
            npy_names = [n for n in zf.namelist() if n.endswith(".npy")]
            if not npy_names:
                raise ValueError(f"Signal file '{path}' contains no arrays")
            if key is not None:
                target = f"{key}.npy"
                if target not in npy_names:
                    raise ValueError(
                        f"Key '{key}' not found in '{path}'; "
                        f"available: {[n[:-4] for n in npy_names]}"
                    )
                member = target
            else:
                member = "arr_0.npy" if "arr_0.npy" in npy_names else npy_names[0]
            with zf.open(member) as fh:
                version = np_format.read_magic(fh)
                shape, fortran, dtype = np_format._read_array_header(fh, version)
                if not fortran and len(shape) >= 2 and max_rows < shape[0]:
                    row_elems = int(np.prod(shape[1:], dtype=np.int64))
                    raw = fh.read(int(max_rows) * row_elems * dtype.itemsize)
                    arr = np.frombuffer(raw, dtype=dtype).reshape((max_rows, *shape[1:])).copy()

    if arr is None:
        with np.load(p) as data:
            keys = list(data.keys())
            if not keys:
                raise ValueError(f"Signal file '{path}' contains no arrays")
            if key is not None:
                if key not in data:
                    raise ValueError(
                        f"Key '{key}' not found in '{path}'; available: {keys}"
                    )
                arr = np.asarray(data[key])
            elif "arr_0" in data:
                arr = np.asarray(data["arr_0"])
            else:
                arr = np.asarray(data[keys[0]])

    if indices is not None:
        arr = arr[indices]
    if max_examples is not None:
        arr = arr[:max_examples]

    if arr.ndim == 2:
        stranded = False
    elif arr.ndim == 3 and arr.shape[1] == 1:
        arr = arr[:, 0, :]
        stranded = False
    elif arr.ndim == 3 and arr.shape[1] == 2:
        stranded = True
    else:
        raise ValueError(
            f"Signal array must have shape (n, N), (n, 1, N), or (n, 2, N); got {arr.shape}"
        )

    if crop_width is not None:
        seq_len = arr.shape[-1]
        if crop_width <= 0 or crop_width > seq_len:
            raise ValueError(f"crop_width must be in [1, {seq_len}]; got {crop_width}")
        offset = (seq_len - crop_width) // 2
        arr = arr[..., offset : offset + crop_width]

    return arr, stranded


def _finalize_metaplot(
    motif_name: str,
    flank: int,
    motif_length: int,
    stranded: bool,
    n_used: int,
    sense_sum: np.ndarray,
    sense_sq: np.ndarray,
    anti_sum: np.ndarray | None,
    anti_sq: np.ndarray | None,
) -> MotifMetaplot:
    width = 2 * flank
    if n_used == 0:
        zeros = np.zeros(width, dtype=np.float64)
        return MotifMetaplot(
            motif_name=motif_name,
            flank=flank,
            motif_length=motif_length,
            stranded=stranded,
            n_hits_used=0,
            sense=zeros,
            sense_sem=zeros.copy(),
            antisense=zeros.copy() if stranded else None,
            antisense_sem=zeros.copy() if stranded else None,
        )

    s_mean = sense_sum / n_used
    s_var = np.maximum(sense_sq / n_used - s_mean * s_mean, 0.0)
    s_sem = np.sqrt(s_var / n_used)

    a_mean = None
    a_sem = None
    if stranded and anti_sum is not None and anti_sq is not None:
        a_mean = anti_sum / n_used
        a_var = np.maximum(anti_sq / n_used - a_mean * a_mean, 0.0)
        a_sem = np.sqrt(a_var / n_used)

    return MotifMetaplot(
        motif_name=motif_name,
        flank=flank,
        motif_length=motif_length,
        stranded=stranded,
        n_hits_used=n_used,
        sense=s_mean,
        sense_sem=s_sem,
        antisense=a_mean,
        antisense_sem=a_sem,
    )


def compute_metaplots_from_array(
    hits_by_seq: dict[str, list[Annotation]],
    signal: np.ndarray,
    *,
    stranded: bool | None = None,
    sequence_ids: list[str] | None = None,
    flank: int = 100,
    max_hits_per_motif: int = 5000,
    seed: int = 0,
) -> dict[str, MotifMetaplot]:
    """Compute hit-centered metaplots from an in-memory signal array.

    Parameters
    ----------
    hits_by_seq:
        Mapping ``sequence_id -> list[Annotation]``.
    signal:
        Signal array of shape ``(n_seqs, N)`` / ``(n_seqs, 1, N)`` (unstranded)
        or ``(n_seqs, 2, N)`` (stranded: channel 0 = ``+``, channel 1 = ``-``).
    stranded:
        Optional explicit override. Inferred from *signal* shape when None.
    sequence_ids:
        Sequence IDs aligned with axis 0 of *signal*. Defaults to ``"0"``, ``"1"``, ...
    flank:
        Half-window around each hit center in base pairs (output width ``2 * flank``).
    max_hits_per_motif:
        Maximum hits sampled per motif for aggregation (0 or None disables subsampling).
    seed:
        Random seed used when subsampling hits.
    """
    if flank <= 0:
        raise ValueError(f"flank must be positive; got {flank}")

    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 2:
        is_stranded = False if stranded is None else stranded
        if is_stranded:
            raise ValueError("stranded=True requires a 3-D array of shape (n, 2, N)")
    elif arr.ndim == 3 and arr.shape[1] == 1:
        arr = arr[:, 0, :]
        is_stranded = False if stranded is None else stranded
        if is_stranded:
            raise ValueError("stranded=True requires 2 channels (shape (n, 2, N))")
    elif arr.ndim == 3 and arr.shape[1] == 2:
        is_stranded = True if stranded is None else stranded
    else:
        raise ValueError(
            f"signal must have shape (n, N), (n, 1, N), or (n, 2, N); got {arr.shape}"
        )

    n_seqs = arr.shape[0]
    seq_len = arr.shape[-1]
    if sequence_ids is None:
        id_to_idx = {str(i): i for i in range(n_seqs)}
    else:
        if len(sequence_ids) != n_seqs:
            raise ValueError(
                f"len(sequence_ids)={len(sequence_ids)} does not match signal axis 0 ({n_seqs})"
            )
        id_to_idx = {sid: i for i, sid in enumerate(sequence_ids)}

    by_motif: dict[str, list[tuple[int, Annotation]]] = defaultdict(list)
    for sid, anns in hits_by_seq.items():
        seq_idx = id_to_idx.get(sid)
        if seq_idx is None:
            continue
        for ann in anns:
            by_motif[ann.motif_name].append((seq_idx, ann))

    rng = np.random.default_rng(seed)
    width = 2 * flank
    out: dict[str, MotifMetaplot] = {}

    for motif_name, items in by_motif.items():
        if max_hits_per_motif and len(items) > max_hits_per_motif:
            chosen_idx = rng.choice(len(items), size=max_hits_per_motif, replace=False)
            items = [items[int(i)] for i in chosen_idx]

        motif_len = int(np.median([a.end - a.start for _, a in items])) if items else 0
        s_sum = np.zeros(width, dtype=np.float64)
        s_sq = np.zeros(width, dtype=np.float64)
        a_sum = np.zeros(width, dtype=np.float64) if is_stranded else None
        a_sq = np.zeros(width, dtype=np.float64) if is_stranded else None
        n_used = 0

        for seq_idx, ann in items:
            lo, hi = _hit_window_bounds(ann.start, ann.end, ann.strand, flank)
            if lo < 0 or hi > seq_len:
                continue
            if is_stranded:
                pl = np.nan_to_num(arr[seq_idx, 0, lo:hi], nan=0.0)
                mn = np.nan_to_num(arr[seq_idx, 1, lo:hi], nan=0.0)
                if ann.strand == "-":
                    sense = np.abs(mn)[::-1]
                    anti = np.abs(pl)[::-1]
                else:
                    sense = np.abs(pl)
                    anti = np.abs(mn)
                s_sum += sense
                s_sq += sense * sense
                assert a_sum is not None and a_sq is not None
                a_sum += anti
                a_sq += anti * anti
            else:
                track = (
                    np.nan_to_num(arr[seq_idx, 0, lo:hi] + arr[seq_idx, 1, lo:hi], nan=0.0)
                    if arr.ndim == 3
                    else np.nan_to_num(arr[seq_idx, lo:hi], nan=0.0)
                )
                sense = track[::-1] if ann.strand == "-" else track
                s_sum += sense
                s_sq += sense * sense
            n_used += 1

        out[motif_name] = _finalize_metaplot(
            motif_name, flank, motif_len, is_stranded, n_used, s_sum, s_sq, a_sum, a_sq
        )

    return out


def compute_metaplots_from_bigwigs(
    hits_by_seq: dict[str, list[Annotation]],
    region_intervals: dict[str, tuple[str, int]],
    *,
    signal_bw: str | Path | None = None,
    signal_plus_bw: str | Path | None = None,
    signal_minus_bw: str | Path | None = None,
    crop_offset: int = 0,
    flank: int = 100,
    max_hits_per_motif: int = 5000,
    n_jobs: int = 4,
    seed: int = 0,
) -> dict[str, MotifMetaplot]:
    """Compute hit-centered metaplots directly from BigWig files using ``figwig``.

    Provide either *signal_bw* (unstranded assay, e.g. ATAC-seq / ChIP-seq)
    or both *signal_plus_bw* and *signal_minus_bw* (stranded assay, e.g. PRO-cap).
    All sampled hit windows across all motifs are read in a single multi-threaded
    ``figwig.read_bigwig`` batch call.
    """
    if flank <= 0:
        raise ValueError(f"flank must be positive; got {flank}")

    has_unstranded = signal_bw is not None
    has_stranded = signal_plus_bw is not None or signal_minus_bw is not None
    if has_unstranded and has_stranded:
        raise ValueError(
            "Specify either signal_bw (unstranded) or signal_plus_bw/minus_bw, not both"
        )
    if not has_unstranded and not has_stranded:
        raise ValueError("Must specify signal_bw or both signal_plus_bw and signal_minus_bw")
    if has_stranded and (signal_plus_bw is None or signal_minus_bw is None):
        raise ValueError(
            "Stranded bigWig metaplots require both signal_plus_bw and signal_minus_bw"
        )

    from figwig import BigWigReader, read_bigwig

    is_stranded = has_stranded
    if is_stranded:
        assert signal_plus_bw is not None and signal_minus_bw is not None
        bw_pl = BigWigReader(signal_plus_bw)
        bw_mn = BigWigReader(signal_minus_bw)
        common_chroms = {
            c: min(bw_pl.chrom_sizes[c], bw_mn.chrom_sizes[c])
            for c in bw_pl.chrom_sizes
            if c in bw_mn.chrom_sizes
        }
        readers: BigWigReader | list[BigWigReader] = [bw_pl, bw_mn]
    else:
        assert signal_bw is not None
        bw = BigWigReader(signal_bw)
        common_chroms = dict(bw.chrom_sizes)
        readers = bw

    by_motif: dict[str, list[tuple[str, int, Annotation]]] = defaultdict(list)
    for sid, anns in hits_by_seq.items():
        anchor = region_intervals.get(sid)
        if anchor is None:
            continue
        chrom, reg_start = anchor
        for ann in anns:
            by_motif[ann.motif_name].append((chrom, reg_start, ann))

    rng = np.random.default_rng(seed)
    width = 2 * flank

    # Collect all in-bounds sampled windows across all motifs for one batched figwig read
    all_chroms: list[str] = []
    all_starts: list[int] = []
    all_is_minus: list[bool] = []
    motif_spans: list[tuple[str, int, int, int]] = []  # (name, motif_len, row_lo, row_hi)

    for motif_name, items in by_motif.items():
        if max_hits_per_motif and len(items) > max_hits_per_motif:
            chosen_idx = rng.choice(len(items), size=max_hits_per_motif, replace=False)
            items = [items[int(i)] for i in chosen_idx]

        motif_len = int(np.median([a.end - a.start for _, _, a in items])) if items else 0
        row_lo = len(all_starts)
        for chrom, reg_start, ann in items:
            c_len = common_chroms.get(chrom)
            if c_len is None:
                continue
            g_start = reg_start + crop_offset + ann.start
            g_end = reg_start + crop_offset + ann.end
            lo, hi = _hit_window_bounds(g_start, g_end, ann.strand, flank)
            if lo < 0 or hi > c_len:
                continue
            all_chroms.append(chrom)
            all_starts.append(lo)
            all_is_minus.append(ann.strand == "-")
        motif_spans.append((motif_name, motif_len, row_lo, len(all_starts)))

    out: dict[str, MotifMetaplot] = {}
    if not all_starts:
        for motif_name, motif_len, _, _ in motif_spans:
            zeros = np.zeros(width, dtype=np.float64)
            out[motif_name] = _finalize_metaplot(
                motif_name,
                flank,
                motif_len,
                is_stranded,
                0,
                zeros,
                zeros,
                zeros if is_stranded else None,
                zeros if is_stranded else None,
            )
        return out

    raw = read_bigwig(
        readers,
        all_chroms,
        np.asarray(all_starts, dtype=np.int64),
        width=width,
        n_jobs=max(1, int(n_jobs)),
        missing=0.0,
    )
    is_minus = np.asarray(all_is_minus, dtype=bool)

    for motif_name, motif_len, row_lo, row_hi in motif_spans:
        n_used = row_hi - row_lo
        if n_used == 0:
            zeros = np.zeros(width, dtype=np.float64)
            out[motif_name] = _finalize_metaplot(
                motif_name,
                flank,
                motif_len,
                is_stranded,
                0,
                zeros,
                zeros,
                zeros if is_stranded else None,
                zeros if is_stranded else None,
            )
            continue

        m_minus = is_minus[row_lo:row_hi]
        if is_stranded:
            pl = np.nan_to_num(np.abs(raw[row_lo:row_hi, 0, :].astype(np.float64)), nan=0.0)
            mn = np.nan_to_num(np.abs(raw[row_lo:row_hi, 1, :].astype(np.float64)), nan=0.0)
            sense = np.where(m_minus[:, None], mn[:, ::-1], pl)
            anti = np.where(m_minus[:, None], pl[:, ::-1], mn)
            out[motif_name] = _finalize_metaplot(
                motif_name,
                flank,
                motif_len,
                True,
                n_used,
                sense.sum(axis=0),
                (sense * sense).sum(axis=0),
                anti.sum(axis=0),
                (anti * anti).sum(axis=0),
            )
        else:
            vals = np.nan_to_num(raw[row_lo:row_hi, :].astype(np.float64), nan=0.0)
            sense = np.where(m_minus[:, None], vals[:, ::-1], vals)
            out[motif_name] = _finalize_metaplot(
                motif_name,
                flank,
                motif_len,
                False,
                n_used,
                sense.sum(axis=0),
                (sense * sense).sum(axis=0),
                None,
                None,
            )

    return out
