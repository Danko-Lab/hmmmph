"""TF-MoDISco HDF5 motif, contribution score, and seqlet I/O."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np

from hmmmph.types import Motif, SeqletInterval


def _iter_h5_patterns(
    h5_path: str | Path,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
) -> Iterator[tuple[str, str, str, h5py.Group]]:
    """Yield ``(group_name, pattern_key, motif_name, pattern_group)`` from a TF-MoDISco H5."""
    with h5py.File(h5_path, "r") as f:
        for group_name in pattern_groups:
            if group_name not in f:
                continue
            prefix = "pos" if "pos" in group_name else "neg"
            grp = f[group_name]
            for pattern_key in sorted(grp.keys(), key=lambda k: int(k.split("_")[-1])):
                yield group_name, pattern_key, f"{prefix}_{pattern_key}", grp[pattern_key]


def _pattern_seqlet_count(pattern_group: h5py.Group) -> int | None:
    """Return the seqlet count stored under a TF-MoDISco pattern group, or ``None``."""
    seqlets_grp = pattern_group.get("seqlets")
    if seqlets_grp is None:
        return None
    if "example_idx" in seqlets_grp:
        return int(seqlets_grp["example_idx"].shape[0])
    if "hypothetical_contribs" in seqlets_grp:
        return int(seqlets_grp["hypothetical_contribs"].shape[0])
    return None


def load_motifs(
    h5_path: str | Path,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
) -> list[Motif]:
    """Load Motif objects from a TFModisco HDF5 output file.

    Each pattern in ``pos_patterns`` and ``neg_patterns`` becomes one
    :class:`~hmmmph.types.Motif`. Pattern arrays are stored as ``(L, 4)``
    in the file and are transposed to ``(4, L)`` to match the package
    convention.
    """
    motifs: list[Motif] = []
    for group_name, pattern_key, name, p in _iter_h5_patterns(h5_path, pattern_groups):
        for key in ("sequence", "hypothetical_contribs"):
            if key not in p:
                raise ValueError(
                    f"Pattern '{pattern_key}' in '{group_name}' is missing required dataset '{key}'"
                )
            arr = p[key]
            if arr.ndim != 2 or arr.shape[1] != 4:
                raise ValueError(
                    f"Pattern '{pattern_key}' dataset '{key}' must have shape "
                    f"(L, 4); got {arr.shape}"
                )
        pwm = np.array(p["sequence"], dtype=np.float64).T
        mhc = np.array(p["hypothetical_contribs"], dtype=np.float64).T
        contrib: np.ndarray | None = None
        if "contrib_scores" in p:
            c_arr = p["contrib_scores"]
            if c_arr.ndim == 2 and c_arr.shape == p["sequence"].shape:
                contrib = np.array(c_arr, dtype=np.float64).T
        motifs.append(
            Motif(
                name=name,
                pwm=pwm,
                mean_hyp_contrib=mhc,
                n_seqlets=_pattern_seqlet_count(p),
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

    for _, pattern_key, name, p in _iter_h5_patterns(h5_path, pattern_groups):
        if name not in motif_by_name or "contrib_scores" not in p:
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
    orientation-corrected. Each window is transposed to ``(4, L)`` float64.
    """
    motif_lookup = {m.name: m for m in motifs} if motifs is not None else None
    windows: list[tuple[Motif, np.ndarray]] = []

    for group_name, pattern_key, name, p in _iter_h5_patterns(h5_path, pattern_groups):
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
    """Load per-pattern actual contribution score arrays from a TFModisco H5 file."""
    scores: dict[str, np.ndarray] = {}
    for _, _, name, p in _iter_h5_patterns(h5_path, pattern_groups):
        if "contrib_scores" in p:
            scores[name] = np.array(p["contrib_scores"], dtype=np.float64).T
    return scores


def load_seqlet_counts(
    h5_path: str | Path,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
) -> dict[str, int]:
    """Return the number of TFModisco seqlets per motif."""
    counts: dict[str, int] = {}
    for _, _, name, p in _iter_h5_patterns(h5_path, pattern_groups):
        n = _pattern_seqlet_count(p)
        counts[name] = 0 if n is None else n
    return counts


def load_seqlet_intervals(
    h5_path: str | Path,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
    trim_spans: dict[str, tuple[int, int]] | None = None,
    allowed_seq_ids: set[str] | None = None,
    *,
    seqlet_offset: int = 0,
    max_len: int | None = None,
) -> list[SeqletInterval]:
    """Load TFModisco seqlet genomic/sequence intervals from an H5 file.

    When *trim_spans* is provided (mapping ``motif_name -> (trim_start, trim_end)``
    within the untrimmed pattern), each seqlet's coordinates are cropped to the
    exact trimmed core span, accounting for ``is_revcomp`` orientation.
    *seqlet_offset* shifts loaded coordinates into the decoded sequence window
    (e.g., ``+250`` for 500 bp ChromBPNet seqlets inside 1,000 bp peaks, or
    ``+300`` for 400 bp BPNet ChIP-seq seqlets), dropping any out-of-bounds
    intervals when *max_len* is specified.
    """
    intervals: list[SeqletInterval] = []
    for _, _, name, p in _iter_h5_patterns(h5_path, pattern_groups):
        seqlets = p.get("seqlets")
        if seqlets is None or not all(k in seqlets for k in ("example_idx", "start", "end")):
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
            if seqlet_offset != 0:
                core_s += seqlet_offset
                core_e += seqlet_offset
            if core_s < 0 or core_e <= core_s:
                continue
            if max_len is not None and core_e > max_len:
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
