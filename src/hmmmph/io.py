"""
I/O helpers: load motifs from TFModisco HDF5, seqlet windows for sigma2 estimation,
attribution maps from npz files, and write annotations to TSV.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np

from hmmmph.types import INDEX_BASE, Annotation, AttributionMap, Motif


def _load_npz_array(path: str | Path, label: str) -> np.ndarray:
    """Load an array from an npz file, preferring 'arr_0' and falling back to the first key."""
    data = np.load(path)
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
                motifs.append(
                    Motif(
                        name=f"{prefix}_{pattern_key}",
                        pwm=pwm,
                        mean_hyp_contrib=mhc,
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
        trimmed.append(
            Motif(
                name=motif.name,
                pwm=motif.pwm[:, start:end].copy(),
                mean_hyp_contrib=motif.mean_hyp_contrib[:, start:end].copy(),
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


def load_attribution_maps(
    attr_path: str | Path,
    ohe_path: str | Path,
    indices: np.ndarray | None = None,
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
        all examples are loaded.

    Returns
    -------
    list[AttributionMap]
        One AttributionMap per example, in order.
    """
    attr_data = _load_npz_array(attr_path, "attr")  # (n, 4, N)
    ohe_data = _load_npz_array(ohe_path, "ohe")  # (n, 4, N)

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

    maps: list[AttributionMap] = []
    for attr, ohe in zip(attr_data, ohe_data):
        base_idx = ohe.argmax(axis=0)  # (N,) int
        seq = "".join(INDEX_BASE[int(i)] for i in base_idx)
        maps.append(AttributionMap(sequence=seq, attributions=attr.astype(np.float64)))

    return maps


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
    sequence_id, motif_name, start, end, alpha, log_score
    """
    path = Path(path)
    with path.open("w") as fh:
        fh.write("sequence_id\tmotif_name\tstart\tend\talpha\tlog_score\n")
        for seq_id, annotations in results:
            for ann in annotations:
                fh.write(
                    f"{seq_id}\t{ann.motif_name}\t{ann.start}\t{ann.end}"
                    f"\t{ann.alpha:.6g}\t{ann.log_score:.6g}\n"
                )


def write_hits(
    path: str | Path,
    results: Iterable[tuple[str, list[Annotation]]],
    motif_lengths: dict[str, int],
) -> None:
    """Write a sequence-local rich hit table.

    The schema is intentionally HMMMPH-native and does not invent genomic
    coordinates. ``rank_in_sequence`` is 1-based within each sequence after
    sorting hits by start, end, and motif name.
    """
    path = Path(path)
    with path.open("w") as fh:
        fh.write(
            "sequence_id\tstart\tend\tmotif_name\talpha\tlog_score"
            "\tmotif_length\trank_in_sequence\n"
        )
        for seq_id, annotations in results:
            anns = sorted(annotations, key=lambda a: (a.start, a.end, a.motif_name))
            for rank, ann in enumerate(anns, start=1):
                fh.write(
                    f"{seq_id}\t{ann.start}\t{ann.end}\t{ann.motif_name}"
                    f"\t{ann.alpha:.6g}\t{ann.log_score:.6g}"
                    f"\t{motif_lengths.get(ann.motif_name, ann.end - ann.start)}\t{rank}\n"
                )


def write_motif_data(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write per-motif decoding metadata to TSV."""
    path = Path(path)
    columns = [
        "motif_name",
        "length",
        "snr",
        "mean_ic",
        "informative_cols",
        "decode_trim_start",
        "decode_trim_end",
        "decode_trim_source",
    ]
    with path.open("w") as fh:
        fh.write("\t".join(columns) + "\n")
        for row in rows:
            values = [row.get(col, "") for col in columns]
            fh.write("\t".join(_tsv_value(v) for v in values) + "\n")


def write_summary(
    path: str | Path,
    results: Iterable[tuple[str, list[Annotation]]],
    motif_names: Iterable[str],
) -> None:
    """Write per-motif count and alpha summary statistics."""
    path = Path(path)
    alphas_by_motif = {name: [] for name in motif_names}
    seqs_by_motif = {name: set() for name in motif_names}
    total_sequences = 0
    for seq_id, anns in results:
        total_sequences += 1
        for ann in anns:
            alphas_by_motif.setdefault(ann.motif_name, []).append(ann.alpha)
            seqs_by_motif.setdefault(ann.motif_name, set()).add(seq_id)

    columns = [
        "motif_name",
        "hit_count",
        "sequence_count",
        "hits_per_sequence",
        "mean_alpha",
        "median_alpha",
        "alpha_p25",
        "alpha_p75",
    ]
    with path.open("w") as fh:
        fh.write("\t".join(columns) + "\n")
        for name in motif_names:
            alphas = np.array(alphas_by_motif.get(name, []), dtype=float)
            hit_count = int(alphas.size)
            row = {
                "motif_name": name,
                "hit_count": hit_count,
                "sequence_count": len(seqs_by_motif.get(name, set())),
                "hits_per_sequence": hit_count / total_sequences if total_sequences else 0.0,
                "mean_alpha": float(alphas.mean()) if hit_count else 0.0,
                "median_alpha": float(np.median(alphas)) if hit_count else 0.0,
                "alpha_p25": float(np.percentile(alphas, 25)) if hit_count else 0.0,
                "alpha_p75": float(np.percentile(alphas, 75)) if hit_count else 0.0,
            }
            fh.write("\t".join(_tsv_value(row[col]) for col in columns) + "\n")


def write_parameters(path: str | Path, params: dict[str, Any]) -> None:
    """Write run parameters as stable, JSON-serialisable metadata."""
    path = Path(path)
    with path.open("w") as fh:
        json.dump(_json_ready(params), fh, indent=2, sort_keys=True)
        fh.write("\n")


def write_run_outputs(
    out_dir: str | Path,
    results: list[tuple[str, list[Annotation]]],
    motif_rows: list[dict[str, Any]],
    parameters: dict[str, Any],
) -> None:
    """Write the HMMMPH-native output directory."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    motif_lengths = {str(row["motif_name"]): int(row["length"]) for row in motif_rows}
    motif_names = [str(row["motif_name"]) for row in motif_rows]
    write_annotations(out_path / "annotations.tsv", results)
    write_hits(out_path / "hits.tsv", results, motif_lengths)
    write_motif_data(out_path / "motif_data.tsv", motif_rows)
    write_summary(out_path / "summary.tsv", results, motif_names)
    write_parameters(out_path / "parameters.json", parameters)


def _tsv_value(value: Any) -> str:
    if isinstance(value, float | np.floating):
        return f"{float(value):.6g}"
    if isinstance(value, int | np.integer):
        return str(int(value))
    return str(value)


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_ready(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value
