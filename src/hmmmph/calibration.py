"""Helpers for calibrating HMM emission parameters from seqlets."""

from __future__ import annotations

import numpy as np

from hmmmph.types import Motif


def cwm_support_span(motif: Motif, threshold: float = 0.3) -> tuple[int, int]:
    """Return the half-open CWM-supported core span for a motif.

    Support is the maximum absolute contribution across bases at each column.
    For ``threshold > 0``, keep columns whose support is at least
    ``threshold * max_support``. For ``threshold <= 0``, keep the smallest span
    covering nonzero-support columns. All-zero motifs fall back to the full span.
    """
    support = np.max(np.abs(motif.mean_hyp_contrib), axis=0)
    length = motif.length
    max_support = float(support.max()) if support.size else 0.0
    if max_support <= 0.0:
        return 0, length

    if threshold <= 0.0:
        keep = support > 0.0
    else:
        keep = support >= threshold * max_support

    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return 0, length
    return int(idx[0]), int(idx[-1] + 1)


def make_sigma2_calibration_inputs(
    motifs: list[Motif],
    windows: list[tuple[Motif, np.ndarray]],
    threshold: float = 0.3,
    spans: dict[str, tuple[int, int]] | None = None,
) -> tuple[list[Motif], list[tuple[Motif, np.ndarray]], dict[str, tuple[int, int]]]:
    """Crop motifs and seqlet windows for sigma2 fitting only.

    The returned motif list preserves input order and motif names, so fitted
    sigma2 values remain aligned with the original motifs. The input motifs and
    windows are never mutated.

    If *spans* is provided, each motif is cropped to ``spans[motif.name]``
    (allowing calibration to match the exact decode-time trim span); otherwise
    spans are derived from :func:`cwm_support_span` using *threshold*.
    """
    resolved_spans: dict[str, tuple[int, int]] = {}
    cropped_motifs: list[Motif] = []

    for motif in motifs:
        if spans is not None and motif.name in spans:
            span = spans[motif.name]
        else:
            span = (0, motif.length) if threshold <= 0.0 else cwm_support_span(motif, threshold)
        start, end = span
        resolved_spans[motif.name] = span
        cropped_contrib = (
            motif.contrib_scores[:, start:end].copy()
            if motif.contrib_scores is not None
            else None
        )
        cropped_motifs.append(
            Motif(
                name=motif.name,
                pwm=motif.pwm[:, start:end].copy(),
                mean_hyp_contrib=motif.mean_hyp_contrib[:, start:end].copy(),
                strand=motif.strand,
                n_seqlets=motif.n_seqlets,
                contrib_scores=cropped_contrib,
            )
        )

    cropped_by_name = {motif.name: motif for motif in cropped_motifs}
    cropped_windows: list[tuple[Motif, np.ndarray]] = []
    for motif, window in windows:
        if window.shape != (4, motif.length):
            raise ValueError(
                f"Window shape {window.shape} does not match motif '{motif.name}' "
                f"length L={motif.length}; expected (4, {motif.length})"
            )
        cropped_motif = cropped_by_name.get(motif.name)
        if cropped_motif is None:
            continue
        start, end = resolved_spans[motif.name]
        cropped_windows.append((cropped_motif, window[:, start:end].copy()))

    return cropped_motifs, cropped_windows, resolved_spans
