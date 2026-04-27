"""
Annotate attribution maps with motifs using Viterbi dynamic programming
over the emission model.
"""

from __future__ import annotations

import numpy as np

from hmmmph.types import Annotation, AttributionMap, Motif

try:
    import numba

    _njit = numba.njit(cache=True)
    _USE_NUMBA = True
except ImportError:

    def _njit(fn):  # no-op decorator when numba is not installed
        return fn

    _USE_NUMBA = False


def _viterbi_dp_scalar(
    scores: np.ndarray,
    alphas: np.ndarray,
    lengths: np.ndarray,
    log_trans: np.ndarray,
    log_stay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Inner Viterbi DP kernel — operates on arrays only for numba compatibility.

    The K loop inside the position loop is written as explicit scalar iterations
    rather than vectorized numpy operations. numba compiles this to native code;
    for moderate K the scalar loop is faster than numpy overhead on small arrays.

    Parameters
    ----------
    scores:
        Shape (K+1, N). Precomputed log-emission scores; row K is background.
    alphas:
        Shape (K, N). MLE amplitude estimates.
    lengths:
        Shape (K,) int64. Motif lengths.
    log_trans:
        Shape (K,) float64. Log transition probabilities background → motif m.
    log_stay:
        float64. Log probability of staying in background.

    Returns
    -------
    ann_starts, ann_ends, ann_mot_idx, ann_alphas, ann_log_scores : np.ndarray
        Pre-allocated output arrays of length N; valid entries are ``[:n_found]``.
    n_found : int
        Number of annotations written.
    """
    K = lengths.shape[0]
    N = scores.shape[1]
    NEG_INF = -np.inf

    best = np.full(N + 1, NEG_INF)
    best[0] = 0.0
    back = np.full(N + 1, -2, dtype=np.int64)  # -1 background, >=0 motif index

    for end in range(1, N + 1):
        i = end - 1
        best_val = best[end - 1] + log_stay + scores[K, i]
        best_prev = -1

        for m in range(K):
            start_m = end - lengths[m]
            if start_m >= 0:
                c = best[start_m] + log_trans[m] + scores[m, start_m]
                if c > best_val:
                    best_val = c
                    best_prev = m

        best[end] = best_val
        back[end] = best_prev

    # --- Traceback — write into pre-allocated output arrays ---
    ann_starts = np.empty(N, dtype=np.int64)
    ann_ends = np.empty(N, dtype=np.int64)
    ann_mot_idx = np.empty(N, dtype=np.int64)
    ann_alphas = np.empty(N, dtype=np.float64)
    ann_log_scores = np.empty(N, dtype=np.float64)
    n_found = 0

    idx = N
    while idx > 0:
        prev = back[idx]
        if prev == -1:
            idx -= 1
        else:
            m = prev
            start = idx - lengths[m]
            ann_starts[n_found] = start
            ann_ends[n_found] = idx
            ann_mot_idx[n_found] = m
            ann_alphas[n_found] = alphas[m, start]
            ann_log_scores[n_found] = scores[m, start]
            n_found += 1
            idx = start

    return ann_starts, ann_ends, ann_mot_idx, ann_alphas, ann_log_scores, n_found


# Compiled version of _viterbi_dp_scalar; falls back to plain Python without numba.
_viterbi_dp = _njit(_viterbi_dp_scalar)


def _viterbi_dp_np(
    scores: np.ndarray,
    alphas: np.ndarray,
    lengths: np.ndarray,
    log_trans: np.ndarray,
    log_stay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Numpy-vectorized Viterbi DP kernel — used when numba is not available.

    The motif update at each position is vectorized over K with numpy fancy
    indexing, avoiding a Python loop over motifs. This is faster than the scalar
    loop in ``_viterbi_dp`` when running as interpreted Python (typically K > 10).
    When numba *is* available, ``_viterbi_dp`` is preferred because numba
    eliminates Python overhead entirely and the scalar loop compiles to
    branchless native code that is 2–5× faster than this numpy path.

    The output format is identical to ``_viterbi_dp``.
    """
    K = lengths.shape[0]
    N = scores.shape[1]
    NEG_INF = -np.inf
    mot_idx = np.arange(K)

    best = np.full(N + 1, NEG_INF)
    best[0] = 0.0
    back = np.full(N + 1, -2, dtype=np.int64)

    for end in range(1, N + 1):
        i = end - 1
        starts_k = end - lengths  # (K,)
        valid = starts_k >= 0
        best_val = float(best[end - 1] + log_stay + scores[K, i])
        best_prev = -1

        if valid.any():
            safe = np.where(valid, starts_k, 0)
            candidates = best[safe] + log_trans + scores[mot_idx, safe]
            masked = np.where(valid, candidates, NEG_INF)
            best_mot_val = float(masked.max())
            if best_mot_val > best_val:
                best_val = best_mot_val
                best_prev = int(masked.argmax())

        best[end] = best_val
        back[end] = best_prev

    # Traceback — same structure as _viterbi_dp
    ann_starts = np.empty(N, dtype=np.int64)
    ann_ends = np.empty(N, dtype=np.int64)
    ann_mot_idx = np.empty(N, dtype=np.int64)
    ann_alphas = np.empty(N, dtype=np.float64)
    ann_log_scores = np.empty(N, dtype=np.float64)
    n_found = 0

    idx = N
    while idx > 0:
        prev = int(back[idx])
        if prev == -1:
            idx -= 1
        else:
            m = prev
            start = idx - int(lengths[m])
            ann_starts[n_found] = start
            ann_ends[n_found] = idx
            ann_mot_idx[n_found] = m
            ann_alphas[n_found] = alphas[m, start]
            ann_log_scores[n_found] = scores[m, start]
            n_found += 1
            idx = start

    return ann_starts, ann_ends, ann_mot_idx, ann_alphas, ann_log_scores, n_found


def viterbi(
    scores: np.ndarray,
    alphas: np.ndarray,
    motifs: list[Motif],
    trans_motif: float | np.ndarray,
) -> list[Annotation]:
    """Decode an attribution map via semi-Markov Viterbi.

    Operates on the precomputed log-emission score matrix from
    :func:`~hmmmph.emission.score_matrix`. The state space has one background
    state (emits one position at a time) and K motif states (each consumes
    exactly L_m consecutive positions when entered).

    DP recurrence (log-space) over consumed prefix length ``j``, where ``V[j]``
    is the best log-probability for the first ``j`` positions and ``V[0] = 0``
    is the empty-prefix sentinel:

        V[j] = max(
            V[j-1] + log_stay + scores[K, j-1],
            max_m V[j-L_m] + log_pi_m + scores[m, j-L_m]
        )

    A motif of length ``L_m`` that ends at prefix ``j`` therefore competes
    directly against the background path for the same consumed prefix, rather
    than being combined with an extra background emission at its terminal base.

    Dispatches to the fastest available kernel:

    - **numba** (``[fast]`` extra): ``_viterbi_dp`` — scalar loop compiled to
      native code; ~20–50× faster than pure Python for typical (N, K).
    - **numpy fallback**: ``_viterbi_dp_np`` — vectorized over K with numpy
      fancy indexing; ~10–20× faster than scalar Python for K > ~10.

    Parameters
    ----------
    scores:
        Shape (K+1, N). ``scores[m, i]`` is the log-emission for motif m
        starting at position i; ``scores[K, i]`` is the background
        log-emission at position i.
    alphas:
        Shape (K, N). MLE amplitude estimates from ``score_matrix``.
    motifs:
        List of K motifs.
    trans_motif:
        Background-to-motif transition probability. Either a single float
        (shared across all motifs) or a (K,) array of per-motif probabilities.
        Must satisfy ``sum(trans_motif) < 1``.

    Returns
    -------
    list[Annotation]
        Motif annotations sorted by start position. Empty if no motif
        placement improves over pure background.
    """
    K = len(motifs)
    if K == 0:
        return []

    lengths = np.array([m.length for m in motifs], dtype=np.int64)
    trans_arr = np.broadcast_to(np.asarray(trans_motif, dtype=np.float64), (K,)).copy()
    if trans_arr.sum() >= 1.0:
        raise ValueError(
            f"sum(trans_motif) = {trans_arr.sum():.4g} must be < 1; "
            "reduce per-motif transition probabilities"
        )
    log_trans = np.log(trans_arr)
    log_stay = float(np.log(1.0 - trans_arr.sum()))

    _kernel = _viterbi_dp if _USE_NUMBA else _viterbi_dp_np
    starts, ends, mot_idx, ann_alphas, ann_scores, n = _kernel(
        scores.astype(np.float64),
        alphas.astype(np.float64),
        lengths,
        log_trans,
        log_stay,
    )

    # Sort by start position (traceback produces annotations in reverse order)
    order = np.argsort(starts[:n])
    return [
        Annotation(
            motif_name=motifs[mot_idx[order[k]]].name,
            start=int(starts[order[k]]),
            end=int(ends[order[k]]),
            alpha=float(ann_alphas[order[k]]),
            log_score=float(ann_scores[order[k]]),
        )
        for k in range(n)
    ]


def annotate(
    attr_map: AttributionMap,
    motifs: list[Motif],
    trans_motif: float | np.ndarray,
    sigma2: float | np.ndarray = 1.0,
    sigma2_bg: float = 1.0,
    bg_freqs: np.ndarray | None = None,
    filter_negative_alpha: bool = True,
    min_alpha: float = 0.0,
) -> list[Annotation]:
    """Score and decode an attribution map in one call.

    Convenience wrapper that calls :func:`~hmmmph.emission.score_matrix`
    followed by :func:`viterbi`.

    Parameters
    ----------
    attr_map:
        The attribution map to annotate.
    motifs:
        List of K motifs to search for.
    trans_motif:
        Background-to-motif transition probability (scalar or (K,) array).
    sigma2:
        Gaussian noise variance for the motif emission (scalar or (K,) array).
    sigma2_bg:
        Gaussian noise variance for the background emission.
    bg_freqs:
        Shape (4,) background base frequencies. Defaults to uniform (0.25).
    filter_negative_alpha:
        If True (default), drop annotations whose alpha <= 0. These are
        anti-pattern matches (attribution anti-correlated with template)
        and are biologically meaningless.
    min_alpha:
        Minimum alpha threshold applied after decoding. Annotations with
        ``alpha < min_alpha`` are dropped. Default 0.0 keeps all positive-alpha
        annotations after the anti-pattern filter.

    Returns
    -------
    list[Annotation]
        Motif annotations sorted by start position, with anti-pattern hits
        removed when ``filter_negative_alpha`` is True.
    """
    from hmmmph.emission import score_matrix

    scores, alphas = score_matrix(attr_map, motifs, sigma2, sigma2_bg, bg_freqs)
    anns = viterbi(scores, alphas, motifs, trans_motif)
    if filter_negative_alpha:
        anns = [a for a in anns if a.alpha > 0]
    if min_alpha > 0.0:
        anns = [a for a in anns if a.alpha >= min_alpha]
    return anns
