"""
Emission score computation: PWM log-scores, CWM sliding inner products, and score
matrix precomputation for all motifs and background.
"""

from __future__ import annotations

import numpy as np

from hmmmph.types import AttributionMap, Motif

_LOG2PI = np.log(2.0 * np.pi)


def information_content(pwm: np.ndarray) -> np.ndarray:
    """Per-position information content from a PWM.

    Parameters
    ----------
    pwm:
        Shape (4, L). Each column should sum to 1.

    Returns
    -------
    np.ndarray
        Shape (L,), values in [0, 2] bits. Fully conserved positions have
        IC = 2; positions with uniform base frequencies have IC = 0.
    """
    pwm_safe = np.clip(pwm, 1e-9, 1.0)
    entropy = -(pwm_safe * np.log2(pwm_safe)).sum(axis=0)  # (L,)
    return 2.0 - entropy


def template_from_pwm(pwm: np.ndarray) -> np.ndarray:
    """Build an attribution template from a PWM using information content.

    Fallback for when ``Motif.mean_hyp_contrib`` is unavailable.
    Sets ``f[b, j] = IC[j] * pwm[b, j]``, so high-IC positions contribute
    large expected attributions and degenerate positions contribute near zero.

    Parameters
    ----------
    pwm:
        Shape (4, L).

    Returns
    -------
    np.ndarray
        Shape (4, L).
    """
    ic = information_content(pwm)  # (L,)
    return ic[np.newaxis, :] * pwm  # (4, L)


# ---------------------------------------------------------------------------
# Private sliding-window helpers
# ---------------------------------------------------------------------------


def _sliding_inner(attr: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Sliding Frobenius inner product <A_i, F>_F over all valid positions.

    np.correlate(a, v, 'valid') computes the 1-D cross-correlation
    sum_j a[i+j] * v[j] for each offset i where the full window fits,
    which is exactly the per-channel sliding dot product we need.
    Summing over the 4 base channels gives the Frobenius inner product
    between the length-L attribution window and the template.

    Parameters
    ----------
    attr:
        Shape (4, N).
    template:
        Shape (4, L).

    Returns
    -------
    np.ndarray
        Shape (N - L + 1,). Entry i = sum_{b,j} attr[b, i+j] * template[b, j].
    """
    N = attr.shape[1]
    L = template.shape[1]
    out = np.zeros(N - L + 1)
    for ch in range(4):
        out += np.correlate(attr[ch], template[ch], mode="valid")
    return out


def _sliding_sq_sum(attr: np.ndarray, L: int) -> np.ndarray:
    """Sum of squared attribution values in each length-L window.

    Computed in O(N) via the prefix-sum (cumsum) trick. Define the
    per-position squared Frobenius norm s_n = sum_b attr[b, n]^2 and its
    prefix sum C_k = sum_{n=0}^{k-1} s_n with C_0 = 0. Then:

        W_i = s_i + s_{i+1} + ... + s_{i+L-1} = C_{i+L} - C_i

    so every window sum is a single subtraction of two prefix-sum entries,
    giving O(N) total work regardless of L.

    Parameters
    ----------
    attr:
        Shape (4, N).
    L:
        Window length.

    Returns
    -------
    np.ndarray
        Shape (N - L + 1,). Entry i = ||A_i||_F^2.
    """
    sq = (attr**2).sum(axis=0)  # (N,)
    cs = np.concatenate([[0.0], sq.cumsum()])  # prefix sums, length N+1
    return cs[L:] - cs[:-L]


def _sliding_log_pwm(pwm: np.ndarray, base_indices: np.ndarray) -> np.ndarray:
    """Sliding sum of log-PWM scores over all valid positions.

    Two numpy tricks make this fully vectorized with no Python loop:

    1. ``sliding_window_view(base_indices, L)`` returns a zero-copy strided
       view of shape ``(N-L+1, L)`` where ``windows[i, j] = base_indices[i+j]``
       — every length-L window of base indices, stacked as rows.

    2. ``log_pwm[windows, np.arange(L)]`` is 2-D fancy indexing: for each
       ``(i, j)`` it selects ``log_pwm[base_indices[i+j], j]``, i.e. the
       log probability of the observed base at motif column j. The result has
       shape ``(N-L+1, L)`` and summing over axis 1 gives one score per window.

    Parameters
    ----------
    pwm:
        Shape (4, L).
    base_indices:
        Integer array of shape (N,) with values in [0, 3].

    Returns
    -------
    np.ndarray
        Shape (N - L + 1,). Entry i = sum_j log(pwm[base_indices[i+j], j]).
    """
    L = pwm.shape[1]
    log_pwm = np.log(np.clip(pwm, 1e-9, 1.0))  # (4, L)
    windows = np.lib.stride_tricks.sliding_window_view(base_indices, L)  # (N-L+1, L)
    return log_pwm[windows, np.arange(L)].sum(axis=1)


# ---------------------------------------------------------------------------
# Public emission functions
# ---------------------------------------------------------------------------


def motif_score_track(
    attr: np.ndarray,
    base_indices: np.ndarray,
    motif: Motif,
    sigma2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian log-emission scores and MLE amplitudes for all valid starting positions.

    Uses vector (hypothetical attribution) mode: all 4 channels contribute to
    the emission. The Gaussian log-likelihood marginalises over the amplitude
    by substituting the closed-form MLE alpha_hat:

        alpha_hat_i = <A_i, F>_F / ||F||_F^2

        log p(A_i | motif, sigma2) = -2L * log(2*pi*sigma2)
                                      - (||A_i||^2 - <A_i,F>^2/||F||^2) / (2*sigma2)

    This preserves the L-proportional residual penalty that is essential for
    correct calibration: for noise windows under a tight sigma2, the penalty
    -(sq_sum - explained)/(2*sigma2) is large and negative, so smaller sigma2
    reliably suppresses spurious annotations rather than inflating them.

    Parameters
    ----------
    attr:
        Shape (4, N) attribution array, all four channels (including
        hypothetical attributions for non-observed bases).
    base_indices:
        Shape (N,) integer array of observed base indices.
    motif:
        Motif whose ``mean_hyp_contrib`` is used as template F.
    sigma2:
        Gaussian noise variance for this motif.

    Returns
    -------
    scores:
        Shape (N - L + 1,). Gaussian log-emission + PWM log-score at MLE
        alpha for each start position.
    alphas:
        Shape (N - L + 1,). MLE amplitude estimate for each start position.
    """
    F = motif.mean_hyp_contrib  # (4, L)
    L = F.shape[1]

    F_sq_norm = float((F**2).sum())  # ||F||_F^2

    # <A_i, F>_F for every valid start position
    inner = _sliding_inner(attr, F)  # (N-L+1,)

    # MLE alpha at each position
    alphas = inner / F_sq_norm  # (N-L+1,)

    # Sliding squared Frobenius norm of each L-window
    sq_sum = _sliding_sq_sum(attr, L)  # (N-L+1,)

    # Gaussian log-likelihood at MLE alpha: normalization + residual term
    explained = inner**2 / F_sq_norm  # (N-L+1,)
    log_attr = -2.0 * L * (_LOG2PI + np.log(sigma2)) - (sq_sum - explained) / (2.0 * sigma2)

    # Log-PWM sequence score
    log_seq = _sliding_log_pwm(motif.pwm, base_indices)  # (N-L+1,)

    return log_seq + log_attr, alphas


def background_score_track(
    attr: np.ndarray,
    base_indices: np.ndarray,
    bg_log_freqs: np.ndarray,
    sigma2_bg: float,
) -> np.ndarray:
    """Background log-emission at every position.

    Emission: log p_bg(b_i) + sum_b log N(attr[b, i] | 0, sigma2_bg)

    Parameters
    ----------
    attr:
        Shape (4, N).
    base_indices:
        Shape (N,) integer array of observed base indices.
    bg_log_freqs:
        Shape (4,) log background base frequencies.
    sigma2_bg:
        Background Gaussian noise variance.

    Returns
    -------
    np.ndarray
        Shape (N,).
    """
    log_seq = bg_log_freqs[base_indices]  # (N,)
    # Prefactor: 4 channels × (-1/2) per Gaussian = -2.0 (one position at a time).
    log_attr = -2.0 * (_LOG2PI + np.log(sigma2_bg)) - (attr**2).sum(axis=0) / (
        2.0 * sigma2_bg
    )  # (N,)
    return log_seq + log_attr


def score_matrix(
    attr_map: AttributionMap,
    motifs: list[Motif],
    sigma2: float | np.ndarray,
    sigma2_bg: float,
    bg_freqs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute emission scores for all motifs and background.

    Parameters
    ----------
    attr_map:
        The attribution map to score.
    motifs:
        List of K motifs.
    sigma2:
        Gaussian noise variance. Either a single float (shared across all
        motifs) or a (K,) array of per-motif variances.
    sigma2_bg:
        Background noise variance.
    bg_freqs:
        Shape (4,) background base frequencies. Defaults to uniform (0.25).

    Returns
    -------
    scores:
        Shape (K + 1, N). ``scores[m, i]`` is the log-emission for motif m
        **starting** at position i; invalid positions (motif would exceed the
        sequence) are ``-inf``. ``scores[K, i]`` is the background
        log-emission at position i.
    alphas:
        Shape (K, N). ``alphas[m, i]`` is the MLE amplitude for motif m
        starting at position i (0.0 at invalid positions).
    """
    K = len(motifs)
    N = attr_map.length
    attr = attr_map.attributions
    base_idx = attr_map.base_indices()

    if bg_freqs is None:
        bg_freqs = np.full(4, 0.25)
    bg_log_freqs = np.log(bg_freqs)

    # broadcast_to expands a scalar (or length-1 array) to shape (K,) without
    # allocating; if sigma2 is already a (K,) array it passes through unchanged.
    sigma2_arr = np.broadcast_to(np.asarray(sigma2, dtype=float), (K,))

    scores = np.full((K + 1, N), -np.inf)
    alphas = np.zeros((K, N))

    # Background row
    scores[K] = background_score_track(attr, base_idx, bg_log_freqs, sigma2_bg)

    # Motif rows
    for m, motif in enumerate(motifs):
        L = motif.length
        if L > N:
            continue
        n_valid = N - L + 1
        s, a = motif_score_track(attr, base_idx, motif, float(sigma2_arr[m]))
        scores[m, :n_valid] = s
        alphas[m, :n_valid] = a

    return scores, alphas
