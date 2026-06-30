"""
Emission score computation: PWM log-scores, CWM sliding inner products, and score
matrix precomputation for all motifs and background.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hmmmph.types import AttributionMap, Motif

_LOG2PI = np.log(2.0 * np.pi)

try:
    import numba

    _njit = numba.njit(cache=True)
    _USE_NUMBA = True
except ImportError:

    def _njit(fn):  # no-op decorator when numba is not installed
        return fn

    _USE_NUMBA = False


@dataclass(frozen=True)
class EmissionParams:
    """Packed motif arrays for the optional numba emission kernel.

    The emission score has two kinds of repeated work:

    - motif-specific terms: template dot products, PWM log-scores, template
      norms, and motif lengths;
    - sequence-only terms: squared attribution norms for each length-L window.

    ``EmissionParams`` stores the motif-specific arrays once per decoder. The
    per-sequence squared-window norms are computed separately in
    :func:`_sliding_sq_sums_by_length` and indexed through
    ``group_idx_by_motif``.
    """

    lengths: np.ndarray
    unique_lengths: np.ndarray
    group_idx_by_motif: np.ndarray
    templates: np.ndarray
    log_pwms: np.ndarray
    f_sq_norms: np.ndarray


def make_emission_params(motifs: list[Motif]) -> EmissionParams:
    """Pack motif templates, log-PWMs, lengths, and length groups.

    Numba kernels cannot operate on Python ``Motif`` objects, so this converts
    a motif list into dense numeric arrays. Motifs with shorter lengths occupy
    only the leading ``:L`` columns of the packed arrays; padded columns are
    never read because each motif carries its own length.
    """
    K = len(motifs)
    max_len = max((m.length for m in motifs), default=0)
    lengths = np.array([m.length for m in motifs], dtype=np.int64)
    unique_lengths, group_idx_by_motif = np.unique(lengths, return_inverse=True)
    templates = np.zeros((K, 4, max_len), dtype=np.float64)
    log_pwms = np.zeros((K, 4, max_len), dtype=np.float64)
    f_sq_norms = np.zeros(K, dtype=np.float64)

    for m, motif in enumerate(motifs):
        L = motif.length
        templates[m, :, :L] = np.asarray(motif.mean_hyp_contrib, dtype=np.float64)
        log_pwms[m, :, :L] = np.log(np.clip(np.asarray(motif.pwm, dtype=np.float64), 1e-9, 1.0))
        f_sq_norms[m] = float((templates[m, :, :L] ** 2).sum())

    return EmissionParams(
        lengths=lengths,
        unique_lengths=unique_lengths.astype(np.int64, copy=False),
        group_idx_by_motif=group_idx_by_motif.astype(np.int64, copy=False),
        templates=templates,
        log_pwms=log_pwms,
        f_sq_norms=f_sq_norms,
    )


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


def _sliding_sq_sums_by_length(attr: np.ndarray, unique_lengths: np.ndarray) -> np.ndarray:
    """Squared attribution window sums for every unique motif length.

    The Gaussian residual for motif m at start i needs ``||A_i||_F^2`` for the
    attribution window whose width is ``L_m``. That quantity depends only on
    the sequence and the motif length, not on which motif of that length is
    being scored.

    This helper computes the per-position squared attribution norm once,
    builds one prefix sum, and then fills a dense ``(G, N)`` table where
    ``out[g, i]`` is the squared Frobenius norm of the length
    ``unique_lengths[g]`` attribution window starting at ``i``. Invalid starts
    remain zero and are never read by the scoring kernel.
    """
    N = attr.shape[1]
    sq = (attr**2).sum(axis=0)  # (N,)
    cs = np.empty(N + 1, dtype=np.float64)
    cs[0] = 0.0
    cs[1:] = np.cumsum(sq)

    out = np.zeros((len(unique_lengths), N), dtype=np.float64)
    for g, L_raw in enumerate(unique_lengths):
        L = int(L_raw)
        if L <= N:
            n_valid = N - L + 1
            out[g, :n_valid] = cs[L:] - cs[:-L]
    return out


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


def _sliding_log_pwm_from_windows(pwm: np.ndarray, windows: np.ndarray) -> np.ndarray:
    """Sliding sum of log-PWM scores using precomputed base-index windows."""
    L = pwm.shape[1]
    log_pwm = np.log(np.clip(pwm, 1e-9, 1.0))  # (4, L)
    return log_pwm[windows, np.arange(L)].sum(axis=1)


def _motif_score_track_cached(
    attr: np.ndarray,
    base_windows: np.ndarray,
    sq_sum: np.ndarray,
    motif: Motif,
    sigma2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Motif score track using per-length sequence caches."""
    F = motif.mean_hyp_contrib  # (4, L)
    L = F.shape[1]

    F_sq_norm = float((F**2).sum())  # ||F||_F^2

    # <A_i, F>_F for every valid start position
    inner = _sliding_inner(attr, F)  # (N-L+1,)

    # MLE alpha at each position
    alphas = inner / F_sq_norm  # (N-L+1,)

    # Gaussian log-likelihood at MLE alpha: normalization + residual term
    explained = inner**2 / F_sq_norm  # (N-L+1,)
    log_attr = -2.0 * L * (_LOG2PI + np.log(sigma2)) - (sq_sum - explained) / (2.0 * sigma2)

    # Log-PWM sequence score
    log_seq = _sliding_log_pwm_from_windows(motif.pwm, base_windows)  # (N-L+1,)

    return log_seq + log_attr, alphas


def _score_matrix_numba_kernel_scalar(
    attr: np.ndarray,
    base_idx: np.ndarray,
    lengths: np.ndarray,
    group_idx_by_motif: np.ndarray,
    templates: np.ndarray,
    log_pwms: np.ndarray,
    f_sq_norms: np.ndarray,
    sq_sums_by_length: np.ndarray,
    sigma2_arr: np.ndarray,
    scores: np.ndarray,
    alphas: np.ndarray,
    log2pi: float,
) -> None:
    """Fill motif rows using explicit scalar loops for numba compilation.

    The kernel does only motif-specific work:

    1. compute ``<A_i, F_m>`` for each motif/start;
    2. accumulate the motif PWM log-score for the observed sequence;
    3. combine those with the precomputed sequence-only ``||A_i||^2`` table.

    ``sq_sums_by_length[group_idx_by_motif[m], start]`` supplies
    ``||A_i||^2`` for the motif's length, avoiding redundant square/add work
    across motifs that share a length.
    """
    K = lengths.shape[0]
    N = attr.shape[1]

    for m in range(K):
        L = lengths[m]
        if L > N:
            continue

        f_sq_norm = f_sq_norms[m]
        sigma2_m = sigma2_arr[m]
        norm = -2.0 * L * (log2pi + np.log(sigma2_m))
        n_valid = N - L + 1

        for start in range(n_valid):
            inner = 0.0
            log_seq = 0.0

            for pos in range(L):
                base = base_idx[start + pos]
                log_seq += log_pwms[m, base, pos]

                for ch in range(4):
                    attr_val = attr[ch, start + pos]
                    inner += attr_val * templates[m, ch, pos]

            alpha = inner / f_sq_norm
            explained = inner * inner / f_sq_norm
            sq_sum = sq_sums_by_length[group_idx_by_motif[m], start]
            scores[m, start] = log_seq + norm - (sq_sum - explained) / (2.0 * sigma2_m)
            alphas[m, start] = alpha


_score_matrix_numba_kernel = _njit(_score_matrix_numba_kernel_scalar)


def _score_motif_rows_numpy(
    attr: np.ndarray,
    base_idx: np.ndarray,
    motifs: list[Motif],
    sigma2_arr: np.ndarray,
    scores: np.ndarray,
    alphas: np.ndarray,
) -> None:
    """Fill motif rows with the grouped NumPy implementation."""
    N = attr.shape[1]

    motif_indices_by_length: dict[int, list[int]] = {}
    for m, motif in enumerate(motifs):
        if motif.length <= N:
            motif_indices_by_length.setdefault(motif.length, []).append(m)

    for L, motif_indices in motif_indices_by_length.items():
        n_valid = N - L + 1
        base_windows = np.lib.stride_tricks.sliding_window_view(base_idx, L)
        sq_sum = _sliding_sq_sum(attr, L)
        for m in motif_indices:
            s, a = _motif_score_track_cached(
                attr,
                base_windows,
                sq_sum,
                motifs[m],
                float(sigma2_arr[m]),
            )
            scores[m, :n_valid] = s
            alphas[m, :n_valid] = a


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
    L = motif.mean_hyp_contrib.shape[1]
    base_windows = np.lib.stride_tricks.sliding_window_view(base_indices, L)
    sq_sum = _sliding_sq_sum(attr, L)
    return _motif_score_track_cached(attr, base_windows, sq_sum, motif, sigma2)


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
    emission_params: EmissionParams | None = None,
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
    emission_params:
        Optional packed motif arrays for the numba emission kernel. Supplying
        this avoids repacking motifs for every sequence.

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
    attr = np.asarray(attr_map.attributions, dtype=np.float64)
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

    if _USE_NUMBA and K > 0:
        params = emission_params if emission_params is not None else make_emission_params(motifs)
        sq_sums_by_length = _sliding_sq_sums_by_length(attr, params.unique_lengths)
        _score_matrix_numba_kernel(
            attr,
            base_idx.astype(np.int64, copy=False),
            params.lengths,
            params.group_idx_by_motif,
            params.templates,
            params.log_pwms,
            params.f_sq_norms,
            sq_sums_by_length,
            sigma2_arr.astype(np.float64, copy=False),
            scores,
            alphas,
            float(_LOG2PI),
        )
    else:
        _score_motif_rows_numpy(attr, base_idx, motifs, sigma2_arr, scores, alphas)

    return scores, alphas
