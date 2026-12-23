"""Legacy plug-in MLE Gaussian emission model and sliding-window helpers."""

from __future__ import annotations

import numba
import numpy as np

from hmmmph.emission.params import _LOG2PI, _normalize_cap_len, normalize_bg_freqs, smooth_pwm
from hmmmph.types import Motif


def _sliding_inner(attr: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Sliding Frobenius inner product ``<A_i, F>_F`` over all valid positions."""
    N = attr.shape[1]
    L = template.shape[1]
    out = np.zeros(N - L + 1)
    for ch in range(4):
        out += np.correlate(attr[ch], template[ch], mode="valid")
    return out


def _sliding_sq_sum(attr: np.ndarray, L: int) -> np.ndarray:
    """Sum of squared attribution values ``||A_i||_F^2`` in each length-L window."""
    sq = (attr**2).sum(axis=0)
    cs = np.concatenate([[0.0], sq.cumsum()])
    return cs[L:] - cs[:-L]


def _sliding_sq_sums_by_length(attr: np.ndarray, unique_lengths: np.ndarray) -> np.ndarray:
    """Squared attribution window sums ``(G, N)`` for every unique motif length."""
    N = attr.shape[1]
    sq = (attr**2).sum(axis=0)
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


@numba.njit(cache=True, nogil=True)
def _score_matrix_gaussian(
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
    seq_weight: float,
    allow_negative_alpha: bool,
    min_alpha: float,
) -> None:
    """Fill motif rows for the legacy plug-in MLE Gaussian emission model."""
    K = lengths.shape[0]
    N = attr.shape[1]

    for m in range(K):
        L = lengths[m]
        if L > N:
            continue

        f_sq_norm = f_sq_norms[m]
        if f_sq_norm <= 0.0:
            continue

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
            alphas[m, start] = alpha

            if (not allow_negative_alpha and alpha <= 0.0) or (
                min_alpha > 0.0 and alpha < min_alpha
            ):
                continue

            explained = inner * inner / f_sq_norm
            sq_sum = sq_sums_by_length[group_idx_by_motif[m], start]
            scores[m, start] = seq_weight * log_seq + norm - (sq_sum - explained) / (2.0 * sigma2_m)


def motif_score_track(
    attr: np.ndarray,
    base_indices: np.ndarray,
    motif: Motif,
    sigma2: float,
    *,
    bg_freqs: np.ndarray | None = None,
    pwm_pseudocount: float = 1.0,
    seq_weight: float = 1.0,
    seq_weight_cap_len: float | None = None,
    allow_negative_alpha: bool = False,
    min_alpha: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian log-emission scores and MLE amplitudes for all valid starting positions."""
    if seq_weight < 0.0:
        raise ValueError(f"seq_weight must be non-negative; got {seq_weight}")

    F = motif.mean_hyp_contrib
    L = F.shape[1]
    n_valid = attr.shape[1] - L + 1

    F_sq_norm = float((F**2).sum())
    if F_sq_norm <= 0.0:
        return np.full(n_valid, -np.inf, dtype=np.float64), np.zeros(n_valid, dtype=np.float64)

    inner = _sliding_inner(attr, F)
    alphas = inner / F_sq_norm
    sq_sum = _sliding_sq_sum(attr, L)
    explained = inner**2 / F_sq_norm
    log_attr = -2.0 * L * (_LOG2PI + np.log(sigma2)) - (sq_sum - explained) / (2.0 * sigma2)

    if seq_weight != 0.0:
        base_windows = np.lib.stride_tricks.sliding_window_view(base_indices, L)
        pwm_smooth = smooth_pwm(
            motif.pwm,
            bg_freqs=bg_freqs,
            n_seqlets=motif.n_seqlets,
            pseudocount=pwm_pseudocount,
        )
        log_seq = np.log(pwm_smooth)[base_windows, np.arange(L)].sum(axis=1)
        cap_len = _normalize_cap_len(seq_weight_cap_len)
        if cap_len is not None and L > cap_len:
            bg_log = np.log(np.clip(normalize_bg_freqs(bg_freqs), 1e-9, 1.0))
            log_bg_win = bg_log[base_windows].sum(axis=1)
            gamma = cap_len / float(L)
            log_seq = gamma * log_seq + (1.0 - gamma) * log_bg_win
        scores = seq_weight * log_seq + log_attr
    else:
        scores = log_attr

    if not allow_negative_alpha:
        scores = np.where(alphas > 0.0, scores, -np.inf)
    if min_alpha > 0.0:
        scores = np.where(alphas >= min_alpha, scores, -np.inf)

    return scores, alphas


def background_score_track(
    attr: np.ndarray,
    base_indices: np.ndarray,
    bg_log_freqs: np.ndarray,
    sigma2_bg: float,
    seq_weight: float = 1.0,
) -> np.ndarray:
    """Background log-emission at every position under the legacy Gaussian model."""
    if seq_weight < 0.0:
        raise ValueError(f"seq_weight must be non-negative; got {seq_weight}")
    log_attr = -2.0 * (_LOG2PI + np.log(sigma2_bg)) - (attr**2).sum(axis=0) / (2.0 * sigma2_bg)
    if seq_weight == 0.0:
        return log_attr
    return seq_weight * bg_log_freqs[base_indices] + log_attr
