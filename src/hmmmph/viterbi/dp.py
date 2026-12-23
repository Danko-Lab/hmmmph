"""Compiled semi-Markov Viterbi DP and traceback kernels (single- and two-state background)."""

from __future__ import annotations

import numba
import numpy as np

from hmmmph.viterbi.params import ViterbiDecoderParams


@numba.njit(cache=True, nogil=True)
def _precompute_group_best(
    scores: np.ndarray,
    log_trans: np.ndarray,
    group_idx_by_motif: np.ndarray,
    n_groups: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(group_best_val, group_best_motif)`` for each length group and start position.

    Ties are resolved with strict ``>`` updates, preserving the lowest motif index.
    """
    K = group_idx_by_motif.shape[0]
    N = scores.shape[1]
    group_best_val = np.full((n_groups, N), -np.inf, dtype=np.float64)
    group_best_motif = np.full((n_groups, N), -1, dtype=np.int64)

    for m in range(K):
        g = group_idx_by_motif[m]
        lt_m = log_trans[m]
        for start in range(N):
            candidate = scores[m, start] + lt_m
            if candidate > group_best_val[g, start]:
                group_best_val[g, start] = candidate
                group_best_motif[g, start] = m

    return group_best_val, group_best_motif


def _precompute_group_best_motif(
    scores: np.ndarray,
    params: ViterbiDecoderParams,
) -> np.ndarray:
    """Return best motif index for each length group and start position."""
    _, group_best_motif = _precompute_group_best(
        scores,
        params.log_trans,
        params.group_idx_by_motif,
        params.unique_lengths.shape[0],
    )
    return group_best_motif


@numba.njit(cache=True, nogil=True)
def _dp_single_grouped(
    bg_active: np.ndarray,
    unique_lengths: np.ndarray,
    group_best_val: np.ndarray,
    group_best_motif: np.ndarray,
    log_stay: float,
    best_a: np.ndarray,
    back_a: np.ndarray,
) -> None:
    """Forward single-state semi-Markov Viterbi DP over length-grouped best candidates."""
    G = unique_lengths.shape[0]
    N = bg_active.shape[0]
    best_a[0] = 0.0
    back_a[0] = -2

    for end in range(1, N + 1):
        i = end - 1
        best_val = best_a[i] + log_stay + bg_active[i]
        best_prev = -1

        for g in range(G):
            start_g = end - unique_lengths[g]
            if start_g >= 0:
                m = group_best_motif[g, start_g]
                if m >= 0:
                    c = best_a[start_g] + group_best_val[g, start_g]
                    if c > best_val or (best_prev >= 0 and c == best_val and m < best_prev):
                        best_val = c
                        best_prev = m

        best_a[end] = best_val
        back_a[end] = best_prev


@numba.njit(cache=True, nogil=True)
def _dp_two_state_grouped(
    bg_quiet: np.ndarray,
    bg_active: np.ndarray,
    unique_lengths: np.ndarray,
    group_best_val: np.ndarray,
    group_best_motif: np.ndarray,
    log_qq: float,
    log_qa: float,
    log_aq: float,
    log_aa: float,
    log_init_q: float,
    log_init_a: float,
    best_q: np.ndarray,
    best_a: np.ndarray,
    back_q: np.ndarray,
    back_a: np.ndarray,
) -> None:
    """Forward two-state semi-Markov Viterbi DP over length-grouped best candidates."""
    G = unique_lengths.shape[0]
    N = bg_active.shape[0]
    best_q[0] = log_init_q
    best_a[0] = log_init_a
    back_q[0] = 0
    back_a[0] = -2

    for end in range(1, N + 1):
        i = end - 1
        q_from_q = best_q[i] + log_qq
        q_from_a = best_a[i] + log_aq
        if q_from_a > q_from_q:
            best_q[end] = q_from_a + bg_quiet[i]
            back_q[end] = 1
        else:
            best_q[end] = q_from_q + bg_quiet[i]
            back_q[end] = 0

        a_from_q = best_q[i] + log_qa + bg_active[i]
        a_from_a = best_a[i] + log_aa + bg_active[i]
        if a_from_a >= a_from_q:
            best_val = a_from_a
            best_prev = -1
        else:
            best_val = a_from_q
            best_prev = -2

        for g in range(G):
            start_g = end - unique_lengths[g]
            if start_g >= 0:
                m = group_best_motif[g, start_g]
                if m >= 0:
                    c = best_a[start_g] + group_best_val[g, start_g]
                    if c > best_val or (best_prev >= 0 and c == best_val and m < best_prev):
                        best_val = c
                        best_prev = m

        best_a[end] = best_val
        back_a[end] = best_prev


@numba.njit(cache=True, nogil=True)
def _traceback_matrix(
    back_a: np.ndarray,
    back_q: np.ndarray,
    best_a: np.ndarray,
    best_q: np.ndarray,
    two_state: bool,
    lengths: np.ndarray,
    scores: np.ndarray,
    alphas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Trace back annotations from DP tables into output arrays using ``(K, N)`` matrices."""
    N = scores.shape[1]
    ann_starts = np.empty(N, dtype=np.int64)
    ann_ends = np.empty(N, dtype=np.int64)
    ann_mot_idx = np.empty(N, dtype=np.int64)
    ann_alphas = np.empty(N, dtype=np.float64)
    ann_log_scores = np.empty(N, dtype=np.float64)
    n_found = 0

    idx = N
    state = (1 if best_a[N] > best_q[N] else 0) if two_state else 1
    while idx > 0:
        if state == 0:
            state = back_q[idx]
            idx -= 1
        else:
            prev = back_a[idx]
            if prev == -2:
                state = 0
                idx -= 1
            elif prev == -1:
                state = 1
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
                state = 1

    return ann_starts, ann_ends, ann_mot_idx, ann_alphas, ann_log_scores, n_found


@numba.njit(cache=True, nogil=True)
def _traceback_grouped_into(
    back_a: np.ndarray,
    back_q: np.ndarray,
    best_a: np.ndarray,
    best_q: np.ndarray,
    two_state: bool,
    N: int,
    lengths: np.ndarray,
    group_idx_by_motif: np.ndarray,
    group_best_alpha: np.ndarray,
    group_best_raw: np.ndarray,
    filter_negative_alpha: bool,
    min_alpha: float,
    tb_starts: np.ndarray,
    tb_ends: np.ndarray,
    tb_mot: np.ndarray,
    tb_alpha: np.ndarray,
    tb_score: np.ndarray,
) -> int:
    """Zero-allocation traceback into caller scratch buffers from grouped score/alpha tables."""
    n_found = 0
    idx = N
    state = (1 if best_a[N] > best_q[N] else 0) if two_state else 1
    while idx > 0:
        if state == 0:
            state = back_q[idx]
            idx -= 1
        else:
            prev = back_a[idx]
            if prev == -2:
                state = 0
                idx -= 1
            elif prev == -1:
                state = 1
                idx -= 1
            else:
                m = prev
                g = group_idx_by_motif[m]
                start = idx - lengths[m]
                a_val = group_best_alpha[g, start]
                s_val = group_best_raw[g, start]
                if (not filter_negative_alpha or a_val > 0.0) and (
                    min_alpha <= 0.0 or a_val >= min_alpha
                ):
                    tb_starts[n_found] = start
                    tb_ends[n_found] = idx
                    tb_mot[n_found] = m
                    tb_alpha[n_found] = a_val
                    tb_score[n_found] = s_val
                    n_found += 1
                idx = start
                state = 1
    return n_found


@numba.njit(cache=True, nogil=True)
def _viterbi_dp(
    scores: np.ndarray,
    alphas: np.ndarray,
    lengths: np.ndarray,
    log_trans: np.ndarray,
    log_stay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Ungrouped single-state semi-Markov Viterbi DP kernel."""
    K = lengths.shape[0]
    N = scores.shape[1]

    best = np.empty(N + 1, dtype=np.float64)
    best[0] = 0.0
    back = np.full(N + 1, -2, dtype=np.int64)

    for end in range(1, N + 1):
        i = end - 1
        best_val = best[i] + log_stay + scores[K, i]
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

    empty_f = np.empty(1, dtype=np.float64)
    empty_i = np.empty(1, dtype=np.int64)
    return _traceback_matrix(back, empty_i, best, empty_f, False, lengths, scores, alphas)


@numba.njit(cache=True, nogil=True)
def _viterbi_dp_grouped(
    scores: np.ndarray,
    alphas: np.ndarray,
    lengths: np.ndarray,
    unique_lengths: np.ndarray,
    group_best_val: np.ndarray,
    group_best_motif: np.ndarray,
    log_stay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Length-grouped single-state semi-Markov Viterbi DP kernel."""
    N = scores.shape[1]
    K = alphas.shape[0]
    best = np.empty(N + 1, dtype=np.float64)
    back = np.empty(N + 1, dtype=np.int64)
    _dp_single_grouped(
        scores[K], unique_lengths, group_best_val, group_best_motif, log_stay, best, back
    )
    empty_f = np.empty(1, dtype=np.float64)
    empty_i = np.empty(1, dtype=np.int64)
    return _traceback_matrix(back, empty_i, best, empty_f, False, lengths, scores, alphas)


@numba.njit(cache=True, nogil=True)
def _viterbi_dp_two_state(
    scores: np.ndarray,
    alphas: np.ndarray,
    lengths: np.ndarray,
    log_trans_active: np.ndarray,
    log_qq: float,
    log_qa: float,
    log_aq: float,
    log_aa: float,
    log_init_q: float,
    log_init_a: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Ungrouped two-state background semi-Markov Viterbi DP kernel."""
    K = lengths.shape[0]
    N = scores.shape[1]

    best_q = np.empty(N + 1, dtype=np.float64)
    best_a = np.empty(N + 1, dtype=np.float64)
    best_q[0] = log_init_q
    best_a[0] = log_init_a
    back_q = np.zeros(N + 1, dtype=np.int64)
    back_a = np.full(N + 1, -2, dtype=np.int64)

    for end in range(1, N + 1):
        i = end - 1
        q_from_q = best_q[i] + log_qq
        q_from_a = best_a[i] + log_aq
        if q_from_a > q_from_q:
            best_q[end] = q_from_a + scores[K, i]
            back_q[end] = 1
        else:
            best_q[end] = q_from_q + scores[K, i]
            back_q[end] = 0

        a_from_q = best_q[i] + log_qa + scores[K + 1, i]
        a_from_a = best_a[i] + log_aa + scores[K + 1, i]
        if a_from_a >= a_from_q:
            best_val = a_from_a
            best_prev = -1
        else:
            best_val = a_from_q
            best_prev = -2

        for m in range(K):
            start_m = end - lengths[m]
            if start_m >= 0:
                c = best_a[start_m] + log_trans_active[m] + scores[m, start_m]
                if c > best_val:
                    best_val = c
                    best_prev = m

        best_a[end] = best_val
        back_a[end] = best_prev

    return _traceback_matrix(back_a, back_q, best_a, best_q, True, lengths, scores, alphas)


@numba.njit(cache=True, nogil=True)
def _viterbi_dp_two_state_grouped(
    scores: np.ndarray,
    alphas: np.ndarray,
    lengths: np.ndarray,
    unique_lengths: np.ndarray,
    group_best_val: np.ndarray,
    group_best_motif: np.ndarray,
    log_qq: float,
    log_qa: float,
    log_aq: float,
    log_aa: float,
    log_init_q: float,
    log_init_a: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Length-grouped two-state background semi-Markov Viterbi DP kernel."""
    N = scores.shape[1]
    K = alphas.shape[0]
    best_q = np.empty(N + 1, dtype=np.float64)
    best_a = np.empty(N + 1, dtype=np.float64)
    back_q = np.empty(N + 1, dtype=np.int64)
    back_a = np.empty(N + 1, dtype=np.int64)
    _dp_two_state_grouped(
        scores[K],
        scores[K + 1],
        unique_lengths,
        group_best_val,
        group_best_motif,
        log_qq,
        log_qa,
        log_aq,
        log_aa,
        log_init_q,
        log_init_a,
        best_q,
        best_a,
        back_q,
        back_a,
    )
    return _traceback_matrix(back_a, back_q, best_a, best_q, True, lengths, scores, alphas)
