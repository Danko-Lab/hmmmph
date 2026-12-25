"""Compiled semi-Markov Forward–Backward posterior inference kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np

VALID_DECODE_MODES = ("viterbi", "posterior")
VALID_POSTERIOR_MODES = ("occupancy", "segment")
_MEA_OCC_LOG_WEIGHT = 0.05


@dataclass(frozen=True)
class ForwardBackwardResult:
    """Exact semi-Markov Forward–Backward tables and per-position posteriors.

    Attributes
    ----------
    log_z:
        Log partition function ``log sum_y exp(score(y))`` over all valid
        non-overlapping segmentations of ``[0, N)``.
    alpha_a:
        Forward active-state log-probabilities, shape ``(N + 1,)``.
    beta_a:
        Backward active-state log-probabilities, shape ``(N + 1,)``.
    alpha_q:
        Forward quiet-state log-probabilities for two-state background,
        shape ``(N + 1,)``, or ``None`` for single-state background.
    beta_q:
        Backward quiet-state log-probabilities for two-state background,
        shape ``(N + 1,)``, or ``None`` for single-state background.
    bg_quiet_posterior:
        Per-position ``P(bg_quiet at t | X, S)``, shape ``(N,)``, or ``None``
        for single-state background.
    bg_active_posterior:
        Per-position ``P(bg_active at t | X, S)``, shape ``(N,)``.
    any_motif_posterior:
        Per-position ``P(any motif covers t | X, S) = 1 - P(bg at t)``,
        shape ``(N,)``.
    """

    log_z: float
    alpha_a: np.ndarray
    beta_a: np.ndarray
    alpha_q: np.ndarray | None
    beta_q: np.ndarray | None
    bg_quiet_posterior: np.ndarray | None
    bg_active_posterior: np.ndarray
    any_motif_posterior: np.ndarray


@numba.njit(cache=True, nogil=True, inline="always")
def _logaddexp(a: float, b: float) -> float:
    """Numerically stable ``log(exp(a) + exp(b))`` handling ``-inf`` safely."""
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    if a >= b:
        d = b - a
        if d < -37.0:
            return a
        return a + math.log1p(math.exp(d))
    d = a - b
    if d < -37.0:
        return b
    return b + math.log1p(math.exp(d))


@numba.njit(cache=True, nogil=True, inline="always")
def _exp_prob(log_p: float) -> float:
    """Exponentiate a log-probability safely, clamping rounding noise to ``[0, 1]``."""
    if log_p >= 0.0:
        return 1.0
    if log_p <= -745.0:
        return 0.0
    p = math.exp(log_p)
    if p > 1.0:
        return 1.0
    if p < 0.0:
        return 0.0
    return p


@numba.njit(cache=True, nogil=True)
def _precompute_group_lse(
    scores: np.ndarray,
    log_trans: np.ndarray,
    lengths: np.ndarray,
    group_idx_by_motif: np.ndarray,
    n_groups: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``group_lse`` plus ``(has_lse_start, has_lse_end)`` sparsity masks."""
    K = group_idx_by_motif.shape[0]
    N = scores.shape[1]
    group_lse = np.full((n_groups, N), -np.inf, dtype=np.float64)
    has_lse_start = np.zeros(N, dtype=np.uint8)
    has_lse_end = np.zeros(N + 1, dtype=np.uint8)

    for m in range(K):
        g = group_idx_by_motif[m]
        L = lengths[m]
        lt_m = log_trans[m]
        n_valid = N - L + 1
        for start in range(n_valid):
            s = scores[m, start]
            if s > -np.inf:
                cand = s + lt_m
                group_lse[g, start] = _logaddexp(group_lse[g, start], cand)
                has_lse_start[start] = 1
                has_lse_end[start + L] = 1

    return group_lse, has_lse_start, has_lse_end


@numba.njit(cache=True, nogil=True)
def _fb_single_grouped(
    bg_active: np.ndarray,
    unique_lengths: np.ndarray,
    group_lse: np.ndarray,
    has_lse_start: np.ndarray,
    has_lse_end: np.ndarray,
    log_stay: float,
    alpha_a: np.ndarray,
    beta_a: np.ndarray,
    bg_active_post: np.ndarray,
    any_motif_post: np.ndarray,
) -> float:
    """In-place single-state semi-Markov Forward–Backward over length-grouped ``group_lse``."""
    G = unique_lengths.shape[0]
    N = bg_active.shape[0]

    alpha_a[0] = 0.0
    for end in range(1, N + 1):
        i = end - 1
        acc = alpha_a[i] + log_stay + bg_active[i]
        if has_lse_end[end] != 0:
            for g in range(G):
                start_g = end - unique_lengths[g]
                if start_g >= 0:
                    gl = group_lse[g, start_g]
                    if gl > -np.inf:
                        acc = _logaddexp(acc, alpha_a[start_g] + gl)
        alpha_a[end] = acc

    log_z = alpha_a[N]

    beta_a[N] = 0.0
    for t in range(N - 1, -1, -1):
        acc = log_stay + bg_active[t] + beta_a[t + 1]
        if has_lse_start[t] != 0:
            for g in range(G):
                end_g = t + unique_lengths[g]
                if end_g <= N:
                    gl = group_lse[g, t]
                    if gl > -np.inf:
                        acc = _logaddexp(acc, gl + beta_a[end_g])
        beta_a[t] = acc

    for t in range(N):
        p_bg = _exp_prob(alpha_a[t] + log_stay + bg_active[t] + beta_a[t + 1] - log_z)
        bg_active_post[t] = p_bg
        occ = 1.0 - p_bg
        any_motif_post[t] = occ if occ > 0.0 else 0.0

    return log_z


@numba.njit(cache=True, nogil=True)
def _fb_two_state_grouped(
    bg_quiet: np.ndarray,
    bg_active: np.ndarray,
    unique_lengths: np.ndarray,
    group_lse: np.ndarray,
    has_lse_start: np.ndarray,
    has_lse_end: np.ndarray,
    log_qq: float,
    log_qa: float,
    log_aq: float,
    log_aa: float,
    log_init_q: float,
    log_init_a: float,
    alpha_q: np.ndarray,
    alpha_a: np.ndarray,
    beta_q: np.ndarray,
    beta_a: np.ndarray,
    bg_quiet_post: np.ndarray,
    bg_active_post: np.ndarray,
    any_motif_post: np.ndarray,
) -> float:
    """In-place two-state semi-Markov Forward–Backward over length-grouped ``group_lse``."""
    G = unique_lengths.shape[0]
    N = bg_active.shape[0]

    alpha_q[0] = log_init_q
    alpha_a[0] = log_init_a
    for end in range(1, N + 1):
        i = end - 1
        alpha_q[end] = _logaddexp(alpha_q[i] + log_qq, alpha_a[i] + log_aq) + bg_quiet[i]
        acc = _logaddexp(alpha_q[i] + log_qa, alpha_a[i] + log_aa) + bg_active[i]
        if has_lse_end[end] != 0:
            for g in range(G):
                start_g = end - unique_lengths[g]
                if start_g >= 0:
                    gl = group_lse[g, start_g]
                    if gl > -np.inf:
                        acc = _logaddexp(acc, alpha_a[start_g] + gl)
        alpha_a[end] = acc

    log_z = _logaddexp(alpha_q[N], alpha_a[N])

    beta_q[N] = 0.0
    beta_a[N] = 0.0
    for t in range(N - 1, -1, -1):
        q_step = bg_quiet[t] + beta_q[t + 1]
        a_step = bg_active[t] + beta_a[t + 1]
        beta_q[t] = _logaddexp(log_qq + q_step, log_qa + a_step)
        acc = _logaddexp(log_aq + q_step, log_aa + a_step)
        if has_lse_start[t] != 0:
            for g in range(G):
                end_g = t + unique_lengths[g]
                if end_g <= N:
                    gl = group_lse[g, t]
                    if gl > -np.inf:
                        acc = _logaddexp(acc, gl + beta_a[end_g])
        beta_a[t] = acc

    for t in range(N):
        p_q = _exp_prob(alpha_q[t + 1] + beta_q[t + 1] - log_z)
        p_a = _exp_prob(
            _logaddexp(alpha_q[t] + log_qa, alpha_a[t] + log_aa)
            + bg_active[t]
            + beta_a[t + 1]
            - log_z
        )
        bg_quiet_post[t] = p_q
        bg_active_post[t] = p_a
        occ = 1.0 - p_q - p_a
        any_motif_post[t] = occ if occ > 0.0 else 0.0

    return log_z


@numba.njit(cache=True, nogil=True)
def _score_hits_posteriors(
    tb_starts: np.ndarray,
    tb_ends: np.ndarray,
    tb_mot: np.ndarray,
    tb_score: np.ndarray,
    n_found: int,
    log_trans_eff: np.ndarray,
    alpha_a: np.ndarray,
    beta_a: np.ndarray,
    log_z: float,
    any_motif_post: np.ndarray,
    tb_post: np.ndarray,
    tb_occ: np.ndarray,
) -> None:
    """Compute exact hit posterior probability and mean span motif occupancy for each hit."""
    for k in range(n_found):
        s = tb_starts[k]
        e = tb_ends[k]
        m = tb_mot[k]
        p_hit = _exp_prob(alpha_a[s] + log_trans_eff[m] + tb_score[k] + beta_a[e] - log_z)
        occ_sum = 0.0
        for t in range(s, e):
            occ_sum += any_motif_post[t]
        occ_mean = occ_sum / float(e - s)
        if occ_mean < p_hit:
            occ_mean = p_hit
        if occ_mean > 1.0:
            occ_mean = 1.0
        tb_post[k] = p_hit
        tb_occ[k] = occ_mean


@numba.njit(cache=True, nogil=True)
def _segment_posteriors_matrix(
    scores: np.ndarray,
    lengths: np.ndarray,
    log_trans_eff: np.ndarray,
    alpha_a: np.ndarray,
    beta_a: np.ndarray,
    log_z: float,
) -> np.ndarray:
    """Compute the full ``(K, N)`` matrix of exact segment posteriors ``P(m at [s, s+L_m))``."""
    K = lengths.shape[0]
    N = scores.shape[1]
    out = np.zeros((K, N), dtype=np.float64)
    for m in range(K):
        L = lengths[m]
        lt_m = log_trans_eff[m]
        n_valid = N - L + 1
        for s in range(n_valid):
            sc = scores[m, s]
            if sc > -np.inf:
                out[m, s] = _exp_prob(alpha_a[s] + lt_m + sc + beta_a[s + L] - log_z)
    return out


@numba.njit(cache=True, nogil=True)
def _mea_segment_dp_dense(
    seg_post: np.ndarray,
    lengths: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact semi-Markov segment-MEA DP maximizing ``sum(P(m, s) - threshold)``."""
    K, N = seg_post.shape
    dp = np.zeros(N + 1, dtype=np.float64)
    back_m = np.full(N + 1, -1, dtype=np.int64)
    back_s = np.full(N + 1, -1, dtype=np.int64)

    for end in range(1, N + 1):
        best = dp[end - 1]
        bm = -1
        bs = -1
        for m in range(K):
            L = lengths[m]
            s = end - L
            if s >= 0:
                p = seg_post[m, s]
                if p > threshold:
                    cand = dp[s] + (p - threshold)
                    if cand > best:
                        best = cand
                        bm = m
                        bs = s
        dp[end] = best
        back_m[end] = bm
        back_s[end] = bs

    st = np.empty(N, dtype=np.int64)
    en = np.empty(N, dtype=np.int64)
    mo = np.empty(N, dtype=np.int64)
    cnt = 0
    pos = N
    while pos > 0:
        m = back_m[pos]
        if m >= 0:
            s = back_s[pos]
            st[cnt] = s
            en[cnt] = pos
            mo[cnt] = m
            cnt += 1
            pos = s
        else:
            pos -= 1

    # Reverse in place so hits are sorted by ascending genomic start
    half = cnt >> 1
    for i in range(half):
        j = cnt - 1 - i
        st[i], st[j] = st[j], st[i]
        en[i], en[j] = en[j], en[i]
        mo[i], mo[j] = mo[j], mo[i]
    return st[:cnt], en[:cnt], mo[:cnt], cnt


@numba.njit(cache=True, nogil=True)
def _mea_occupancy_dp_dense(
    seg_post: np.ndarray,
    any_occ: np.ndarray,
    lengths: np.ndarray,
    threshold: float,
    min_seg_prob: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact occupancy-guided semi-Markov MEA DP rescuing split-mass occupied spans."""
    K, N = seg_post.shape
    cs_occ = np.zeros(N + 1, dtype=np.float64)
    for t in range(N):
        cs_occ[t + 1] = cs_occ[t] + (any_occ[t] - threshold)

    dp = np.zeros(N + 1, dtype=np.float64)
    back_m = np.full(N + 1, -1, dtype=np.int64)
    back_s = np.full(N + 1, -1, dtype=np.int64)

    for end in range(1, N + 1):
        best = dp[end - 1]
        bm = -1
        bs = -1
        for m in range(K):
            L = lengths[m]
            s = end - L
            if s >= 0:
                p = seg_post[m, s]
                if p >= min_seg_prob:
                    gain = (cs_occ[end] - cs_occ[s]) + _MEA_OCC_LOG_WEIGHT * math.log(p + 1e-12)
                    if gain > 0.0:
                        cand = dp[s] + gain
                        if cand > best:
                            best = cand
                            bm = m
                            bs = s
        dp[end] = best
        back_m[end] = bm
        back_s[end] = bs

    st = np.empty(N, dtype=np.int64)
    en = np.empty(N, dtype=np.int64)
    mo = np.empty(N, dtype=np.int64)
    cnt = 0
    pos = N
    while pos > 0:
        m = back_m[pos]
        if m >= 0:
            s = back_s[pos]
            st[cnt] = s
            en[cnt] = pos
            mo[cnt] = m
            cnt += 1
            pos = s
        else:
            pos -= 1

    half = cnt >> 1
    for i in range(half):
        j = cnt - 1 - i
        st[i], st[j] = st[j], st[i]
        en[i], en[j] = en[j], en[i]
        mo[i], mo[j] = mo[j], mo[i]
    return st[:cnt], en[:cnt], mo[:cnt], cnt


@numba.njit(cache=True, nogil=True)
def _mea_dp_sparse_into(
    N: int,
    cand_starts: np.ndarray,
    cand_ends: np.ndarray,
    cand_mot: np.ndarray,
    cand_post: np.ndarray,
    cand_alpha: np.ndarray,
    cand_score: np.ndarray,
    n_cand: int,
    any_occ: np.ndarray,
    use_occupancy: bool,
    threshold: float,
    min_seg_prob: float,
    tb_starts: np.ndarray,
    tb_ends: np.ndarray,
    tb_mot: np.ndarray,
    tb_alpha: np.ndarray,
    tb_score: np.ndarray,
    tb_post: np.ndarray,
    tb_occ: np.ndarray,
) -> int:
    """Sparse O(N + n_cand) exact semi-Markov MEA DP matching the dense kernels identically.

    Expects candidates to be grouped in ascending ``cand_mot`` order (or arbitrary order;
    per-end candidates are tie-broken by smaller ``cand_mot``).
    """
    if n_cand == 0 or N == 0:
        return 0

    # Build CSR buckets indexed by candidate end position in [1..N]
    end_counts = np.zeros(N + 1, dtype=np.int64)
    for idx in range(n_cand):
        end_counts[cand_ends[idx]] += 1

    end_offsets = np.empty(N + 2, dtype=np.int64)
    acc = 0
    for e in range(N + 1):
        end_offsets[e] = acc
        acc += end_counts[e]
    end_offsets[N + 1] = acc

    write_pos = end_offsets[: N + 1].copy()
    csr_idx = np.empty(n_cand, dtype=np.int64)
    for idx in range(n_cand):
        e = cand_ends[idx]
        p = write_pos[e]
        csr_idx[p] = idx
        write_pos[e] = p + 1

    cs_occ = np.zeros(N + 1, dtype=np.float64)
    if use_occupancy:
        for t in range(N):
            cs_occ[t + 1] = cs_occ[t] + (any_occ[t] - threshold)

    dp = np.zeros(N + 1, dtype=np.float64)
    back_cand = np.full(N + 1, -1, dtype=np.int64)

    for end in range(1, N + 1):
        best = dp[end - 1]
        best_c = -1
        best_m = -1
        lo = end_offsets[end]
        hi = end_offsets[end + 1]
        for p_idx in range(lo, hi):
            c_i = csr_idx[p_idx]
            p_val = cand_post[c_i]
            s = cand_starts[c_i]
            m = cand_mot[c_i]
            if use_occupancy:
                if p_val < min_seg_prob:
                    continue
                gain = (cs_occ[end] - cs_occ[s]) + _MEA_OCC_LOG_WEIGHT * math.log(p_val + 1e-12)
                if gain <= 0.0:
                    continue
            else:
                if p_val <= threshold:
                    continue
                gain = p_val - threshold
            cand_val = dp[s] + gain
            if cand_val > best or (cand_val == best and best_c >= 0 and m < best_m):
                best = cand_val
                best_c = c_i
                best_m = m
        dp[end] = best
        back_cand[end] = best_c

    cnt = 0
    pos = N
    while pos > 0:
        c_i = back_cand[pos]
        if c_i >= 0:
            s = cand_starts[c_i]
            e = cand_ends[c_i]
            p_hit = cand_post[c_i]
            occ_sum = 0.0
            for t in range(s, e):
                occ_sum += any_occ[t]
            occ_mean = occ_sum / float(e - s)
            if occ_mean < p_hit:
                occ_mean = p_hit
            if occ_mean > 1.0:
                occ_mean = 1.0
            tb_starts[cnt] = s
            tb_ends[cnt] = e
            tb_mot[cnt] = cand_mot[c_i]
            tb_alpha[cnt] = cand_alpha[c_i]
            tb_score[cnt] = cand_score[c_i]
            tb_post[cnt] = p_hit
            tb_occ[cnt] = occ_mean
            cnt += 1
            pos = s
        else:
            pos -= 1

    # Reverse in place into ascending genomic order
    half = cnt >> 1
    for i in range(half):
        j = cnt - 1 - i
        tb_starts[i], tb_starts[j] = tb_starts[j], tb_starts[i]
        tb_ends[i], tb_ends[j] = tb_ends[j], tb_ends[i]
        tb_mot[i], tb_mot[j] = tb_mot[j], tb_mot[i]
        tb_alpha[i], tb_alpha[j] = tb_alpha[j], tb_alpha[i]
        tb_score[i], tb_score[j] = tb_score[j], tb_score[i]
        tb_post[i], tb_post[j] = tb_post[j], tb_post[i]
        tb_occ[i], tb_occ[j] = tb_occ[j], tb_occ[i]

    return cnt
