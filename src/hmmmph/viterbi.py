"""
Annotate attribution maps with motifs using Viterbi dynamic programming
over the emission model.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from dataclasses import replace as _dc_replace
from typing import Callable

import numpy as np

from hmmmph.emission import _LOG2PI, _log_norm_cdf
from hmmmph.types import (
    Annotation,
    AttributionBatch,
    AttributionMap,
    Motif,
    unpack_bases_2bit_1d,
)


@contextlib.contextmanager
def _single_thread_blas():
    """Pin OpenBLAS / MKL thread pools to 1 while outer worker threads run SGEMM."""
    try:
        threadpoolctl = importlib.import_module("threadpoolctl")
        with threadpoolctl.threadpool_limits(limits=1):
            yield
        return
    except ImportError:
        pass

    restorers: list[tuple[Callable[[int], None], int]] = []
    seen_libs: set[str] = set()
    try:
        with open("/proc/self/maps", "r") as fh:
            for line in fh:
                if ".so" not in line:
                    continue
                low = line.lower()
                if "openblas" not in low and "mkl_rt" not in low:
                    continue
                path = line.strip().split()[-1]
                if path in seen_libs:
                    continue
                seen_libs.add(path)
                try:
                    lib = ctypes.CDLL(path)
                except OSError:
                    continue
                for get_sym, set_sym in (
                    ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
                    ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
                    ("openblas_get_num_threads", "openblas_set_num_threads"),
                    ("MKL_Get_Max_Threads", "MKL_Set_Num_Threads"),
                ):
                    getter = getattr(lib, get_sym, None)
                    setter = getattr(lib, set_sym, None)
                    if getter is not None and setter is not None:
                        getter.restype = ctypes.c_int
                        setter.argtypes = [ctypes.c_int]
                        prev = int(getter())
                        if prev > 1:
                            setter(1)
                            restorers.append((setter, prev))
                        break
    except OSError:
        pass

    try:
        yield
    finally:
        for setter, prev in restorers:
            try:
                setter(prev)
            except Exception:
                pass


try:
    import numba

    _njit = numba.njit(cache=True, nogil=True)
    _USE_NUMBA = True
except ImportError:

    def _njit(fn):  # no-op decorator when numba is not installed
        return fn

    _USE_NUMBA = False


@dataclass(frozen=True)
class ViterbiDecoderParams:
    """Precomputed transition and motif-length parameters for Viterbi decoding."""

    lengths: np.ndarray
    log_trans: np.ndarray
    log_stay: float
    unique_lengths: np.ndarray
    group_idx_by_motif: np.ndarray


def make_decoder_params(
    motifs: list[Motif],
    trans_motif: float | np.ndarray,
) -> ViterbiDecoderParams:
    """Precompute decoder parameters shared across sequences.

    This is useful when decoding many attribution maps against the same motif
    collection and transition probabilities. It avoids rebuilding motif lengths,
    transition logs, and length-group indexes for every sequence.
    """
    K = len(motifs)
    lengths = np.array([m.length for m in motifs], dtype=np.int64)
    trans_arr = np.broadcast_to(np.asarray(trans_motif, dtype=np.float64), (K,))
    if trans_arr.sum() >= 1.0:
        raise ValueError(
            f"sum(trans_motif) = {trans_arr.sum():.4g} must be < 1; "
            "reduce per-motif transition probabilities"
        )

    unique_lengths, group_idx_by_motif = np.unique(lengths, return_inverse=True)
    return ViterbiDecoderParams(
        lengths=lengths,
        log_trans=np.log(trans_arr),
        log_stay=float(np.log(1.0 - trans_arr.sum())),
        unique_lengths=unique_lengths.astype(np.int64, copy=False),
        group_idx_by_motif=group_idx_by_motif.astype(np.int64, copy=False),
    )


def _precompute_group_best_motif_scalar(
    scores: np.ndarray,
    log_trans: np.ndarray,
    group_idx_by_motif: np.ndarray,
    n_groups: int,
) -> np.ndarray:
    """Return best motif index for each length group and start position.

    Ties are resolved with strict ``>`` updates, preserving the original Viterbi
    behavior where the lowest motif index wins among equal motif candidates.
    """
    K = group_idx_by_motif.shape[0]
    N = scores.shape[1]
    group_best_val = np.full((n_groups, N), -np.inf, dtype=np.float64)
    group_best_motif = np.full((n_groups, N), -1, dtype=np.int64)

    for m in range(K):
        g = group_idx_by_motif[m]
        for start in range(N):
            candidate = scores[m, start] + log_trans[m]
            if candidate > group_best_val[g, start]:
                group_best_val[g, start] = candidate
                group_best_motif[g, start] = m

    return group_best_motif


_precompute_group_best_motif_numba = _njit(_precompute_group_best_motif_scalar)


def _precompute_group_best_motif(
    scores: np.ndarray,
    params: ViterbiDecoderParams,
) -> np.ndarray:
    """Return best motif index for each length group and start position."""
    kernel = (
        _precompute_group_best_motif_numba if _USE_NUMBA else _precompute_group_best_motif_scalar
    )
    return kernel(
        scores,
        params.log_trans,
        params.group_idx_by_motif,
        params.unique_lengths.shape[0],
    )


def _length_grouping_is_worthwhile(K: int, n_unique_lengths: int) -> bool:
    """Return whether grouped Viterbi should beat the per-motif numba kernel.

    Grouping pays a precompute cost over all motifs and starts before reducing
    the DP recurrence from K motif checks to ``n_unique_lengths`` checks. Keep
    dispatch conservative so mostly-unique motif catalogs stay on the original
    per-motif numba path.
    """
    return n_unique_lengths * 2 <= K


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


def _viterbi_dp_grouped_scalar(
    scores: np.ndarray,
    alphas: np.ndarray,
    lengths: np.ndarray,
    unique_lengths: np.ndarray,
    group_best_motif: np.ndarray,
    log_trans: np.ndarray,
    log_stay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Length-grouped Viterbi DP kernel.

    Motifs of the same length share the same ``best[end - L]`` term. The best
    motif per length and start position is precomputed in ``group_best_motif``,
    so the DP scans unique lengths instead of every motif.
    """
    G = unique_lengths.shape[0]
    N = scores.shape[1]
    K = alphas.shape[0]
    NEG_INF = -np.inf

    best = np.full(N + 1, NEG_INF)
    best[0] = 0.0
    back = np.full(N + 1, -2, dtype=np.int64)

    for end in range(1, N + 1):
        i = end - 1
        best_val = best[end - 1] + log_stay + scores[K, i]
        best_prev = -1

        for g in range(G):
            start_g = end - unique_lengths[g]
            if start_g >= 0:
                m = group_best_motif[g, start_g]
                if m >= 0:
                    c = best[start_g] + log_trans[m] + scores[m, start_g]
                    if c > best_val or (best_prev >= 0 and c == best_val and m < best_prev):
                        best_val = c
                        best_prev = m

        best[end] = best_val
        back[end] = best_prev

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


_viterbi_dp_grouped = _njit(_viterbi_dp_grouped_scalar)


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
                best_prev = int(np.argmax(masked))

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


VALID_BACKGROUND_MODELS = ("single", "two_state")


def _viterbi_dp_two_state_scalar(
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
    """Two-state background (``bg_quiet`` + sticky ``bg_active``) semi-Markov Viterbi DP.

    ``scores`` has shape ``(K + 2, N)`` where row ``K`` is ``bg_quiet`` and row
    ``K + 1`` is ``bg_active``. Motif states enter from and exit to ``bg_active``.
    """
    K = lengths.shape[0]
    N = scores.shape[1]
    NEG_INF = -np.inf

    best_q = np.full(N + 1, NEG_INF)
    best_a = np.full(N + 1, NEG_INF)
    best_q[0] = log_init_q
    best_a[0] = log_init_a

    back_q = np.zeros(N + 1, dtype=np.int64)  # 0 = from quiet, 1 = from active
    back_a = np.full(N + 1, -2, dtype=np.int64)  # -2 = from quiet, -1 = from active, >=0 = motif

    for end in range(1, N + 1):
        i = end - 1

        # Quiet background at position i
        q_from_q = best_q[end - 1] + log_qq
        q_from_a = best_a[end - 1] + log_aq
        if q_from_a > q_from_q:
            best_q[end] = q_from_a + scores[K, i]
            back_q[end] = 1
        else:
            best_q[end] = q_from_q + scores[K, i]
            back_q[end] = 0

        # Active background or motif ending at prefix `end`
        a_from_q = best_q[end - 1] + log_qa + scores[K + 1, i]
        a_from_a = best_a[end - 1] + log_aa + scores[K + 1, i]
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

    ann_starts = np.empty(N, dtype=np.int64)
    ann_ends = np.empty(N, dtype=np.int64)
    ann_mot_idx = np.empty(N, dtype=np.int64)
    ann_alphas = np.empty(N, dtype=np.float64)
    ann_log_scores = np.empty(N, dtype=np.float64)
    n_found = 0

    idx = N
    state = 1 if best_a[N] > best_q[N] else 0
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


_viterbi_dp_two_state = _njit(_viterbi_dp_two_state_scalar)


def _viterbi_dp_two_state_grouped_scalar(
    scores: np.ndarray,
    alphas: np.ndarray,
    lengths: np.ndarray,
    unique_lengths: np.ndarray,
    group_best_motif: np.ndarray,
    log_trans_active: np.ndarray,
    log_qq: float,
    log_qa: float,
    log_aq: float,
    log_aa: float,
    log_init_q: float,
    log_init_a: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Length-grouped two-state background semi-Markov Viterbi DP."""
    G = unique_lengths.shape[0]
    N = scores.shape[1]
    K = alphas.shape[0]
    NEG_INF = -np.inf

    best_q = np.full(N + 1, NEG_INF)
    best_a = np.full(N + 1, NEG_INF)
    best_q[0] = log_init_q
    best_a[0] = log_init_a

    back_q = np.zeros(N + 1, dtype=np.int64)
    back_a = np.full(N + 1, -2, dtype=np.int64)

    for end in range(1, N + 1):
        i = end - 1

        q_from_q = best_q[end - 1] + log_qq
        q_from_a = best_a[end - 1] + log_aq
        if q_from_a > q_from_q:
            best_q[end] = q_from_a + scores[K, i]
            back_q[end] = 1
        else:
            best_q[end] = q_from_q + scores[K, i]
            back_q[end] = 0

        a_from_q = best_q[end - 1] + log_qa + scores[K + 1, i]
        a_from_a = best_a[end - 1] + log_aa + scores[K + 1, i]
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
                    c = best_a[start_g] + log_trans_active[m] + scores[m, start_g]
                    if c > best_val or (best_prev >= 0 and c == best_val and m < best_prev):
                        best_val = c
                        best_prev = m

        best_a[end] = best_val
        back_a[end] = best_prev

    ann_starts = np.empty(N, dtype=np.int64)
    ann_ends = np.empty(N, dtype=np.int64)
    ann_mot_idx = np.empty(N, dtype=np.int64)
    ann_alphas = np.empty(N, dtype=np.float64)
    ann_log_scores = np.empty(N, dtype=np.float64)
    n_found = 0

    idx = N
    state = 1 if best_a[N] > best_q[N] else 0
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


_viterbi_dp_two_state_grouped = _njit(_viterbi_dp_two_state_grouped_scalar)


def _prep_minibatch_gb_scalar(
    attributions: np.ndarray,
    packed_bases: np.ndarray,
    start_idx: int,
    n_batch: int,
    max_L: int,
    bg_log_freqs: np.ndarray,
    w_hyp_inv_s2: float,
    w_proj_inv_s2: float,
    bg_const_active: float,
    w_hyp_inv_s2_q: float,
    w_proj_inv_s2_q: float,
    bg_const_quiet: float,
    seq_weight: float,
    use_hyp: bool,
    use_proj: bool,
    use_seq: bool,
    two_state_bg: bool,
    base_mb: np.ndarray,
    cs_hyp_mb: np.ndarray,
    cs_proj_mb: np.ndarray,
    bg_quiet_mb: np.ndarray,
    bg_active_mb: np.ndarray,
    X_hyp: np.ndarray,
    X_proj: np.ndarray,
    a_pad: np.ndarray,
    p_pad: np.ndarray,
) -> None:
    """Unpack 2-bit DNA, compute prefix norms & bg tracks, and build im2col for B sequences."""
    N = attributions.shape[2]
    zero_f32 = np.float32(0.0)

    for bi in range(n_batch):
        seq_i = start_idx + bi
        base_row = base_mb[bi]
        unpack_bases_2bit_1d(packed_bases[seq_i], N, base_row)

        cs_h = cs_hyp_mb[bi]
        cs_p = cs_proj_mb[bi]
        bg_a = bg_active_mb[bi]
        bg_q = bg_quiet_mb[bi]
        cs_h[0] = 0.0
        cs_p[0] = 0.0

        seq_attr = attributions[seq_i]
        for i in range(N):
            v0 = np.float32(seq_attr[0, i])
            v1 = np.float32(seq_attr[1, i])
            v2 = np.float32(seq_attr[2, i])
            v3 = np.float32(seq_attr[3, i])
            a_pad[0, i] = v0
            a_pad[1, i] = v1
            a_pad[2, i] = v2
            a_pad[3, i] = v3

            f0 = float(v0)
            f1 = float(v1)
            f2 = float(v2)
            f3 = float(v3)
            h_sq = f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3

            b = base_row[i]
            p_pad[0, i] = zero_f32
            p_pad[1, i] = zero_f32
            p_pad[2, i] = zero_f32
            p_pad[3, i] = zero_f32
            if b == 0:
                ov = f0
                p_pad[0, i] = v0
            elif b == 1:
                ov = f1
                p_pad[1, i] = v1
            elif b == 2:
                ov = f2
                p_pad[2, i] = v2
            else:
                ov = f3
                p_pad[3, i] = v3

            o_sq = ov * ov
            cs_h[i + 1] = cs_h[i] + h_sq
            cs_p[i + 1] = cs_p[i] + o_sq

            seq_bg = seq_weight * bg_log_freqs[b] if use_seq else 0.0
            bg_a[i] = seq_bg + bg_const_active - 0.5 * (w_hyp_inv_s2 * h_sq + w_proj_inv_s2 * o_sq)
            if two_state_bg:
                bg_q[i] = (
                    seq_bg + bg_const_quiet - 0.5 * (w_hyp_inv_s2_q * h_sq + w_proj_inv_s2_q * o_sq)
                )

        col_off = bi * N
        if use_hyp:
            for pos in range(max_L):
                r_base = pos * 4
                for ch in range(4):
                    row = r_base + ch
                    for i in range(N):
                        X_hyp[row, col_off + i] = a_pad[ch, i + pos]
        if use_proj:
            for pos in range(max_L):
                r_base = pos * 4
                for ch in range(4):
                    row = r_base + ch
                    for i in range(N):
                        X_proj[row, col_off + i] = p_pad[ch, i + pos]


_prep_minibatch_gb = _njit(_prep_minibatch_gb_scalar)


def _viterbi_minibatch_gb_scalar(
    ih_all: np.ndarray,
    ip_all: np.ndarray,
    base_mb: np.ndarray,
    cs_hyp_mb: np.ndarray,
    cs_proj_mb: np.ndarray,
    bg_quiet_mb: np.ndarray,
    bg_active_mb: np.ndarray,
    start_idx: int,
    n_batch: int,
    lengths: np.ndarray,
    unique_lengths: np.ndarray,
    group_idx_by_motif: np.ndarray,
    sgemm_motif_order: np.ndarray,
    log_pwms_t: np.ndarray,
    m_valid: np.ndarray,
    m_v_post: np.ndarray,
    m_inv_v_post: np.ndarray,
    m_inv_sqrt_v_post: np.ndarray,
    m_prior_const: np.ndarray,
    m_bg_norm_win: np.ndarray,
    m_mu_inv_tau2: np.ndarray,
    w_hyp_inv_s2: float,
    w_proj_inv_s2: float,
    seq_weight: float,
    use_hyp: bool,
    use_proj: bool,
    use_seq: bool,
    allow_negative_alpha: bool,
    filter_negative_alpha: bool,
    min_alpha: float,
    two_state_bg: bool,
    log_trans_eff: np.ndarray,
    log_stay: float,
    log_qq: float,
    log_qa: float,
    log_aq: float,
    log_aa: float,
    log_init_q: float,
    log_init_a: float,
    group_best_val: np.ndarray,
    group_best_raw: np.ndarray,
    group_best_alpha: np.ndarray,
    group_best_motif: np.ndarray,
    best_q: np.ndarray,
    best_a: np.ndarray,
    back_q: np.ndarray,
    back_a: np.ndarray,
    tb_starts: np.ndarray,
    tb_ends: np.ndarray,
    tb_mot: np.ndarray,
    tb_alpha: np.ndarray,
    tb_score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Consume SGEMM inner products with lazy branch-and-bound log_seq + Viterbi DP."""
    K = lengths.shape[0]
    G = unique_lengths.shape[0]
    N = base_mb.shape[1]
    neg_inf = -np.inf

    cap = max(512, n_batch * 32)
    out_seq = np.empty(cap, dtype=np.int64)
    out_start = np.empty(cap, dtype=np.int64)
    out_end = np.empty(cap, dtype=np.int64)
    out_mot = np.empty(cap, dtype=np.int64)
    out_alpha = np.empty(cap, dtype=np.float64)
    out_score = np.empty(cap, dtype=np.float64)
    n_total_hits = 0

    for bi in range(n_batch):
        seq_i = start_idx + bi
        col_off = bi * N
        base_buf = base_mb[bi]
        cs_hyp = cs_hyp_mb[bi]
        cs_proj = cs_proj_mb[bi]
        bg_quiet = bg_quiet_mb[bi]
        bg_active = bg_active_mb[bi]

        for g in range(G):
            for i in range(N):
                group_best_val[g, i] = neg_inf
                group_best_motif[g, i] = -1

        for row_idx in range(K):
            m = sgemm_motif_order[row_idx]
            if m_valid[m] == 0:
                continue
            L = lengths[m]
            n_valid = N - L + 1
            g = group_idx_by_motif[m]
            vp = m_v_post[m]
            inv_vp = m_inv_v_post[m]
            inv_svp = m_inv_sqrt_v_post[m]
            p_const = m_prior_const[m]
            bg_nw = m_bg_norm_win[m]
            mu_it2 = m_mu_inv_tau2[m]
            lt_m = log_trans_eff[m]

            for start in range(n_valid):
                c_pos = col_off + start
                ih = float(ih_all[row_idx, c_pos]) if use_hyp else 0.0
                ip = float(ip_all[row_idx, c_pos]) if use_proj else 0.0
                if not allow_negative_alpha:
                    if (use_hyp and ih <= 0.0) or (use_proj and ip <= 0.0):
                        continue
                s_prec = w_hyp_inv_s2 * ih + w_proj_inv_s2 * ip
                alpha_map = vp * (s_prec + mu_it2)
                if not allow_negative_alpha and alpha_map <= 0.0:
                    continue
                if min_alpha > 0.0 and alpha_map < min_alpha:
                    continue

                sq_hyp_win = cs_hyp[start + L] - cs_hyp[start]
                sq_proj_win = cs_proj[start + L] - cs_proj[start]
                bg_attr_win = bg_nw - 0.5 * (
                    w_hyp_inv_s2 * sq_hyp_win + w_proj_inv_s2 * sq_proj_win
                )
                llr_attr = (
                    p_const
                    + 0.5 * alpha_map * alpha_map * inv_vp
                    + _log_norm_cdf(alpha_map * inv_svp)
                )
                attr_score = bg_attr_win + llr_attr
                upper_cand = attr_score + lt_m
                # Exact branch-and-bound: log_pwms <= 0 so seq_weight * ls <= 0
                if upper_cand <= group_best_val[g, start]:
                    continue

                if use_seq:
                    ls = 0.0
                    for pos in range(L):
                        ls += log_pwms_t[m, pos, base_buf[start + pos]]
                    raw_score = attr_score + seq_weight * ls
                else:
                    raw_score = attr_score

                cand = raw_score + lt_m
                if cand > group_best_val[g, start]:
                    group_best_val[g, start] = cand
                    group_best_raw[g, start] = raw_score
                    group_best_alpha[g, start] = alpha_map
                    group_best_motif[g, start] = m

        # Semi-Markov Viterbi DP over G unique lengths (no indirect motif score reads!)
        n_found = 0
        if two_state_bg:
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

            idx = N
            state = 1 if best_a[N] > best_q[N] else 0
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
        else:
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

            idx = N
            while idx > 0:
                prev = back_a[idx]
                if prev == -1:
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

        # Append in ascending start order (reverse traceback)
        if n_total_hits + n_found > cap:
            new_cap = max(cap * 2, n_total_hits + n_found)
            n_seq = np.empty(new_cap, dtype=np.int64)
            n_st = np.empty(new_cap, dtype=np.int64)
            n_en = np.empty(new_cap, dtype=np.int64)
            n_mo = np.empty(new_cap, dtype=np.int64)
            n_al = np.empty(new_cap, dtype=np.float64)
            n_sc = np.empty(new_cap, dtype=np.float64)
            n_seq[:n_total_hits] = out_seq[:n_total_hits]
            n_st[:n_total_hits] = out_start[:n_total_hits]
            n_en[:n_total_hits] = out_end[:n_total_hits]
            n_mo[:n_total_hits] = out_mot[:n_total_hits]
            n_al[:n_total_hits] = out_alpha[:n_total_hits]
            n_sc[:n_total_hits] = out_score[:n_total_hits]
            out_seq, out_start, out_end, out_mot, out_alpha, out_score = (
                n_seq,
                n_st,
                n_en,
                n_mo,
                n_al,
                n_sc,
            )
            cap = new_cap

        for k in range(n_found - 1, -1, -1):
            out_seq[n_total_hits] = seq_i
            out_start[n_total_hits] = tb_starts[k]
            out_end[n_total_hits] = tb_ends[k]
            out_mot[n_total_hits] = tb_mot[k]
            out_alpha[n_total_hits] = tb_alpha[k]
            out_score[n_total_hits] = tb_score[k]
            n_total_hits += 1

    return out_seq, out_start, out_end, out_mot, out_alpha, out_score, n_total_hits


_viterbi_minibatch_gb = _njit(_viterbi_minibatch_gb_scalar)


def _two_state_log_transitions(
    log_trans: np.ndarray,
    log_stay: float,
    expected_quiet_len: float,
    expected_active_len: float,
) -> tuple[np.ndarray, float, float, float, float, float, float]:
    """Compute valid log transitions for the 2-state background Markov chain."""
    if expected_quiet_len <= 1.0:
        raise ValueError(f"expected_quiet_len must be > 1; got {expected_quiet_len}")
    if expected_active_len <= 1.0:
        raise ValueError(f"expected_active_len must be > 1; got {expected_active_len}")

    p_qa = min(0.5, 1.0 / float(expected_quiet_len))
    p_qq = 1.0 - p_qa
    p_aq = min(0.5, 1.0 / float(expected_active_len))
    active_mass = 1.0 - p_aq

    log_active_mass = float(np.log(active_mass))
    log_trans_active = log_trans + log_active_mass
    log_aa = log_stay + log_active_mass

    pi_stat_a = p_qa / (p_qa + p_aq)
    log_init_q = float(np.log(1.0 - pi_stat_a))
    log_init_a = float(np.log(pi_stat_a))
    return (
        log_trans_active,
        float(np.log(p_qq)),
        float(np.log(p_qa)),
        float(np.log(p_aq)),
        float(log_aa),
        log_init_q,
        log_init_a,
    )


class ViterbiDecoder:
    """Reusable Viterbi decoder for a fixed motif set and transition model."""

    def __init__(
        self,
        motifs: list[Motif],
        trans_motif: float | np.ndarray,
        *,
        bg_freqs: np.ndarray | None = None,
        pwm_pseudocount: float = 1.0,
        seq_weight_cap_len: float | None = None,
        background_model: str = "single",
        expected_quiet_len: float = 200.0,
        expected_active_len: float = 150.0,
        length_neutral_transitions: bool = False,
        transition_ref_len: float = 8.0,
    ):
        if background_model not in VALID_BACKGROUND_MODELS:
            raise ValueError(
                f"background_model must be one of {VALID_BACKGROUND_MODELS}; "
                f"got {background_model!r}"
            )
        from hmmmph.emission import _normalize_cap_len, make_emission_params

        self.motifs = motifs
        self.background_model = background_model
        self.expected_quiet_len = float(expected_quiet_len)
        self.expected_active_len = float(expected_active_len)
        self.length_neutral_transitions = bool(length_neutral_transitions)
        self.transition_ref_len = float(transition_ref_len)
        self.seq_weight_cap_len = _normalize_cap_len(seq_weight_cap_len)

        self.params = make_decoder_params(motifs, trans_motif)
        two_state_trans = _two_state_log_transitions(
            self.params.log_trans,
            self.params.log_stay,
            self.expected_quiet_len,
            self.expected_active_len,
        )
        if self.length_neutral_transitions and len(motifs) > 0:
            delta_len = self.params.lengths.astype(np.float64) - self.transition_ref_len
            self.params = _dc_replace(
                self.params,
                log_trans=self.params.log_trans + delta_len * self.params.log_stay,
            )
            lta, lqq, lqa, laq, laa, liq, lia = two_state_trans
            two_state_trans = (lta + delta_len * laa, lqq, lqa, laq, laa, liq, lia)
        self._two_state_trans = two_state_trans
        self._motif_names = [m.name for m in motifs]
        self._motif_strands = [m.strand for m in motifs]

        self.emission_params = make_emission_params(
            motifs,
            bg_freqs=bg_freqs,
            pwm_pseudocount=pwm_pseudocount,
            seq_weight_cap_len=self.seq_weight_cap_len,
        )

    def decode(self, scores: np.ndarray, alphas: np.ndarray) -> list[Annotation]:
        """Decode one precomputed score matrix into motif annotations."""
        K = len(self.motifs)
        if K == 0:
            return []

        scores_arr = np.asarray(scores, dtype=np.float64)
        alphas_arr = np.asarray(alphas, dtype=np.float64)

        use_two_state = self.background_model == "two_state" or scores_arr.shape[0] == K + 2
        if use_two_state:
            if scores_arr.shape[0] != K + 2:
                raise ValueError(
                    f"Two-state background decode expects scores shape ({K + 2}, N); "
                    f"got {scores_arr.shape}"
                )
            (
                log_trans_active,
                log_qq,
                log_qa,
                log_aq,
                log_aa,
                log_init_q,
                log_init_a,
            ) = self._two_state_trans
            if _USE_NUMBA and _length_grouping_is_worthwhile(
                K, self.params.unique_lengths.shape[0]
            ):
                group_best_motif = _precompute_group_best_motif_numba(
                    scores_arr,
                    log_trans_active,
                    self.params.group_idx_by_motif,
                    self.params.unique_lengths.shape[0],
                )
                starts, ends, mot_idx, ann_alphas, ann_scores, n = _viterbi_dp_two_state_grouped(
                    scores_arr,
                    alphas_arr,
                    self.params.lengths,
                    self.params.unique_lengths,
                    group_best_motif,
                    log_trans_active,
                    log_qq,
                    log_qa,
                    log_aq,
                    log_aa,
                    log_init_q,
                    log_init_a,
                )
            else:
                _two_kernel = _viterbi_dp_two_state if _USE_NUMBA else _viterbi_dp_two_state_scalar
                starts, ends, mot_idx, ann_alphas, ann_scores, n = _two_kernel(
                    scores_arr,
                    alphas_arr,
                    self.params.lengths,
                    log_trans_active,
                    log_qq,
                    log_qa,
                    log_aq,
                    log_aa,
                    log_init_q,
                    log_init_a,
                )
        elif _USE_NUMBA and _length_grouping_is_worthwhile(K, self.params.unique_lengths.shape[0]):
            group_best_motif = _precompute_group_best_motif(scores_arr, self.params)
            starts, ends, mot_idx, ann_alphas, ann_scores, n = _viterbi_dp_grouped(
                scores_arr,
                alphas_arr,
                self.params.lengths,
                self.params.unique_lengths,
                group_best_motif,
                self.params.log_trans,
                self.params.log_stay,
            )
        else:
            _kernel = _viterbi_dp if _USE_NUMBA else _viterbi_dp_np
            starts, ends, mot_idx, ann_alphas, ann_scores, n = _kernel(
                scores_arr,
                alphas_arr,
                self.params.lengths,
                self.params.log_trans,
                self.params.log_stay,
            )

        # Traceback produces annotations in strictly decreasing start order;
        # reversing yields ascending start order in O(n) without argsort.
        names = self._motif_names
        strands = self._motif_strands
        return [
            Annotation(
                motif_name=names[int(mot_idx[k])],
                start=int(starts[k]),
                end=int(ends[k]),
                alpha=float(ann_alphas[k]),
                log_score=float(ann_scores[k]),
                strand=strands[int(mot_idx[k])],
            )
            for k in range(n - 1, -1, -1)
        ]

    def annotate_batch(
        self,
        batch: AttributionBatch,
        sigma2: float | np.ndarray = 1.0,
        sigma2_bg: float = 1.0,
        bg_freqs: np.ndarray | None = None,
        filter_negative_alpha: bool = True,
        min_alpha: float = 0.0,
        *,
        seq_weight: float = 1.0,
        pwm_pseudocount: float = 1.0,
        seq_weight_cap_len: float | None = None,
        emission_model: str = "gaussian",
        attr_mode: str = "hypothetical",
        alpha_mu: float | np.ndarray | None = None,
        alpha_sigma: float | np.ndarray | None = None,
        student_t_df: float = 4.0,
        hybrid_proj_weight: float = 0.5,
        sigma2_bg_proj: float | None = None,
        sigma2_bg_quiet: float | None = None,
        sigma2_bg_quiet_proj: float | None = None,
        n_workers: int = 1,
        chunk_size: int = 250,
        progress_cb: Callable[[int], None] | None = None,
    ) -> list[tuple[str, list[Annotation]]]:
        """Score and decode a contiguous :class:`AttributionBatch` using reusable buffers.

        Because the numba emission and Viterbi kernels release the GIL
        (``nogil=True``), ``n_workers > 1`` uses threads over the shared
        contiguous batch arrays — avoiding multiprocessing pickling and forked
        RSS duplication.
        """
        from hmmmph.emission import (
            _normalize_cap_len,
            _resolve_attr_weights,
            make_emission_params,
            score_matrix_arrays,
        )

        cap_len = (
            self.seq_weight_cap_len
            if seq_weight_cap_len is None
            else _normalize_cap_len(seq_weight_cap_len)
        )

        n_seqs = batch.n_sequences
        if n_seqs == 0:
            return []
        seq_ids = batch.sequence_ids or [str(i) for i in range(n_seqs)]
        K = len(self.motifs)
        if K == 0:
            if progress_cb is not None:
                progress_cb(n_seqs)
            return [(sid, []) for sid in seq_ids]

        N = batch.seq_len
        two_state_bg = self.background_model == "two_state"
        n_bg_rows = 2 if two_state_bg else 1
        allow_neg = not filter_negative_alpha

        # Fast fused zero-GIL path for gaussian_bayes with 2-bit DNA + float32 SIMD
        if emission_model == "gaussian_bayes" and _USE_NUMBA:
            w_proj, w_hyp = _resolve_attr_weights(attr_mode, hybrid_proj_weight)
            if bg_freqs is None:
                bg_arr = np.full(4, 0.25, dtype=np.float64)
            else:
                bg_arr = np.asarray(bg_freqs, dtype=np.float64)
                bg_arr = bg_arr / bg_arr.sum()
            bg_log_freqs = np.log(np.clip(bg_arr, 1e-9, 1.0))

            if (
                self.emission_params.pwm_pseudocount == float(pwm_pseudocount)
                and self.emission_params.seq_weight_cap_len == cap_len
                and np.allclose(self.emission_params.bg_freqs, bg_arr)
            ):
                ep = self.emission_params
            else:
                ep = make_emission_params(
                    self.motifs,
                    bg_freqs=bg_arr,
                    pwm_pseudocount=pwm_pseudocount,
                    seq_weight_cap_len=cap_len,
                )

            mu_arr = np.ascontiguousarray(
                np.broadcast_to(
                    np.asarray(1.0 if alpha_mu is None else alpha_mu, dtype=np.float64),
                    (K,),
                ),
                dtype=np.float64,
            )
            sig_arr = np.ascontiguousarray(
                np.broadcast_to(
                    np.asarray(0.5 if alpha_sigma is None else alpha_sigma, dtype=np.float64),
                    (K,),
                ),
                dtype=np.float64,
            )
            if np.any(sig_arr <= 0.0):
                raise ValueError(f"alpha_sigma must be positive; got {sig_arr}")

            s2_hyp = float(sigma2_bg)
            s2_proj = float(sigma2_bg if sigma2_bg_proj is None else sigma2_bg_proj)
            s2_quiet_hyp = float(s2_hyp if sigma2_bg_quiet is None else sigma2_bg_quiet)
            s2_quiet_proj = float(
                (s2_proj * (s2_quiet_hyp / s2_hyp) if s2_hyp > 0 else s2_proj)
                if sigma2_bg_quiet_proj is None
                else sigma2_bg_quiet_proj
            )

            (
                log_trans_active,
                log_qq,
                log_qa,
                log_aq,
                log_aa,
                log_init_q,
                log_init_a,
            ) = self._two_state_trans
            log_trans_eff = log_trans_active if two_state_bg else self.params.log_trans
            names = self._motif_names
            strands = self._motif_strands
            attrs_arr = batch.attributions
            packed_arr = batch.packed_bases
            G = self.params.unique_lengths.shape[0]
            n_buckets = ep.sgemm_bucket_L.shape[0]
            max_L = int(ep.sgemm_bucket_L[n_buckets - 1]) if n_buckets > 0 else 0
            use_hyp = w_hyp > 0.0
            use_proj = w_proj > 0.0
            use_seq = seq_weight > 0.0

            w_hyp_inv_s2 = w_hyp / s2_hyp
            w_proj_inv_s2 = w_proj / s2_proj
            bg_const_active = w_hyp * (-1.5 * (_LOG2PI + math.log(s2_hyp))) + w_proj * (
                -0.5 * (_LOG2PI + math.log(s2_proj))
            )
            w_hyp_inv_s2_q = w_hyp / s2_quiet_hyp
            w_proj_inv_s2_q = w_proj / s2_quiet_proj
            bg_const_quiet = w_hyp * (-1.5 * (_LOG2PI + math.log(s2_quiet_hyp))) + w_proj * (
                -0.5 * (_LOG2PI + math.log(s2_quiet_proj))
            )

            # Precompute per-motif Bayes constants ONCE across the entire batch
            m_valid = np.zeros(K, dtype=np.uint8)
            m_v_post = np.zeros(K, dtype=np.float64)
            m_inv_v_post = np.zeros(K, dtype=np.float64)
            m_inv_sqrt_v_post = np.zeros(K, dtype=np.float64)
            m_prior_const = np.zeros(K, dtype=np.float64)
            m_bg_norm_win = np.zeros(K, dtype=np.float64)
            m_mu_inv_tau2 = np.zeros(K, dtype=np.float64)
            for m in range(K):
                L_m = int(self.params.lengths[m])
                if L_m > N:
                    continue
                f_sq = float(ep.f_sq_norms[m])
                c_sq = float(ep.c_sq_norms[m])
                if (use_hyp and f_sq <= 0.0) or (use_proj and c_sq <= 0.0):
                    continue
                e_prec = w_hyp_inv_s2 * f_sq + w_proj_inv_s2 * c_sq
                if e_prec <= 0.0:
                    continue
                mu_m = float(mu_arr[m])
                tau_m = float(sig_arr[m])
                inv_tau2 = 1.0 / (tau_m * tau_m)
                inv_vp = e_prec + inv_tau2
                vp = 1.0 / inv_vp
                m_valid[m] = 1
                m_v_post[m] = vp
                m_inv_v_post[m] = inv_vp
                m_inv_sqrt_v_post[m] = math.sqrt(inv_vp)
                m_prior_const[m] = (
                    0.5 * math.log(vp * inv_tau2)
                    - 0.5 * mu_m * mu_m * inv_tau2
                    - _log_norm_cdf(mu_m / tau_m)
                )
                m_bg_norm_win[m] = L_m * bg_const_active
                m_mu_inv_tau2[m] = mu_m * inv_tau2

            # Pre-sliced contiguous bucket weight matrices for NumPy OpenBLAS SGEMM
            bucket_specs: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
            for b_idx in range(n_buckets):
                k0 = int(ep.sgemm_bucket_k_offsets[b_idx])
                k1 = int(ep.sgemm_bucket_k_offsets[b_idx + 1])
                K_b = k1 - k0
                D_b = 4 * int(ep.sgemm_bucket_L[b_idx])
                w0 = int(ep.sgemm_bucket_w_offsets[b_idx])
                w1 = int(ep.sgemm_bucket_w_offsets[b_idx + 1])
                W_h = ep.sgemm_W_hyp[w0:w1].reshape((K_b, D_b))
                W_p = ep.sgemm_W_proj[w0:w1].reshape((K_b, D_b))
                bucket_specs.append((k0, k1, D_b, W_h, W_p))

            mb_size = 8
            tls_mb = threading.local()

            def _get_mb_buffers():
                bufs = getattr(tls_mb, "bufs", None)
                if bufs is None:
                    bufs = (
                        np.empty((mb_size, N), dtype=np.uint8),
                        np.empty((mb_size, N + 1), dtype=np.float64),
                        np.empty((mb_size, N + 1), dtype=np.float64),
                        np.empty((mb_size, N), dtype=np.float64),
                        np.empty((mb_size, N), dtype=np.float64),
                        np.empty(4 * max_L * mb_size * N, dtype=np.float32)
                        if (use_hyp and max_L > 0)
                        else np.empty(1, dtype=np.float32),
                        np.empty(4 * max_L * mb_size * N, dtype=np.float32)
                        if (use_proj and max_L > 0)
                        else np.empty(1, dtype=np.float32),
                        np.empty(K * mb_size * N, dtype=np.float32)
                        if use_hyp
                        else np.empty(1, dtype=np.float32),
                        np.empty(K * mb_size * N, dtype=np.float32)
                        if use_proj
                        else np.empty(1, dtype=np.float32),
                        np.zeros((4, N + max_L), dtype=np.float32),
                        np.zeros((4, N + max_L), dtype=np.float32),
                        np.empty((G, N), dtype=np.float64),
                        np.empty((G, N), dtype=np.float64),
                        np.empty((G, N), dtype=np.float64),
                        np.empty((G, N), dtype=np.int64),
                        np.empty(N + 1, dtype=np.float64),
                        np.empty(N + 1, dtype=np.float64),
                        np.empty(N + 1, dtype=np.int64),
                        np.empty(N + 1, dtype=np.int64),
                        np.empty(N, dtype=np.int64),
                        np.empty(N, dtype=np.int64),
                        np.empty(N, dtype=np.int64),
                        np.empty(N, dtype=np.float64),
                        np.empty(N, dtype=np.float64),
                    )
                    tls_mb.bufs = bufs
                return bufs

            dummy_2d = np.empty((1, 1), dtype=np.float32)

            def _decode_chunk_fused(start_i: int, end_i: int) -> list[tuple[str, list[Annotation]]]:
                (
                    base_mb,
                    cs_hyp_mb,
                    cs_proj_mb,
                    bg_quiet_mb,
                    bg_active_mb,
                    X_hyp_flat,
                    X_proj_flat,
                    ih_flat,
                    ip_flat,
                    a_pad,
                    p_pad,
                    gb_val,
                    gb_raw,
                    gb_alpha,
                    gb_mot,
                    best_q,
                    best_a,
                    back_q,
                    back_a,
                    tb_st,
                    tb_en,
                    tb_mo,
                    tb_al,
                    tb_sc,
                ) = _get_mb_buffers()

                chunk_lists: list[list[Annotation]] = [[] for _ in range(end_i - start_i)]
                pos = start_i
                while pos < end_i:
                    B = min(mb_size, end_i - pos)
                    cols = B * N
                    X_h = (
                        X_hyp_flat[: 4 * max_L * cols].reshape((4 * max_L, cols))
                        if (use_hyp and max_L > 0)
                        else dummy_2d
                    )
                    X_p = (
                        X_proj_flat[: 4 * max_L * cols].reshape((4 * max_L, cols))
                        if (use_proj and max_L > 0)
                        else dummy_2d
                    )
                    ih_v = ih_flat[: K * cols].reshape((K, cols)) if use_hyp else dummy_2d
                    ip_v = ip_flat[: K * cols].reshape((K, cols)) if use_proj else dummy_2d

                    _prep_minibatch_gb(
                        attrs_arr,
                        packed_arr,
                        pos,
                        B,
                        max_L,
                        bg_log_freqs,
                        w_hyp_inv_s2,
                        w_proj_inv_s2,
                        bg_const_active,
                        w_hyp_inv_s2_q,
                        w_proj_inv_s2_q,
                        bg_const_quiet,
                        float(seq_weight),
                        use_hyp,
                        use_proj,
                        use_seq,
                        two_state_bg,
                        base_mb,
                        cs_hyp_mb,
                        cs_proj_mb,
                        bg_quiet_mb,
                        bg_active_mb,
                        X_h,
                        X_p,
                        a_pad,
                        p_pad,
                    )

                    # Bucketed BLAS-3 float32 SGEMM via NumPy OpenBLAS (zero scipy, releases GIL)
                    for k0, k1, D_b, W_h, W_p in bucket_specs:
                        if use_hyp:
                            np.matmul(W_h, X_h[:D_b], out=ih_v[k0:k1])
                        if use_proj:
                            np.matmul(W_p, X_p[:D_b], out=ip_v[k0:k1])

                    o_seq, o_st, o_en, o_mo, o_al, o_sc, n_h = _viterbi_minibatch_gb(
                        ih_v,
                        ip_v,
                        base_mb,
                        cs_hyp_mb,
                        cs_proj_mb,
                        bg_quiet_mb,
                        bg_active_mb,
                        pos,
                        B,
                        self.params.lengths,
                        self.params.unique_lengths,
                        self.params.group_idx_by_motif,
                        ep.sgemm_motif_order,
                        ep.log_pwms_t,
                        m_valid,
                        m_v_post,
                        m_inv_v_post,
                        m_inv_sqrt_v_post,
                        m_prior_const,
                        m_bg_norm_win,
                        m_mu_inv_tau2,
                        w_hyp_inv_s2,
                        w_proj_inv_s2,
                        float(seq_weight),
                        use_hyp,
                        use_proj,
                        use_seq,
                        allow_neg,
                        filter_negative_alpha,
                        float(min_alpha),
                        two_state_bg,
                        log_trans_eff,
                        self.params.log_stay,
                        log_qq,
                        log_qa,
                        log_aq,
                        log_aa,
                        log_init_q,
                        log_init_a,
                        gb_val,
                        gb_raw,
                        gb_alpha,
                        gb_mot,
                        best_q,
                        best_a,
                        back_q,
                        back_a,
                        tb_st,
                        tb_en,
                        tb_mo,
                        tb_al,
                        tb_sc,
                    )
                    for h_i in range(n_h):
                        rel = int(o_seq[h_i]) - start_i
                        m_i = int(o_mo[h_i])
                        chunk_lists[rel].append(
                            Annotation(
                                motif_name=names[m_i],
                                start=int(o_st[h_i]),
                                end=int(o_en[h_i]),
                                alpha=float(o_al[h_i]),
                                log_score=float(o_sc[h_i]),
                                strand=strands[m_i],
                            )
                        )
                    pos += B

                return [(seq_ids[start_i + rel], anns) for rel, anns in enumerate(chunk_lists)]

            with _single_thread_blas():
                first_res = _decode_chunk_fused(0, 1)
                if progress_cb is not None:
                    progress_cb(1)
                if n_seqs == 1:
                    return first_res

                step = max(1, int(chunk_size))
                ranges = [(s, min(s + step, n_seqs)) for s in range(1, n_seqs, step)]
                results: list[tuple[str, list[Annotation]]] = list(first_res)
                if n_workers <= 1:
                    for s, e in ranges:
                        chunk_out = _decode_chunk_fused(s, e)
                        results.extend(chunk_out)
                        if progress_cb is not None:
                            progress_cb(e - s)
                else:
                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        for chunk_out in pool.map(
                            lambda r: _decode_chunk_fused(r[0], r[1]), ranges
                        ):
                            results.extend(chunk_out)
                            if progress_cb is not None:
                                progress_cb(len(chunk_out))
            return results

        tls = threading.local()

        def _get_buffers():
            bufs = getattr(tls, "bufs", None)
            if bufs is None:
                bufs = (
                    np.full((K + n_bg_rows, N), -np.inf, dtype=np.float64),
                    np.zeros((K, N), dtype=np.float64),
                    (
                        np.empty(N, dtype=np.float64),
                        np.empty(N, dtype=np.float64),
                        np.empty(N, dtype=np.float64),
                    ),
                    np.empty(N, dtype=np.uint8),
                )
                tls.bufs = bufs
            return bufs

        def _decode_range(start_idx: int, end_idx: int) -> list[tuple[str, list[Annotation]]]:
            scores_buf, alphas_buf, scratch, base_buf = _get_buffers()
            out: list[tuple[str, list[Annotation]]] = []
            for idx in range(start_idx, end_idx):
                unpack_bases_2bit_1d(batch.packed_bases[idx], N, base_buf)
                score_matrix_arrays(
                    batch.attributions[idx],
                    base_buf,
                    self.motifs,
                    sigma2,
                    sigma2_bg,
                    bg_freqs,
                    emission_params=self.emission_params,
                    pwm_pseudocount=pwm_pseudocount,
                    seq_weight=seq_weight,
                    seq_weight_cap_len=cap_len,
                    allow_negative_alpha=allow_neg,
                    min_alpha=min_alpha,
                    emission_model=emission_model,
                    attr_mode=attr_mode,
                    alpha_mu=alpha_mu,
                    alpha_sigma=alpha_sigma,
                    student_t_df=student_t_df,
                    hybrid_proj_weight=hybrid_proj_weight,
                    sigma2_bg_proj=sigma2_bg_proj,
                    two_state_bg=two_state_bg,
                    sigma2_bg_quiet=sigma2_bg_quiet,
                    sigma2_bg_quiet_proj=sigma2_bg_quiet_proj,
                    out_scores=scores_buf,
                    out_alphas=alphas_buf,
                    scratch=scratch,
                )
                anns = self.decode(scores_buf, alphas_buf)
                if filter_negative_alpha:
                    anns = [a for a in anns if a.alpha > 0]
                if min_alpha > 0.0:
                    anns = [a for a in anns if a.alpha >= min_alpha]
                out.append((seq_ids[idx], anns))
            return out

        # Warm up JIT kernels once on main thread before multithreading
        first_res = _decode_range(0, 1)
        if progress_cb is not None:
            progress_cb(1)
        if n_seqs == 1:
            return first_res

        step = max(1, int(chunk_size))
        ranges = [(s, min(s + step, n_seqs)) for s in range(1, n_seqs, step)]

        results: list[tuple[str, list[Annotation]]] = list(first_res)
        if n_workers <= 1 or not _USE_NUMBA:
            for s, e in ranges:
                chunk_out = _decode_range(s, e)
                results.extend(chunk_out)
                if progress_cb is not None:
                    progress_cb(e - s)
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for chunk_out in pool.map(lambda r: _decode_range(r[0], r[1]), ranges):
                    results.extend(chunk_out)
                    if progress_cb is not None:
                        progress_cb(len(chunk_out))
        return results

    def annotate(
        self,
        attr_map: AttributionMap,
        sigma2: float | np.ndarray = 1.0,
        sigma2_bg: float = 1.0,
        bg_freqs: np.ndarray | None = None,
        filter_negative_alpha: bool = True,
        min_alpha: float = 0.0,
        *,
        seq_weight: float = 1.0,
        pwm_pseudocount: float = 1.0,
        seq_weight_cap_len: float | None = None,
        emission_model: str = "gaussian",
        attr_mode: str = "hypothetical",
        alpha_mu: float | np.ndarray | None = None,
        alpha_sigma: float | np.ndarray | None = None,
        student_t_df: float = 4.0,
        hybrid_proj_weight: float = 0.5,
        sigma2_bg_proj: float | None = None,
        sigma2_bg_quiet: float | None = None,
        sigma2_bg_quiet_proj: float | None = None,
    ) -> list[Annotation]:
        """Score and decode one attribution map using the cached decoder params."""
        from hmmmph.emission import _normalize_cap_len, score_matrix

        cap_len = (
            self.seq_weight_cap_len
            if seq_weight_cap_len is None
            else _normalize_cap_len(seq_weight_cap_len)
        )

        scores, alphas = score_matrix(
            attr_map,
            self.motifs,
            sigma2,
            sigma2_bg,
            bg_freqs,
            emission_params=self.emission_params,
            pwm_pseudocount=pwm_pseudocount,
            seq_weight=seq_weight,
            seq_weight_cap_len=cap_len,
            allow_negative_alpha=not filter_negative_alpha,
            min_alpha=min_alpha,
            emission_model=emission_model,
            attr_mode=attr_mode,
            alpha_mu=alpha_mu,
            alpha_sigma=alpha_sigma,
            student_t_df=student_t_df,
            hybrid_proj_weight=hybrid_proj_weight,
            sigma2_bg_proj=sigma2_bg_proj,
            two_state_bg=(self.background_model == "two_state"),
            sigma2_bg_quiet=sigma2_bg_quiet,
            sigma2_bg_quiet_proj=sigma2_bg_quiet_proj,
        )
        anns = self.decode(scores, alphas)
        if filter_negative_alpha:
            anns = [a for a in anns if a.alpha > 0]
        if min_alpha > 0.0:
            anns = [a for a in anns if a.alpha >= min_alpha]
        return anns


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

    - **numba** (default): ``_viterbi_dp`` — scalar loop compiled to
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

    return ViterbiDecoder(motifs, trans_motif).decode(scores, alphas)


def annotate(
    attr_map: AttributionMap,
    motifs: list[Motif],
    trans_motif: float | np.ndarray,
    sigma2: float | np.ndarray = 1.0,
    sigma2_bg: float = 1.0,
    bg_freqs: np.ndarray | None = None,
    filter_negative_alpha: bool = True,
    min_alpha: float = 0.0,
    *,
    seq_weight: float = 1.0,
    pwm_pseudocount: float = 1.0,
    seq_weight_cap_len: float | None = None,
    emission_model: str = "gaussian",
    attr_mode: str = "hypothetical",
    background_model: str = "single",
    alpha_mu: float | np.ndarray | None = None,
    alpha_sigma: float | np.ndarray | None = None,
    student_t_df: float = 4.0,
    hybrid_proj_weight: float = 0.5,
    sigma2_bg_proj: float | None = None,
    sigma2_bg_quiet: float | None = None,
    sigma2_bg_quiet_proj: float | None = None,
    expected_quiet_len: float = 200.0,
    expected_active_len: float = 150.0,
    length_neutral_transitions: bool = False,
    transition_ref_len: float = 8.0,
) -> list[Annotation]:
    """Score and decode an attribution map in one call.

    Convenience wrapper that calls :func:`~hmmmph.emission.score_matrix`
    followed by :func:`viterbi`.
    """
    decoder = ViterbiDecoder(
        motifs,
        trans_motif,
        bg_freqs=bg_freqs,
        pwm_pseudocount=pwm_pseudocount,
        seq_weight_cap_len=seq_weight_cap_len,
        background_model=background_model,
        expected_quiet_len=expected_quiet_len,
        expected_active_len=expected_active_len,
        length_neutral_transitions=length_neutral_transitions,
        transition_ref_len=transition_ref_len,
    )
    return decoder.annotate(
        attr_map,
        sigma2=sigma2,
        sigma2_bg=sigma2_bg,
        bg_freqs=bg_freqs,
        filter_negative_alpha=filter_negative_alpha,
        min_alpha=min_alpha,
        seq_weight=seq_weight,
        pwm_pseudocount=pwm_pseudocount,
        seq_weight_cap_len=seq_weight_cap_len,
        emission_model=emission_model,
        attr_mode=attr_mode,
        alpha_mu=alpha_mu,
        alpha_sigma=alpha_sigma,
        student_t_df=student_t_df,
        hybrid_proj_weight=hybrid_proj_weight,
        sigma2_bg_proj=sigma2_bg_proj,
        sigma2_bg_quiet=sigma2_bg_quiet,
        sigma2_bg_quiet_proj=sigma2_bg_quiet_proj,
    )
