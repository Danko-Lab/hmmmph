"""Fused zero-GIL ``gaussian_bayes`` minibatch SGEMM + lazy PWM + Viterbi decoder."""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import math
import threading
from dataclasses import dataclass
from typing import Callable

import numba
import numpy as np

from hmmmph.emission import (
    _LOG2PI,
    EmissionParams,
    _log_norm_cdf,
    _resolve_attr_weights,
    normalize_bg_freqs,
    precompute_gaussian_bayes_constants,
    resolve_alpha_priors,
    resolve_emission_params,
    resolve_sigma2_scales,
)
from hmmmph.types import Annotation, AttributionBatch, Motif, unpack_bases_2bit_1d
from hmmmph.viterbi.dp import (
    _dp_single_grouped,
    _dp_two_state_grouped,
    _traceback_grouped_into,
)
from hmmmph.viterbi.forward_backward import (
    _fb_single_grouped,
    _fb_two_state_grouped,
    _logaddexp,
    _score_hits_posteriors,
)
from hmmmph.viterbi.params import ViterbiDecoderParams, _run_chunked

_FB_PRUNE_MARGIN = 25.0  # nats: exp(-25) ~ 1.4e-11 relative path mass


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


@dataclass
class _MinibatchBuffers:
    """Thread-local reusable workspace for fused minibatch SGEMM + Viterbi decoding."""

    base_mb: np.ndarray
    cs_hyp_mb: np.ndarray
    cs_proj_mb: np.ndarray
    bg_quiet_mb: np.ndarray
    bg_active_mb: np.ndarray
    X_hyp_flat: np.ndarray
    X_proj_flat: np.ndarray
    ih_flat: np.ndarray
    ip_flat: np.ndarray
    a_pad: np.ndarray
    p_pad: np.ndarray
    gb_val: np.ndarray
    gb_raw: np.ndarray
    gb_alpha: np.ndarray
    gb_mot: np.ndarray
    cs_bg_a: np.ndarray
    best_q: np.ndarray
    best_a: np.ndarray
    back_q: np.ndarray
    back_a: np.ndarray
    tb_st: np.ndarray
    tb_en: np.ndarray
    tb_mo: np.ndarray
    tb_al: np.ndarray
    tb_sc: np.ndarray
    gb_lse: np.ndarray
    fb_alpha_q: np.ndarray
    fb_alpha_a: np.ndarray
    fb_beta_q: np.ndarray
    fb_beta_a: np.ndarray
    fb_bg_q: np.ndarray
    fb_bg_a: np.ndarray
    fb_any_motif: np.ndarray
    tb_po: np.ndarray
    tb_oc: np.ndarray

    @classmethod
    def allocate(
        cls,
        mb_size: int,
        N: int,
        K: int,
        G: int,
        max_L: int,
        use_hyp: bool,
        use_proj: bool,
        compute_posteriors: bool = False,
    ) -> _MinibatchBuffers:
        return cls(
            base_mb=np.empty((mb_size, N), dtype=np.uint8),
            cs_hyp_mb=np.empty((mb_size, N + 1), dtype=np.float64),
            cs_proj_mb=np.empty((mb_size, N + 1), dtype=np.float64),
            bg_quiet_mb=np.empty((mb_size, N), dtype=np.float64),
            bg_active_mb=np.empty((mb_size, N), dtype=np.float64),
            X_hyp_flat=(
                np.empty(4 * max_L * mb_size * N, dtype=np.float32)
                if (use_hyp and max_L > 0)
                else np.empty(1, dtype=np.float32)
            ),
            X_proj_flat=(
                np.empty(4 * max_L * mb_size * N, dtype=np.float32)
                if (use_proj and max_L > 0)
                else np.empty(1, dtype=np.float32)
            ),
            ih_flat=(
                np.empty(K * mb_size * N, dtype=np.float32)
                if use_hyp
                else np.empty(1, dtype=np.float32)
            ),
            ip_flat=(
                np.empty(K * mb_size * N, dtype=np.float32)
                if use_proj
                else np.empty(1, dtype=np.float32)
            ),
            a_pad=np.zeros((4, N + max_L), dtype=np.float32),
            p_pad=np.zeros((4, N + max_L), dtype=np.float32),
            gb_val=np.empty((G, N), dtype=np.float64),
            gb_raw=np.empty((G, N), dtype=np.float64),
            gb_alpha=np.empty((G, N), dtype=np.float64),
            gb_mot=np.empty((G, N), dtype=np.int64),
            cs_bg_a=np.empty(N + 1, dtype=np.float64),
            best_q=np.empty(N + 1, dtype=np.float64),
            best_a=np.empty(N + 1, dtype=np.float64),
            back_q=np.empty(N + 1, dtype=np.int64),
            back_a=np.empty(N + 1, dtype=np.int64),
            tb_st=np.empty(N, dtype=np.int64),
            tb_en=np.empty(N, dtype=np.int64),
            tb_mo=np.empty(N, dtype=np.int64),
            tb_al=np.empty(N, dtype=np.float64),
            tb_sc=np.empty(N, dtype=np.float64),
            gb_lse=(
                np.empty((G, N), dtype=np.float64)
                if compute_posteriors
                else np.empty((1, 1), dtype=np.float64)
            ),
            fb_alpha_q=np.empty(N + 1 if compute_posteriors else 1, dtype=np.float64),
            fb_alpha_a=np.empty(N + 1 if compute_posteriors else 1, dtype=np.float64),
            fb_beta_q=np.empty(N + 1 if compute_posteriors else 1, dtype=np.float64),
            fb_beta_a=np.empty(N + 1 if compute_posteriors else 1, dtype=np.float64),
            fb_bg_q=np.empty(N if compute_posteriors else 1, dtype=np.float64),
            fb_bg_a=np.empty(N if compute_posteriors else 1, dtype=np.float64),
            fb_any_motif=np.empty(N if compute_posteriors else 1, dtype=np.float64),
            tb_po=np.empty(N if compute_posteriors else 1, dtype=np.float64),
            tb_oc=np.empty(N if compute_posteriors else 1, dtype=np.float64),
        )


@numba.njit(cache=True, nogil=True)
def _prep_minibatch_gb(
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
            b = base_row[i]
            if use_hyp:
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
                cs_h[i + 1] = cs_h[i] + h_sq
            else:
                h_sq = 0.0

            if use_proj:
                v_obs = np.float32(seq_attr[b, i])
                p_pad[0, i] = zero_f32
                p_pad[1, i] = zero_f32
                p_pad[2, i] = zero_f32
                p_pad[3, i] = zero_f32
                p_pad[b, i] = v_obs
                ov = float(v_obs)
                o_sq = ov * ov
                cs_p[i + 1] = cs_p[i] + o_sq
            else:
                o_sq = 0.0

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


@numba.njit(cache=True, nogil=True)
def _prep_minibatch_gb_scalar(
    scalar_attrs: np.ndarray,
    packed_bases: np.ndarray,
    start_idx: int,
    n_batch: int,
    max_L: int,
    bg_log_freqs: np.ndarray,
    w_proj_inv_s2: float,
    bg_const_active: float,
    w_proj_inv_s2_q: float,
    bg_const_quiet: float,
    seq_weight: float,
    use_seq: bool,
    two_state_bg: bool,
    base_mb: np.ndarray,
    cs_proj_mb: np.ndarray,
    bg_quiet_mb: np.ndarray,
    bg_active_mb: np.ndarray,
    X_proj: np.ndarray,
    p_pad: np.ndarray,
) -> None:
    """Unpack 2-bit DNA & build projected im2col from compact 2-D ``(n, N)`` scalar attrs."""
    N = scalar_attrs.shape[1]
    zero_f32 = np.float32(0.0)

    for bi in range(n_batch):
        seq_i = start_idx + bi
        base_row = base_mb[bi]
        unpack_bases_2bit_1d(packed_bases[seq_i], N, base_row)

        cs_p = cs_proj_mb[bi]
        bg_a = bg_active_mb[bi]
        bg_q = bg_quiet_mb[bi]
        cs_p[0] = 0.0

        seq_s = scalar_attrs[seq_i]
        for i in range(N):
            b = base_row[i]
            v_obs = np.float32(seq_s[i])
            p_pad[0, i] = zero_f32
            p_pad[1, i] = zero_f32
            p_pad[2, i] = zero_f32
            p_pad[3, i] = zero_f32
            p_pad[b, i] = v_obs
            ov = float(v_obs)
            o_sq = ov * ov
            cs_p[i + 1] = cs_p[i] + o_sq

            seq_bg = seq_weight * bg_log_freqs[b] if use_seq else 0.0
            bg_a[i] = seq_bg + bg_const_active - 0.5 * (w_proj_inv_s2 * o_sq)
            if two_state_bg:
                bg_q[i] = seq_bg + bg_const_quiet - 0.5 * (w_proj_inv_s2_q * o_sq)

        col_off = bi * N
        for pos in range(max_L):
            r_base = pos * 4
            for ch in range(4):
                row = r_base + ch
                for i in range(N):
                    X_proj[row, col_off + i] = p_pad[ch, i + pos]


@numba.njit(cache=True, nogil=True)
def _viterbi_minibatch_gb(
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
    m_s_prec_min: np.ndarray,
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
    cs_bg_a: np.ndarray,
    best_q: np.ndarray,
    best_a: np.ndarray,
    back_q: np.ndarray,
    back_a: np.ndarray,
    tb_starts: np.ndarray,
    tb_ends: np.ndarray,
    tb_mot: np.ndarray,
    tb_alpha: np.ndarray,
    tb_score: np.ndarray,
    compute_posteriors: bool,
    fb_margin: float,
    group_lse: np.ndarray,
    fb_alpha_q: np.ndarray,
    fb_alpha_a: np.ndarray,
    fb_beta_q: np.ndarray,
    fb_beta_a: np.ndarray,
    fb_bg_q: np.ndarray,
    fb_bg_a: np.ndarray,
    fb_any_motif: np.ndarray,
    tb_post: np.ndarray,
    tb_occ: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
]:
    """Consume SGEMM inner products with lazy branch-and-bound log_seq + shared Viterbi DP."""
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
    out_post = np.empty(cap if compute_posteriors else 1, dtype=np.float64)
    out_occ = np.empty(cap if compute_posteriors else 1, dtype=np.float64)
    n_total_hits = 0

    log_bg_stay = log_aa if two_state_bg else log_stay

    for bi in range(n_batch):
        seq_i = start_idx + bi
        col_off = bi * N
        base_buf = base_mb[bi]
        cs_hyp = cs_hyp_mb[bi]
        cs_proj = cs_proj_mb[bi]
        bg_a_row = bg_active_mb[bi]

        # Exact background-stay window floor: no motif with raw + lt_m <= bg_a_win + L*log_bg_stay
        # can ever improve best_a[start + L] in either single- or two-state Viterbi DP.
        cs_bg_a[0] = 0.0
        for i in range(N):
            cs_bg_a[i + 1] = cs_bg_a[i] + bg_a_row[i]

        for g in range(G):
            L_g = unique_lengths[g]
            nv_g = N - L_g + 1
            stay_g = float(L_g) * log_bg_stay - 1e-11
            for i in range(nv_g):
                group_best_val[g, i] = (cs_bg_a[i + L_g] - cs_bg_a[i]) + stay_g
                group_best_motif[g, i] = -1
            for i in range(nv_g, N):
                group_best_val[g, i] = neg_inf
                group_best_motif[g, i] = -1
            if compute_posteriors:
                for i in range(N):
                    group_lse[g, i] = neg_inf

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
            s_min_m = m_s_prec_min[m]
            lt_m = log_trans_eff[m]
            stay_m = float(L) * log_bg_stay

            for start in range(n_valid):
                c_pos = col_off + start
                ih = float(ih_all[row_idx, c_pos]) if use_hyp else 0.0
                ip = float(ip_all[row_idx, c_pos]) if use_proj else 0.0
                if not allow_negative_alpha:
                    if (use_hyp and ih <= 0.0) or (use_proj and ip <= 0.0):
                        continue
                s_prec = w_hyp_inv_s2 * ih + w_proj_inv_s2 * ip
                # Stage 0 exact scalar prune before alpha_map, norm lookups, erfc, or PWM
                if s_prec <= s_min_m:
                    continue
                alpha_map = vp * (s_prec + mu_it2)
                if not allow_negative_alpha and alpha_map <= 0.0:
                    continue
                if min_alpha > 0.0 and alpha_map < min_alpha:
                    continue

                sq_hyp_win = (cs_hyp[start + L] - cs_hyp[start]) if use_hyp else 0.0
                sq_proj_win = (cs_proj[start + L] - cs_proj[start]) if use_proj else 0.0
                bg_attr_win = bg_nw - 0.5 * (
                    w_hyp_inv_s2 * sq_hyp_win + w_proj_inv_s2 * sq_proj_win
                )
                # Stage 1 exact upper bound: log Phi(z) <= 0 and log_pwms <= 0
                attr_ub = bg_attr_win + p_const + 0.5 * alpha_map * alpha_map * inv_vp
                if compute_posteriors:
                    ref_fb = (cs_bg_a[start + L] - cs_bg_a[start]) + stay_m
                    gl_cur = group_lse[g, start]
                    if gl_cur > ref_fb:
                        ref_fb = gl_cur
                    thresh = ref_fb - fb_margin
                else:
                    thresh = group_best_val[g, start]
                if attr_ub + lt_m <= thresh:
                    continue

                # Stage 2 exact truncated-normal CDF, then lazy PWM
                attr_score = attr_ub + _log_norm_cdf(alpha_map * inv_svp)
                if attr_score + lt_m <= thresh:
                    continue

                if use_seq:
                    ls = 0.0
                    for pos in range(L):
                        ls += log_pwms_t[m, pos, base_buf[start + pos]]
                    raw_score = attr_score + seq_weight * ls
                else:
                    raw_score = attr_score

                cand = raw_score + lt_m
                if compute_posteriors and cand > thresh:
                    group_lse[g, start] = _logaddexp(group_lse[g, start], cand)
                if cand > group_best_val[g, start]:
                    group_best_val[g, start] = cand
                    group_best_raw[g, start] = raw_score
                    group_best_alpha[g, start] = alpha_map
                    group_best_motif[g, start] = m

        if two_state_bg:
            _dp_two_state_grouped(
                bg_quiet_mb[bi],
                bg_active_mb[bi],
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
        else:
            _dp_single_grouped(
                bg_active_mb[bi],
                unique_lengths,
                group_best_val,
                group_best_motif,
                log_stay,
                best_a,
                back_a,
            )

        n_found = _traceback_grouped_into(
            back_a,
            back_q,
            best_a,
            best_q,
            two_state_bg,
            N,
            lengths,
            group_idx_by_motif,
            group_best_alpha,
            group_best_raw,
            filter_negative_alpha,
            min_alpha,
            tb_starts,
            tb_ends,
            tb_mot,
            tb_alpha,
            tb_score,
        )

        if compute_posteriors and n_found > 0:
            if two_state_bg:
                log_z = _fb_two_state_grouped(
                    bg_quiet_mb[bi],
                    bg_active_mb[bi],
                    unique_lengths,
                    group_lse,
                    log_qq,
                    log_qa,
                    log_aq,
                    log_aa,
                    log_init_q,
                    log_init_a,
                    fb_alpha_q,
                    fb_alpha_a,
                    fb_beta_q,
                    fb_beta_a,
                    fb_bg_q,
                    fb_bg_a,
                    fb_any_motif,
                )
            else:
                log_z = _fb_single_grouped(
                    bg_active_mb[bi],
                    unique_lengths,
                    group_lse,
                    log_stay,
                    fb_alpha_a,
                    fb_beta_a,
                    fb_bg_a,
                    fb_any_motif,
                )
            _score_hits_posteriors(
                tb_starts,
                tb_ends,
                tb_mot,
                tb_score,
                n_found,
                log_trans_eff,
                fb_alpha_a,
                fb_beta_a,
                log_z,
                fb_any_motif,
                tb_post,
                tb_occ,
            )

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
            if compute_posteriors:
                n_po = np.empty(new_cap, dtype=np.float64)
                n_oc = np.empty(new_cap, dtype=np.float64)
                n_po[:n_total_hits] = out_post[:n_total_hits]
                n_oc[:n_total_hits] = out_occ[:n_total_hits]
                out_post, out_occ = n_po, n_oc
            cap = new_cap

        for k in range(n_found - 1, -1, -1):
            out_seq[n_total_hits] = seq_i
            out_start[n_total_hits] = tb_starts[k]
            out_end[n_total_hits] = tb_ends[k]
            out_mot[n_total_hits] = tb_mot[k]
            out_alpha[n_total_hits] = tb_alpha[k]
            out_score[n_total_hits] = tb_score[k]
            if compute_posteriors:
                out_post[n_total_hits] = tb_post[k]
                out_occ[n_total_hits] = tb_occ[k]
            n_total_hits += 1

    return (
        out_seq,
        out_start,
        out_end,
        out_mot,
        out_alpha,
        out_score,
        out_post,
        out_occ,
        n_total_hits,
    )


def annotate_batch_gaussian_bayes(
    batch: AttributionBatch,
    seq_ids: list[str],
    motifs: list[Motif],
    motif_names: list[str],
    motif_strands: list[str],
    params: ViterbiDecoderParams,
    two_state_trans: tuple[np.ndarray, float, float, float, float, float, float],
    cached_emission_params: EmissionParams,
    *,
    two_state_bg: bool,
    sigma2_bg: float,
    bg_freqs: np.ndarray | None,
    filter_negative_alpha: bool,
    min_alpha: float,
    seq_weight: float,
    pwm_pseudocount: float,
    cap_len: float | None,
    attr_mode: str,
    alpha_mu: float | np.ndarray | None,
    alpha_sigma: float | np.ndarray | None,
    hybrid_proj_weight: float,
    sigma2_bg_proj: float | None,
    sigma2_bg_quiet: float | None,
    sigma2_bg_quiet_proj: float | None,
    n_workers: int,
    chunk_size: int,
    progress_cb: Callable[[int], None] | None,
    compute_posteriors: bool = False,
) -> list[tuple[str, list[Annotation]]]:
    """Run the fused zero-GIL ``gaussian_bayes`` minibatch SGEMM + Viterbi decoder."""
    K = len(motifs)
    N = batch.seq_len
    n_seqs = batch.n_sequences
    allow_neg = not filter_negative_alpha

    w_proj, w_hyp = _resolve_attr_weights(attr_mode, hybrid_proj_weight)
    bg_arr = normalize_bg_freqs(bg_freqs)
    bg_log_freqs = np.log(np.clip(bg_arr, 1e-9, 1.0))
    ep = resolve_emission_params(motifs, cached_emission_params, bg_arr, pwm_pseudocount, cap_len)
    mu_arr, sig_arr = resolve_alpha_priors(K, "gaussian_bayes", alpha_mu, alpha_sigma)
    s2_hyp, s2_proj, s2_quiet_hyp, s2_quiet_proj = resolve_sigma2_scales(
        sigma2_bg, sigma2_bg_proj, sigma2_bg_quiet, sigma2_bg_quiet_proj
    )

    log_trans_active, log_qq, log_qa, log_aq, log_aa, log_init_q, log_init_a = two_state_trans
    log_trans_eff = log_trans_active if two_state_bg else params.log_trans

    attrs_arr = batch.attributions
    is_scalar_proj = batch.is_projected_scalar
    packed_arr = batch.packed_bases
    G = params.unique_lengths.shape[0]
    n_buckets = ep.sgemm_bucket_L.shape[0]
    max_L = int(ep.sgemm_bucket_L[n_buckets - 1]) if n_buckets > 0 else 0
    use_hyp = w_hyp > 0.0
    use_proj = w_proj > 0.0
    use_seq = seq_weight > 0.0
    if is_scalar_proj and use_hyp:
        raise ValueError("Compact 2-D scalar AttributionBatch only supports attr_mode='projected'")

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

    (
        m_v_post,
        m_inv_v_post,
        m_inv_sqrt_v_post,
        m_prior_const,
        m_mu_inv_tau2,
        m_valid,
    ) = precompute_gaussian_bayes_constants(
        ep, mu_arr, sig_arr, w_hyp_inv_s2, w_proj_inv_s2, use_hyp, use_proj
    )
    m_valid = m_valid.copy()
    m_valid[params.lengths > N] = 0
    m_bg_norm_win = params.lengths.astype(np.float64) * bg_const_active

    # Precompute exact per-motif lower bound on s_prec so windows that cannot beat the
    # background stay score (minus fb_margin when posteriors are requested) are skipped.
    log_bg_stay = log_aa if two_state_bg else params.log_stay
    min_bg_log = float(np.min(bg_log_freqs)) if use_seq else 0.0
    fb_margin = _FB_PRUNE_MARGIN if compute_posteriors else 0.0
    m_s_prec_min = np.full(K, -np.inf, dtype=np.float64)
    if not allow_neg:
        for m in range(K):
            if m_valid[m] == 0:
                continue
            L_m = float(params.lengths[m])
            s_min = -float(m_mu_inv_tau2[m])
            if min_alpha > 0.0:
                s_min = max(
                    s_min, float(min_alpha) * float(m_inv_v_post[m]) - float(m_mu_inv_tau2[m])
                )
            r_m = (
                L_m * (log_bg_stay + float(seq_weight) * min_bg_log)
                - float(m_prior_const[m])
                - float(log_trans_eff[m])
                - fb_margin
            )
            if r_m > 0.0:
                s_bg = math.sqrt(2.0 * r_m * float(m_inv_v_post[m])) - float(m_mu_inv_tau2[m])
                s_min = max(s_min, s_bg - 1e-7)
            m_s_prec_min[m] = s_min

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
    dummy_2d = np.empty((1, 1), dtype=np.float32)

    def _decode_chunk_fused(start_i: int, end_i: int) -> list[tuple[str, list[Annotation]]]:
        bufs: _MinibatchBuffers | None = getattr(tls_mb, "bufs", None)
        if bufs is None:
            bufs = _MinibatchBuffers.allocate(
                mb_size,
                N,
                K,
                G,
                max_L,
                use_hyp,
                use_proj,
                compute_posteriors=compute_posteriors,
            )
            tls_mb.bufs = bufs
        chunk_lists: list[list[Annotation]] = [[] for _ in range(end_i - start_i)]
        pos = start_i
        while pos < end_i:
            B = min(mb_size, end_i - pos)
            cols = B * N
            X_h = (
                bufs.X_hyp_flat[: 4 * max_L * cols].reshape((4 * max_L, cols))
                if (use_hyp and max_L > 0)
                else dummy_2d
            )
            X_p = (
                bufs.X_proj_flat[: 4 * max_L * cols].reshape((4 * max_L, cols))
                if (use_proj and max_L > 0)
                else dummy_2d
            )
            ih_v = bufs.ih_flat[: K * cols].reshape((K, cols)) if use_hyp else dummy_2d
            ip_v = bufs.ip_flat[: K * cols].reshape((K, cols)) if use_proj else dummy_2d

            if is_scalar_proj:
                _prep_minibatch_gb_scalar(
                    attrs_arr,
                    packed_arr,
                    pos,
                    B,
                    max_L,
                    bg_log_freqs,
                    w_proj_inv_s2,
                    bg_const_active,
                    w_proj_inv_s2_q,
                    bg_const_quiet,
                    float(seq_weight),
                    use_seq,
                    two_state_bg,
                    bufs.base_mb,
                    bufs.cs_proj_mb,
                    bufs.bg_quiet_mb,
                    bufs.bg_active_mb,
                    X_p,
                    bufs.p_pad,
                )
            else:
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
                    bufs.base_mb,
                    bufs.cs_hyp_mb,
                    bufs.cs_proj_mb,
                    bufs.bg_quiet_mb,
                    bufs.bg_active_mb,
                    X_h,
                    X_p,
                    bufs.a_pad,
                    bufs.p_pad,
                )

            for k0, k1, D_b, W_h, W_p in bucket_specs:
                if use_hyp:
                    np.matmul(W_h, X_h[:D_b], out=ih_v[k0:k1])
                if use_proj:
                    np.matmul(W_p, X_p[:D_b], out=ip_v[k0:k1])

            o_seq, o_st, o_en, o_mo, o_al, o_sc, o_po, o_oc, n_h = _viterbi_minibatch_gb(
                ih_v,
                ip_v,
                bufs.base_mb,
                bufs.cs_hyp_mb,
                bufs.cs_proj_mb,
                bufs.bg_quiet_mb,
                bufs.bg_active_mb,
                pos,
                B,
                params.lengths,
                params.unique_lengths,
                params.group_idx_by_motif,
                ep.sgemm_motif_order,
                ep.log_pwms_t,
                m_valid,
                m_v_post,
                m_inv_v_post,
                m_inv_sqrt_v_post,
                m_prior_const,
                m_bg_norm_win,
                m_mu_inv_tau2,
                m_s_prec_min,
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
                params.log_stay,
                log_qq,
                log_qa,
                log_aq,
                log_aa,
                log_init_q,
                log_init_a,
                bufs.gb_val,
                bufs.gb_raw,
                bufs.gb_alpha,
                bufs.gb_mot,
                bufs.cs_bg_a,
                bufs.best_q,
                bufs.best_a,
                bufs.back_q,
                bufs.back_a,
                bufs.tb_st,
                bufs.tb_en,
                bufs.tb_mo,
                bufs.tb_al,
                bufs.tb_sc,
                compute_posteriors,
                fb_margin,
                bufs.gb_lse,
                bufs.fb_alpha_q,
                bufs.fb_alpha_a,
                bufs.fb_beta_q,
                bufs.fb_beta_a,
                bufs.fb_bg_q,
                bufs.fb_bg_a,
                bufs.fb_any_motif,
                bufs.tb_po,
                bufs.tb_oc,
            )
            for h_i in range(n_h):
                rel = int(o_seq[h_i]) - start_i
                m_i = int(o_mo[h_i])
                chunk_lists[rel].append(
                    Annotation(
                        motif_name=motif_names[m_i],
                        start=int(o_st[h_i]),
                        end=int(o_en[h_i]),
                        alpha=float(o_al[h_i]),
                        log_score=float(o_sc[h_i]),
                        strand=motif_strands[m_i],
                        posterior_prob=float(o_po[h_i]) if compute_posteriors else None,
                        motif_occupancy=float(o_oc[h_i]) if compute_posteriors else None,
                    )
                )
            pos += B

        return [(seq_ids[start_i + rel], anns) for rel, anns in enumerate(chunk_lists)]

    with _single_thread_blas():
        return _run_chunked(_decode_chunk_fused, n_seqs, n_workers, chunk_size, progress_cb)
