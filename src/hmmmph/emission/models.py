"""Redesigned emission models: window Student-t, shared-variance Gaussian Bayes, and Student-t."""

from __future__ import annotations

import math

import numba
import numpy as np

from hmmmph.emission.params import _INV_SQRT2, _LOG2PI, EmissionParams


@numba.njit(cache=True, nogil=True)
def _log_norm_cdf(z: float) -> float:
    """Numerically stable log standard-normal CDF ``log Phi(z)``."""
    if z >= 8.5:
        return 0.0
    if z >= -6.0:
        return math.log(0.5 * math.erfc(-z * _INV_SQRT2))
    inv_z2 = 1.0 / (z * z)
    series = 1.0 - inv_z2 * (1.0 - 3.0 * inv_z2 * (1.0 - 5.0 * inv_z2))
    return -0.5 * z * z - 0.5 * _LOG2PI - math.log(-z) + math.log(series)


@numba.njit(cache=True, nogil=True)
def _student_t_const(nu: float, dof: float, s0_sq: float) -> float:
    """Exact per-position multivariate Student-t log normalization constant."""
    return (
        math.lgamma(0.5 * (nu + dof))
        - math.lgamma(0.5 * nu)
        - 0.5 * dof * math.log(nu * math.pi * s0_sq)
    )


@numba.njit(cache=True, nogil=True)
def _prep_seq_stats(
    attr: np.ndarray,
    base_idx: np.ndarray,
    obs_attr: np.ndarray,
    obs_sq: np.ndarray,
    hyp_sq: np.ndarray,
) -> None:
    """Fill per-position observed attribution and squared norms in one pass."""
    N = attr.shape[1]
    a0 = attr[0]
    a1 = attr[1]
    a2 = attr[2]
    a3 = attr[3]
    for i in range(N):
        v0 = float(a0[i])
        v1 = float(a1[i])
        v2 = float(a2[i])
        v3 = float(a3[i])
        hyp_sq[i] = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
        b = base_idx[i]
        if b == 0:
            ov = v0
        elif b == 1:
            ov = v1
        elif b == 2:
            ov = v2
        else:
            ov = v3
        obs_attr[i] = ov
        obs_sq[i] = ov * ov


@numba.njit(cache=True, nogil=True)
def _sliding_dot4_f64(
    c0: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    tmpl_m: np.ndarray,
    L: int,
    n_valid: int,
    out: np.ndarray,
) -> None:
    """Loop-interchanged 4-channel float64 sliding dot product."""
    for start in range(n_valid):
        out[start] = 0.0
    for pos in range(L):
        t0 = tmpl_m[0, pos]
        t1 = tmpl_m[1, pos]
        t2 = tmpl_m[2, pos]
        t3 = tmpl_m[3, pos]
        for start in range(n_valid):
            idx = start + pos
            out[start] += c0[idx] * t0 + c1[idx] * t1 + c2[idx] * t2 + c3[idx] * t3


@numba.njit(cache=True, nogil=True)
def _student_t_col_grad_hess(
    obs_sq_i: float,
    col_sq: float,
    c_dot: float,
    alpha: float,
    nu_s0: float,
    wt: float,
) -> tuple[float, float]:
    """Return ``(grad_contrib, neg_hess_contrib)`` for one Student-t column."""
    r2 = obs_sq_i - 2.0 * alpha * c_dot + alpha * alpha * col_sq
    if r2 < 0.0:
        r2 = 0.0
    q = nu_s0 + r2
    ag = 2.0 * alpha * (alpha * col_sq - c_dot)
    ah = 2.0 * alpha * (2.0 * alpha * col_sq - c_dot)
    return -wt * (ag / q), wt * ((ah * q - ag * ag) / (q * q))


@numba.njit(cache=True, nogil=True)
def _student_t_col_lik_hess(
    obs_sq_i: float,
    col_sq: float,
    c_dot: float,
    alpha: float,
    nu_s0: float,
    wt: float,
) -> tuple[float, float]:
    """Return ``(log_lik_contrib, neg_hess_contrib)`` for one Student-t column."""
    r2 = obs_sq_i - 2.0 * alpha * c_dot + alpha * alpha * col_sq
    if r2 < 0.0:
        r2 = 0.0
    q = nu_s0 + r2
    ag = 2.0 * alpha * (alpha * col_sq - c_dot)
    ah = 2.0 * alpha * (2.0 * alpha * col_sq - c_dot)
    return -wt * math.log1p(r2 / nu_s0), wt * ((ah * q - ag * ag) / (q * q))


def _background_track_gaussian_bayes(
    hyp_sq: np.ndarray,
    obs_sq: np.ndarray,
    base_indices: np.ndarray,
    bg_log_freqs: np.ndarray,
    sigma2_hyp: float,
    sigma2_proj: float,
    w_proj: float,
    w_hyp: float,
    seq_weight: float,
) -> np.ndarray:
    """Per-position background log-emission for ``gaussian_bayes`` (3-DOF hyp / 1-DOF proj)."""
    log_attr = np.zeros_like(hyp_sq, dtype=np.float64)
    if w_hyp > 0.0:
        log_attr += w_hyp * (-1.5 * (_LOG2PI + math.log(sigma2_hyp)) - hyp_sq / (2.0 * sigma2_hyp))
    if w_proj > 0.0:
        log_attr += w_proj * (
            -0.5 * (_LOG2PI + math.log(sigma2_proj)) - obs_sq / (2.0 * sigma2_proj)
        )
    if seq_weight == 0.0:
        return log_attr
    return seq_weight * bg_log_freqs[base_indices] + log_attr


def _background_track_student_t(
    hyp_sq: np.ndarray,
    obs_sq: np.ndarray,
    base_indices: np.ndarray,
    bg_log_freqs: np.ndarray,
    s0_sq_hyp: float,
    s0_sq_proj: float,
    nu: float,
    w_proj: float,
    w_hyp: float,
    seq_weight: float,
) -> np.ndarray:
    """Per-position normalized multivariate Student-t background log-emission."""
    log_attr = np.zeros_like(hyp_sq, dtype=np.float64)
    if w_hyp > 0.0:
        c_hyp = float(_student_t_const(nu, 3.0, s0_sq_hyp))
        log_attr += w_hyp * (c_hyp - 0.5 * (nu + 3.0) * np.log1p(hyp_sq / (nu * s0_sq_hyp)))
    if w_proj > 0.0:
        c_proj = float(_student_t_const(nu, 1.0, s0_sq_proj))
        log_attr += w_proj * (c_proj - 0.5 * (nu + 1.0) * np.log1p(obs_sq / (nu * s0_sq_proj)))
    if seq_weight == 0.0:
        return log_attr
    return seq_weight * bg_log_freqs[base_indices] + log_attr


def precompute_gaussian_bayes_constants(
    params: EmissionParams,
    mu_arr: np.ndarray,
    sig_arr: np.ndarray,
    w_hyp_inv_s2: float | np.ndarray,
    w_proj_inv_s2: float | np.ndarray,
    use_hyp: bool,
    use_proj: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute per-motif truncated-normal posterior constants for ``gaussian_bayes``."""
    K = int(params.lengths.shape[0])
    wh_arr = np.broadcast_to(np.asarray(w_hyp_inv_s2, dtype=np.float64), (K,))
    wp_arr = np.broadcast_to(np.asarray(w_proj_inv_s2, dtype=np.float64), (K,))
    v_post_arr = np.zeros(K, dtype=np.float64)
    inv_v_post_arr = np.zeros(K, dtype=np.float64)
    inv_sqrt_v_post_arr = np.zeros(K, dtype=np.float64)
    prior_const_arr = np.zeros(K, dtype=np.float64)
    mu_inv_tau2_arr = np.zeros(K, dtype=np.float64)
    motif_valid_arr = np.zeros(K, dtype=np.uint8)

    for m in range(K):
        wh_m = float(wh_arr[m])
        wp_m = float(wp_arr[m])
        f_sq = float(params.f_sq_norms[m])
        c_sq = float(params.c_sq_norms[m])
        if (use_hyp and wh_m > 0.0 and f_sq <= 0.0) or (use_proj and wp_m > 0.0 and c_sq <= 0.0):
            continue
        e_prec = wh_m * f_sq + wp_m * c_sq
        if e_prec <= 0.0:
            continue
        mu_m = float(mu_arr[m])
        tau_m = float(sig_arr[m])
        inv_tau2 = 1.0 / (tau_m * tau_m)
        inv_v_post = e_prec + inv_tau2
        v_post = 1.0 / inv_v_post
        v_post_arr[m] = v_post
        inv_v_post_arr[m] = inv_v_post
        inv_sqrt_v_post_arr[m] = math.sqrt(inv_v_post)
        prior_const_arr[m] = (
            0.5 * math.log(v_post * inv_tau2)
            - 0.5 * mu_m * mu_m * inv_tau2
            - float(_log_norm_cdf(mu_m / tau_m))
        )
        mu_inv_tau2_arr[m] = mu_m * inv_tau2
        motif_valid_arr[m] = 1

    return (
        v_post_arr,
        inv_v_post_arr,
        inv_sqrt_v_post_arr,
        prior_const_arr,
        mu_inv_tau2_arr,
        motif_valid_arr,
    )


def precompute_window_t_constants(
    params: EmissionParams,
    mu_arr: np.ndarray,
    sig_arr: np.ndarray,
    w_hyp_inv_s2: float | np.ndarray,
    w_proj_inv_s2: float | np.ndarray,
    use_hyp: bool,
    use_proj: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute per-motif Normal-Inverse-Gamma posterior constants for ``window_t``."""
    K = int(params.lengths.shape[0])
    wh_arr = np.broadcast_to(np.asarray(w_hyp_inv_s2, dtype=np.float64), (K,))
    wp_arr = np.broadcast_to(np.asarray(w_proj_inv_s2, dtype=np.float64), (K,))
    v_post_arr = np.zeros(K, dtype=np.float64)
    inv_v_post_arr = np.zeros(K, dtype=np.float64)
    prior_const_arr = np.zeros(K, dtype=np.float64)
    mu_inv_tau2_arr = np.zeros(K, dtype=np.float64)
    mu2_inv_tau2_arr = np.zeros(K, dtype=np.float64)
    motif_valid_arr = np.zeros(K, dtype=np.uint8)

    for m in range(K):
        wh_m = float(wh_arr[m])
        wp_m = float(wp_arr[m])
        f_sq = float(params.f_sq_norms[m])
        c_sq = float(params.c_sq_norms[m])
        if (use_hyp and wh_m > 0.0 and f_sq <= 0.0) or (use_proj and wp_m > 0.0 and c_sq <= 0.0):
            continue
        e_prec = wh_m * f_sq + wp_m * c_sq
        if e_prec <= 0.0:
            continue
        mu_m = float(mu_arr[m])
        tau_m = float(sig_arr[m])
        inv_tau2 = 1.0 / (tau_m * tau_m)
        inv_v_post = e_prec + inv_tau2
        v_post = 1.0 / inv_v_post
        v_post_arr[m] = v_post
        inv_v_post_arr[m] = inv_v_post
        prior_const_arr[m] = 0.5 * math.log(v_post * inv_tau2) - float(_log_norm_cdf(mu_m / tau_m))
        mu_inv_tau2_arr[m] = mu_m * inv_tau2
        mu2_inv_tau2_arr[m] = mu_m * mu_m * inv_tau2
        motif_valid_arr[m] = 1

    return (
        v_post_arr,
        inv_v_post_arr,
        prior_const_arr,
        mu_inv_tau2_arr,
        mu2_inv_tau2_arr,
        motif_valid_arr,
    )


@numba.njit(cache=True, nogil=True)
def _score_matrix_window_t(
    attr: np.ndarray,
    obs_attr: np.ndarray,
    hyp_sq: np.ndarray,
    obs_sq: np.ndarray,
    base_idx: np.ndarray,
    lengths: np.ndarray,
    templates: np.ndarray,
    contrib_templates: np.ndarray,
    log_pwms: np.ndarray,
    f_sq_norms: np.ndarray,
    c_sq_norms: np.ndarray,
    alpha_mu: np.ndarray,
    alpha_sigma: np.ndarray,
    sigma2_hyp: float,
    sigma2_proj: float,
    nu: float,
    m_w_proj: np.ndarray,
    m_w_hyp: np.ndarray,
    bg_w_proj: float,
    bg_w_hyp: float,
    seq_weight: float,
    allow_negative_alpha: bool,
    min_alpha: float,
    scores: np.ndarray,
    alphas: np.ndarray,
) -> None:
    """Exact multivariate window Student-t marginal log-emission over (alpha > 0, window scale)."""
    K = lengths.shape[0]
    N = attr.shape[1]
    inv_s2_hyp = 1.0 / sigma2_hyp
    inv_s2_proj = 1.0 / sigma2_proj
    norm_hyp_1 = -1.5 * (_LOG2PI + math.log(sigma2_hyp))
    norm_proj_1 = -0.5 * (_LOG2PI + math.log(sigma2_proj))
    bg_norm_1 = bg_w_hyp * norm_hyp_1 + bg_w_proj * norm_proj_1
    bg_wh_inv_s2 = bg_w_hyp * inv_s2_hyp
    bg_wp_inv_s2 = bg_w_proj * inv_s2_proj
    bg_use_hyp = bg_w_hyp > 0.0
    bg_use_proj = bg_w_proj > 0.0
    neg_inf = -np.inf

    cs_hyp = np.empty(N + 1, dtype=np.float64)
    cs_proj = np.empty(N + 1, dtype=np.float64)
    cs_hyp[0] = 0.0
    cs_proj[0] = 0.0
    for i in range(N):
        cs_hyp[i + 1] = cs_hyp[i] + hyp_sq[i]
        cs_proj[i + 1] = cs_proj[i] + obs_sq[i]

    a0 = attr[0]
    a1 = attr[1]
    a2 = attr[2]
    a3 = attr[3]

    any_proj = bg_use_proj
    for m in range(K):
        if m_w_proj[m] > 0.0:
            any_proj = True
            break

    p0 = np.zeros(N, dtype=np.float64)
    p1 = np.zeros(N, dtype=np.float64)
    p2 = np.zeros(N, dtype=np.float64)
    p3 = np.zeros(N, dtype=np.float64)
    if any_proj:
        for i in range(N):
            b = base_idx[i]
            v = obs_attr[i]
            if b == 0:
                p0[i] = v
            elif b == 1:
                p1[i] = v
            elif b == 2:
                p2[i] = v
            else:
                p3[i] = v

    inner_hyp_buf = np.empty(N, dtype=np.float64)
    inner_proj_buf = np.empty(N, dtype=np.float64)
    log_seq_buf = np.empty(N, dtype=np.float64)
    use_seq = seq_weight > 0.0

    for m in range(K):
        L = lengths[m]
        if L > N:
            continue

        w_p = m_w_proj[m]
        w_h = m_w_hyp[m]
        use_hyp = w_h > 0.0
        use_proj = w_p > 0.0

        f_sq = f_sq_norms[m]
        c_sq = c_sq_norms[m]
        if (use_hyp and f_sq <= 0.0) or (use_proj and c_sq <= 0.0):
            for start in range(N - L + 1):
                scores[m, start] = neg_inf
                alphas[m, start] = 0.0
            continue

        e_prec = w_h * f_sq * inv_s2_hyp + w_p * c_sq * inv_s2_proj
        if e_prec <= 0.0:
            for start in range(N - L + 1):
                scores[m, start] = neg_inf
                alphas[m, start] = 0.0
            continue

        mu_m = alpha_mu[m]
        tau_m = alpha_sigma[m]
        inv_tau2 = 1.0 / (tau_m * tau_m)
        inv_v_post = e_prec + inv_tau2
        v_post = 1.0 / inv_v_post
        prior_const = 0.5 * math.log(v_post * inv_tau2) - _log_norm_cdf(mu_m / tau_m)
        bg_norm_window = L * bg_norm_1
        mu_inv_tau2 = mu_m * inv_tau2
        mu2_inv_tau2 = mu_m * mu_m * inv_tau2
        w_hyp_inv_s2 = w_h * inv_s2_hyp
        w_proj_inv_s2 = w_p * inv_s2_proj
        d_win = (3.0 * w_h + 1.0 * w_p) * L
        half_nu_d = 0.5 * (nu + d_win)
        inv_nu_d = 1.0 / (nu + d_win)
        n_valid = N - L + 1

        if use_hyp:
            _sliding_dot4_f64(a0, a1, a2, a3, templates[m], L, n_valid, inner_hyp_buf)
        if use_proj:
            _sliding_dot4_f64(p0, p1, p2, p3, contrib_templates[m], L, n_valid, inner_proj_buf)

        if use_seq:
            for start in range(n_valid):
                log_seq_buf[start] = 0.0
            for pos in range(L):
                lp0 = log_pwms[m, 0, pos]
                lp1 = log_pwms[m, 1, pos]
                lp2 = log_pwms[m, 2, pos]
                lp3 = log_pwms[m, 3, pos]
                for start in range(n_valid):
                    b = base_idx[start + pos]
                    if b == 0:
                        log_seq_buf[start] += lp0
                    elif b == 1:
                        log_seq_buf[start] += lp1
                    elif b == 2:
                        log_seq_buf[start] += lp2
                    else:
                        log_seq_buf[start] += lp3

        for start in range(n_valid):
            ih = inner_hyp_buf[start] if use_hyp else 0.0
            ip = inner_proj_buf[start] if use_proj else 0.0
            s_prec = w_hyp_inv_s2 * ih + w_proj_inv_s2 * ip
            alpha_map = v_post * (s_prec + mu_inv_tau2)
            alphas[m, start] = alpha_map

            if not allow_negative_alpha:
                if (use_hyp and ih <= 0.0) or (use_proj and ip <= 0.0) or alpha_map <= 0.0:
                    scores[m, start] = neg_inf
                    continue
            if min_alpha > 0.0 and alpha_map < min_alpha:
                scores[m, start] = neg_inf
                continue

            sq_hyp_win = (cs_hyp[start + L] - cs_hyp[start]) if (use_hyp or bg_use_hyp) else 0.0
            sq_proj_win = (
                (cs_proj[start + L] - cs_proj[start]) if (use_proj or bg_use_proj) else 0.0
            )
            q0 = w_hyp_inv_s2 * sq_hyp_win + w_proj_inv_s2 * sq_proj_win
            if q0 < 0.0:
                q0 = 0.0
            q1 = q0 + mu2_inv_tau2 - alpha_map * alpha_map * inv_v_post
            if q1 < 0.0:
                q1 = 0.0
            s_post = math.sqrt((nu + q1) * inv_nu_d * v_post)
            bg_attr_win = bg_norm_window - 0.5 * (
                bg_wh_inv_s2 * sq_hyp_win + bg_wp_inv_s2 * sq_proj_win
            )
            llr_attr = (
                prior_const
                - half_nu_d * math.log((nu + q1) / (nu + q0))
                + _log_norm_cdf(alpha_map / s_post)
            )
            ls = log_seq_buf[start] if use_seq else 0.0
            scores[m, start] = seq_weight * ls + bg_attr_win + llr_attr


@numba.njit(cache=True, nogil=True)
def _score_matrix_gaussian_bayes(
    attr: np.ndarray,
    obs_attr: np.ndarray,
    hyp_sq: np.ndarray,
    obs_sq: np.ndarray,
    base_idx: np.ndarray,
    lengths: np.ndarray,
    templates: np.ndarray,
    contrib_templates: np.ndarray,
    log_pwms: np.ndarray,
    f_sq_norms: np.ndarray,
    c_sq_norms: np.ndarray,
    alpha_mu: np.ndarray,
    alpha_sigma: np.ndarray,
    sigma2_hyp: float,
    sigma2_proj: float,
    m_w_proj: np.ndarray,
    m_w_hyp: np.ndarray,
    bg_w_proj: float,
    bg_w_hyp: float,
    seq_weight: float,
    allow_negative_alpha: bool,
    min_alpha: float,
    scores: np.ndarray,
    alphas: np.ndarray,
) -> None:
    """Exact shared-variance marginal log-emission under ``alpha ~ N_+(mu_m, tau_m^2)``."""
    K = lengths.shape[0]
    N = attr.shape[1]
    inv_s2_hyp = 1.0 / sigma2_hyp
    inv_s2_proj = 1.0 / sigma2_proj
    norm_hyp_1 = -1.5 * (_LOG2PI + math.log(sigma2_hyp))
    norm_proj_1 = -0.5 * (_LOG2PI + math.log(sigma2_proj))
    bg_norm_1 = bg_w_hyp * norm_hyp_1 + bg_w_proj * norm_proj_1
    bg_wh_inv_s2 = bg_w_hyp * inv_s2_hyp
    bg_wp_inv_s2 = bg_w_proj * inv_s2_proj
    bg_use_hyp = bg_w_hyp > 0.0
    bg_use_proj = bg_w_proj > 0.0
    neg_inf = -np.inf

    cs_hyp = np.empty(N + 1, dtype=np.float64)
    cs_proj = np.empty(N + 1, dtype=np.float64)
    cs_hyp[0] = 0.0
    cs_proj[0] = 0.0
    for i in range(N):
        cs_hyp[i + 1] = cs_hyp[i] + hyp_sq[i]
        cs_proj[i + 1] = cs_proj[i] + obs_sq[i]

    a0 = attr[0]
    a1 = attr[1]
    a2 = attr[2]
    a3 = attr[3]

    any_proj = bg_use_proj
    for m in range(K):
        if m_w_proj[m] > 0.0:
            any_proj = True
            break

    p0 = np.zeros(N, dtype=np.float64)
    p1 = np.zeros(N, dtype=np.float64)
    p2 = np.zeros(N, dtype=np.float64)
    p3 = np.zeros(N, dtype=np.float64)
    if any_proj:
        for i in range(N):
            b = base_idx[i]
            v = obs_attr[i]
            if b == 0:
                p0[i] = v
            elif b == 1:
                p1[i] = v
            elif b == 2:
                p2[i] = v
            else:
                p3[i] = v

    inner_hyp_buf = np.empty(N, dtype=np.float64)
    inner_proj_buf = np.empty(N, dtype=np.float64)
    log_seq_buf = np.empty(N, dtype=np.float64)
    use_seq = seq_weight > 0.0

    for m in range(K):
        L = lengths[m]
        if L > N:
            continue

        w_p = m_w_proj[m]
        w_h = m_w_hyp[m]
        use_hyp = w_h > 0.0
        use_proj = w_p > 0.0

        f_sq = f_sq_norms[m]
        c_sq = c_sq_norms[m]
        if (use_hyp and f_sq <= 0.0) or (use_proj and c_sq <= 0.0):
            for start in range(N - L + 1):
                scores[m, start] = neg_inf
                alphas[m, start] = 0.0
            continue

        e_prec = w_h * f_sq * inv_s2_hyp + w_p * c_sq * inv_s2_proj
        if e_prec <= 0.0:
            for start in range(N - L + 1):
                scores[m, start] = neg_inf
                alphas[m, start] = 0.0
            continue

        mu_m = alpha_mu[m]
        tau_m = alpha_sigma[m]
        inv_tau2 = 1.0 / (tau_m * tau_m)
        inv_v_post = e_prec + inv_tau2
        v_post = 1.0 / inv_v_post
        inv_sqrt_v_post = math.sqrt(inv_v_post)
        prior_const = (
            0.5 * math.log(v_post * inv_tau2)
            - 0.5 * mu_m * mu_m * inv_tau2
            - _log_norm_cdf(mu_m / tau_m)
        )
        bg_norm_window = L * bg_norm_1
        mu_inv_tau2 = mu_m * inv_tau2
        w_hyp_inv_s2 = w_h * inv_s2_hyp
        w_proj_inv_s2 = w_p * inv_s2_proj
        n_valid = N - L + 1

        if use_hyp:
            _sliding_dot4_f64(a0, a1, a2, a3, templates[m], L, n_valid, inner_hyp_buf)
        if use_proj:
            _sliding_dot4_f64(p0, p1, p2, p3, contrib_templates[m], L, n_valid, inner_proj_buf)

        if use_seq:
            for start in range(n_valid):
                log_seq_buf[start] = 0.0
            for pos in range(L):
                lp0 = log_pwms[m, 0, pos]
                lp1 = log_pwms[m, 1, pos]
                lp2 = log_pwms[m, 2, pos]
                lp3 = log_pwms[m, 3, pos]
                for start in range(n_valid):
                    b = base_idx[start + pos]
                    if b == 0:
                        log_seq_buf[start] += lp0
                    elif b == 1:
                        log_seq_buf[start] += lp1
                    elif b == 2:
                        log_seq_buf[start] += lp2
                    else:
                        log_seq_buf[start] += lp3

        for start in range(n_valid):
            ih = inner_hyp_buf[start] if use_hyp else 0.0
            ip = inner_proj_buf[start] if use_proj else 0.0
            s_prec = w_hyp_inv_s2 * ih + w_proj_inv_s2 * ip
            alpha_map = v_post * (s_prec + mu_inv_tau2)
            alphas[m, start] = alpha_map

            if not allow_negative_alpha:
                if (use_hyp and ih <= 0.0) or (use_proj and ip <= 0.0) or alpha_map <= 0.0:
                    scores[m, start] = neg_inf
                    continue
            if min_alpha > 0.0 and alpha_map < min_alpha:
                scores[m, start] = neg_inf
                continue

            sq_hyp_win = (cs_hyp[start + L] - cs_hyp[start]) if bg_use_hyp else 0.0
            sq_proj_win = (cs_proj[start + L] - cs_proj[start]) if bg_use_proj else 0.0
            bg_attr_win = bg_norm_window - 0.5 * (
                bg_wh_inv_s2 * sq_hyp_win + bg_wp_inv_s2 * sq_proj_win
            )
            llr_attr = (
                prior_const
                + 0.5 * alpha_map * alpha_map * inv_v_post
                + _log_norm_cdf(alpha_map * inv_sqrt_v_post)
            )
            ls = log_seq_buf[start] if use_seq else 0.0
            scores[m, start] = seq_weight * ls + bg_attr_win + llr_attr


@numba.njit(cache=True, nogil=True)
def _score_matrix_student_t(
    attr: np.ndarray,
    obs_attr: np.ndarray,
    hyp_sq: np.ndarray,
    obs_sq: np.ndarray,
    base_idx: np.ndarray,
    lengths: np.ndarray,
    templates: np.ndarray,
    contrib_templates: np.ndarray,
    col_hyp_sq: np.ndarray,
    col_proj_sq: np.ndarray,
    log_pwms: np.ndarray,
    f_sq_norms: np.ndarray,
    c_sq_norms: np.ndarray,
    alpha_mu: np.ndarray,
    alpha_sigma: np.ndarray,
    s0_sq_hyp: float,
    s0_sq_proj: float,
    nu: float,
    w_proj: float,
    w_hyp: float,
    seq_weight: float,
    allow_negative_alpha: bool,
    min_alpha: float,
    scores: np.ndarray,
    alphas: np.ndarray,
) -> None:
    """Per-position multivariate Student-t emission with Log-Normal prior on ``alpha > 0``."""
    K = lengths.shape[0]
    N = attr.shape[1]
    max_len = templates.shape[2]
    if max_len == 0:
        return

    nu_s0_hyp = nu * s0_sq_hyp
    nu_s0_proj = nu * s0_sq_proj
    wt_hyp = w_hyp * 0.5 * (nu + 3.0)
    wt_proj = w_proj * 0.5 * (nu + 1.0)
    c_hyp_1 = _student_t_const(nu, 3.0, s0_sq_hyp) if w_hyp > 0.0 else 0.0
    c_proj_1 = _student_t_const(nu, 1.0, s0_sq_proj) if w_proj > 0.0 else 0.0

    c_hyp_buf = np.empty(max_len, dtype=np.float64)
    c_proj_buf = np.empty(max_len, dtype=np.float64)

    for m in range(K):
        L = lengths[m]
        if L > N:
            continue

        f_sq = f_sq_norms[m]
        c_sq = c_sq_norms[m]
        if (w_hyp > 0.0 and f_sq <= 0.0) or (w_proj > 0.0 and c_sq <= 0.0):
            continue

        e_eff = w_hyp * f_sq / s0_sq_hyp + w_proj * c_sq / s0_sq_proj
        if e_eff <= 0.0:
            continue

        mu_u = alpha_mu[m]
        sig_u = alpha_sigma[m]
        sig_u2 = sig_u * sig_u
        inv_sig_u2 = 1.0 / sig_u2
        u_lo = mu_u - 12.0
        u_hi = mu_u + 12.0
        norm_const_win = L * (w_hyp * c_hyp_1 + w_proj * c_proj_1)
        n_valid = N - L + 1

        for start in range(n_valid):
            inner_hyp = 0.0
            inner_proj = 0.0
            log_seq = 0.0

            for pos in range(L):
                idx = start + pos
                base = base_idx[idx]
                log_seq += log_pwms[m, base, pos]
                if w_proj > 0.0:
                    cp = obs_attr[idx] * contrib_templates[m, base, pos]
                    c_proj_buf[pos] = cp
                    inner_proj += cp
                if w_hyp > 0.0:
                    ch_dot = 0.0
                    for ch in range(4):
                        ch_dot += attr[ch, idx] * templates[m, ch, pos]
                    c_hyp_buf[pos] = ch_dot
                    inner_hyp += ch_dot

            s_eff = w_hyp * inner_hyp / s0_sq_hyp + w_proj * inner_proj / s0_sq_proj
            alpha_mle = s_eff / e_eff

            if not allow_negative_alpha:
                if (
                    (w_hyp > 0.0 and inner_hyp <= 0.0)
                    or (w_proj > 0.0 and inner_proj <= 0.0)
                    or alpha_mle <= 0.0
                ):
                    alphas[m, start] = alpha_mle
                    continue

            alpha_floor = 1e-4 * math.exp(mu_u)
            u = math.log(alpha_mle if alpha_mle > alpha_floor else alpha_floor)
            if u < mu_u - 8.0:
                u = mu_u - 8.0
            elif u > mu_u + 8.0:
                u = mu_u + 8.0

            # Damped 1-D Newton iterations in u = log(alpha)
            for _it in range(6):
                alpha = math.exp(u)
                grad_lik = 0.0
                neg_hess_lik = 0.0

                for pos in range(L):
                    idx = start + pos
                    if w_hyp > 0.0:
                        g_c, h_c = _student_t_col_grad_hess(
                            hyp_sq[idx],
                            col_hyp_sq[m, pos],
                            c_hyp_buf[pos],
                            alpha,
                            nu_s0_hyp,
                            wt_hyp,
                        )
                        grad_lik += g_c
                        neg_hess_lik += h_c
                    if w_proj > 0.0:
                        g_c, h_c = _student_t_col_grad_hess(
                            obs_sq[idx],
                            col_proj_sq[m, pos],
                            c_proj_buf[pos],
                            alpha,
                            nu_s0_proj,
                            wt_proj,
                        )
                        grad_lik += g_c
                        neg_hess_lik += h_c

                grad = grad_lik - (u - mu_u) * inv_sig_u2
                curv = (neg_hess_lik if neg_hess_lik > 0.0 else 0.0) + inv_sig_u2
                step = grad / curv
                if step > 1.5:
                    step = 1.5
                elif step < -1.5:
                    step = -1.5
                u = u + step
                if u < u_lo:
                    u = u_lo
                elif u > u_hi:
                    u = u_hi
                if abs(step) < 1e-6:
                    break

            alpha_hat = math.exp(u)
            alphas[m, start] = alpha_hat

            if min_alpha > 0.0 and alpha_hat < min_alpha:
                continue

            log_lik = norm_const_win
            h_lik = 0.0
            for pos in range(L):
                idx = start + pos
                if w_hyp > 0.0:
                    ll_c, h_c = _student_t_col_lik_hess(
                        hyp_sq[idx],
                        col_hyp_sq[m, pos],
                        c_hyp_buf[pos],
                        alpha_hat,
                        nu_s0_hyp,
                        wt_hyp,
                    )
                    log_lik += ll_c
                    h_lik += h_c
                if w_proj > 0.0:
                    ll_c, h_c = _student_t_col_lik_hess(
                        obs_sq[idx],
                        col_proj_sq[m, pos],
                        c_proj_buf[pos],
                        alpha_hat,
                        nu_s0_proj,
                        wt_proj,
                    )
                    log_lik += ll_c
                    h_lik += h_c

            if h_lik < 0.0:
                h_lik = 0.0
            du = u - mu_u
            prior_pen = -0.5 * du * du * inv_sig_u2
            occam_pen = -0.5 * math.log1p(sig_u2 * h_lik)
            scores[m, start] = seq_weight * log_seq + log_lik + prior_pen + occam_pen
