"""Top-level emission score matrix precomputation across all models and background modes."""

from __future__ import annotations

import numpy as np

from hmmmph.emission.gaussian import (
    _score_matrix_gaussian,
    _sliding_sq_sums_by_length,
    background_score_track,
)
from hmmmph.emission.models import (
    _background_track_gaussian_bayes,
    _background_track_student_t,
    _prep_seq_stats,
    _score_matrix_gaussian_bayes,
    _score_matrix_student_t,
    _score_matrix_window_t,
)
from hmmmph.emission.params import (
    _LOG2PI,
    VALID_EMISSION_MODELS,
    EmissionParams,
    _normalize_cap_len,
    _resolve_attr_weights,
    _resolve_motif_attr_weights,
    normalize_bg_freqs,
    resolve_alpha_priors,
    resolve_emission_params,
    resolve_sigma2_scales,
)
from hmmmph.types import AttributionMap, Motif


def _fill_background_rows(
    scores: np.ndarray,
    K: int,
    two_state_bg: bool,
    emission_model: str,
    *,
    attr_f64: np.ndarray | None,
    hyp_sq: np.ndarray | None,
    obs_sq: np.ndarray | None,
    base_idx: np.ndarray,
    bg_log_freqs: np.ndarray,
    s2_hyp: float,
    s2_proj: float,
    s2_quiet_hyp: float,
    s2_quiet_proj: float,
    w_proj: float,
    w_hyp: float,
    seq_weight: float,
    student_t_df: float,
) -> None:
    """Populate the 1 (single-state) or 2 (quiet/active) background rows of *scores*."""
    scales = (
        [(K, s2_quiet_hyp, s2_quiet_proj), (K + 1, s2_hyp, s2_proj)]
        if two_state_bg
        else [(K, s2_hyp, s2_proj)]
    )
    for row, sh, sp in scales:
        if emission_model == "gaussian":
            assert attr_f64 is not None
            scores[row] = background_score_track(
                attr_f64, base_idx, bg_log_freqs, sh, seq_weight=seq_weight
            )
        elif emission_model in ("gaussian_bayes", "window_t"):
            assert hyp_sq is not None and obs_sq is not None
            scores[row] = _background_track_gaussian_bayes(
                hyp_sq, obs_sq, base_idx, bg_log_freqs, sh, sp, w_proj, w_hyp, seq_weight
            )
        else:
            assert hyp_sq is not None and obs_sq is not None
            scores[row] = _background_track_student_t(
                hyp_sq,
                obs_sq,
                base_idx,
                bg_log_freqs,
                sh,
                sp,
                student_t_df,
                w_proj,
                w_hyp,
                seq_weight,
            )


def score_matrix_arrays(
    attr: np.ndarray,
    base_idx: np.ndarray,
    motifs: list[Motif],
    sigma2: float | np.ndarray,
    sigma2_bg: float,
    bg_freqs: np.ndarray | None = None,
    emission_params: EmissionParams | None = None,
    *,
    pwm_pseudocount: float = 1.0,
    seq_weight: float = 1.0,
    seq_weight_cap_len: float | None = None,
    allow_negative_alpha: bool = False,
    min_alpha: float = 0.0,
    emission_model: str = "gaussian",
    attr_mode: str = "hypothetical",
    alpha_mu: float | np.ndarray | None = None,
    alpha_sigma: float | np.ndarray | None = None,
    student_t_df: float = 4.0,
    window_t_df: float = 12.0,
    hybrid_proj_weight: float = 0.5,
    short_motif_max_len: int = 5,
    sigma2_bg_proj: float | None = None,
    two_state_bg: bool = False,
    sigma2_bg_quiet: float | None = None,
    sigma2_bg_quiet_proj: float | None = None,
    out_scores: np.ndarray | None = None,
    out_alphas: np.ndarray | None = None,
    scratch: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Array-native emission score computation supporting reusable scratch buffers."""
    if seq_weight < 0.0:
        raise ValueError(f"seq_weight must be non-negative; got {seq_weight}")
    cap_len = _normalize_cap_len(seq_weight_cap_len)
    if emission_model not in VALID_EMISSION_MODELS:
        raise ValueError(
            f"emission_model must be one of {VALID_EMISSION_MODELS}; got {emission_model!r}"
        )
    if student_t_df <= 0.0:
        raise ValueError(f"student_t_df must be positive; got {student_t_df}")
    if window_t_df <= 0.0:
        raise ValueError(f"window_t_df must be positive; got {window_t_df}")
    if attr_mode == "adaptive" and emission_model not in ("window_t", "gaussian_bayes"):
        raise ValueError(
            "attr_mode='adaptive' is supported only for emission_model='window_t' "
            f"or 'gaussian_bayes'; got {emission_model!r}"
        )

    w_proj, w_hyp = _resolve_attr_weights(attr_mode, hybrid_proj_weight)

    K = len(motifs)
    N = int(attr.shape[1])
    bg_arr = normalize_bg_freqs(bg_freqs)
    bg_log_freqs = np.log(np.clip(bg_arr, 1e-9, 1.0))

    n_bg_rows = 2 if two_state_bg else 1
    if out_scores is not None:
        scores = out_scores
        if emission_model not in ("gaussian_bayes", "window_t"):
            scores.fill(-np.inf)
    else:
        scores = np.full((K + n_bg_rows, N), -np.inf, dtype=np.float64)

    if out_alphas is not None:
        alphas = out_alphas
        if emission_model not in ("gaussian_bayes", "window_t"):
            alphas.fill(0.0)
    else:
        alphas = np.zeros((K, N), dtype=np.float64)

    s2_hyp, s2_proj, s2_quiet_hyp, s2_quiet_proj = resolve_sigma2_scales(
        sigma2_bg, sigma2_bg_proj, sigma2_bg_quiet, sigma2_bg_quiet_proj
    )

    if emission_model == "gaussian":
        attr_f64 = np.asarray(attr, dtype=np.float64)
        base_i64 = np.asarray(base_idx, dtype=np.int64)
        _fill_background_rows(
            scores,
            K,
            two_state_bg,
            emission_model,
            attr_f64=attr_f64,
            hyp_sq=None,
            obs_sq=None,
            base_idx=base_i64,
            bg_log_freqs=bg_log_freqs,
            s2_hyp=s2_hyp,
            s2_proj=s2_proj,
            s2_quiet_hyp=s2_quiet_hyp,
            s2_quiet_proj=s2_quiet_proj,
            w_proj=w_proj,
            w_hyp=w_hyp,
            seq_weight=seq_weight,
            student_t_df=student_t_df,
        )
        if K == 0:
            return scores, alphas

        sigma2_arr = np.broadcast_to(np.asarray(sigma2, dtype=float), (K,))
        params = resolve_emission_params(motifs, emission_params, bg_arr, pwm_pseudocount, cap_len)
        sq_sums_by_length = _sliding_sq_sums_by_length(attr_f64, params.unique_lengths)
        _score_matrix_gaussian(
            attr_f64,
            base_i64,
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
            float(seq_weight),
            bool(allow_negative_alpha),
            float(min_alpha),
        )
        return scores, alphas

    # Shared precomputations for gaussian_bayes and student_t
    if scratch is not None:
        obs_attr, obs_sq, hyp_sq = scratch
    else:
        obs_attr = np.empty(N, dtype=np.float64)
        obs_sq = np.empty(N, dtype=np.float64)
        hyp_sq = np.empty(N, dtype=np.float64)

    _prep_seq_stats(attr, base_idx, obs_attr, obs_sq, hyp_sq)
    _fill_background_rows(
        scores,
        K,
        two_state_bg,
        emission_model,
        attr_f64=None,
        hyp_sq=hyp_sq,
        obs_sq=obs_sq,
        base_idx=base_idx,
        bg_log_freqs=bg_log_freqs,
        s2_hyp=s2_hyp,
        s2_proj=s2_proj,
        s2_quiet_hyp=s2_quiet_hyp,
        s2_quiet_proj=s2_quiet_proj,
        w_proj=w_proj,
        w_hyp=w_hyp,
        seq_weight=seq_weight,
        student_t_df=student_t_df,
    )
    if K == 0:
        return scores, alphas

    params = resolve_emission_params(motifs, emission_params, bg_arr, pwm_pseudocount, cap_len)
    mu_arr, sig_arr = resolve_alpha_priors(K, emission_model, alpha_mu, alpha_sigma)
    m_w_proj, m_w_hyp, bg_w_proj, bg_w_hyp = _resolve_motif_attr_weights(
        params.lengths, attr_mode, hybrid_proj_weight, short_motif_max_len
    )

    if emission_model == "gaussian_bayes":
        _score_matrix_gaussian_bayes(
            attr,
            obs_attr,
            hyp_sq,
            obs_sq,
            base_idx,
            params.lengths,
            params.templates,
            params.contrib_templates,
            params.log_pwms,
            params.f_sq_norms,
            params.c_sq_norms,
            mu_arr,
            sig_arr,
            s2_hyp,
            s2_proj,
            m_w_proj,
            m_w_hyp,
            bg_w_proj,
            bg_w_hyp,
            float(seq_weight),
            bool(allow_negative_alpha),
            float(min_alpha),
            scores,
            alphas,
        )
    elif emission_model == "window_t":
        _score_matrix_window_t(
            attr,
            obs_attr,
            hyp_sq,
            obs_sq,
            base_idx,
            params.lengths,
            params.templates,
            params.contrib_templates,
            params.log_pwms,
            params.f_sq_norms,
            params.c_sq_norms,
            mu_arr,
            sig_arr,
            s2_hyp,
            s2_proj,
            float(window_t_df),
            m_w_proj,
            m_w_hyp,
            bg_w_proj,
            bg_w_hyp,
            float(seq_weight),
            bool(allow_negative_alpha),
            float(min_alpha),
            scores,
            alphas,
        )
    else:
        _score_matrix_student_t(
            attr,
            obs_attr,
            hyp_sq,
            obs_sq,
            base_idx,
            params.lengths,
            params.templates,
            params.contrib_templates,
            params.col_hyp_sq,
            params.col_proj_sq,
            params.log_pwms,
            params.f_sq_norms,
            params.c_sq_norms,
            mu_arr,
            sig_arr,
            s2_hyp,
            s2_proj,
            float(student_t_df),
            w_proj,
            w_hyp,
            float(seq_weight),
            bool(allow_negative_alpha),
            float(min_alpha),
            scores,
            alphas,
        )

    return scores, alphas


def score_matrix(
    attr_map: AttributionMap,
    motifs: list[Motif],
    sigma2: float | np.ndarray,
    sigma2_bg: float,
    bg_freqs: np.ndarray | None = None,
    emission_params: EmissionParams | None = None,
    *,
    pwm_pseudocount: float = 1.0,
    seq_weight: float = 1.0,
    seq_weight_cap_len: float | None = None,
    allow_negative_alpha: bool = False,
    min_alpha: float = 0.0,
    emission_model: str = "gaussian",
    attr_mode: str = "hypothetical",
    alpha_mu: float | np.ndarray | None = None,
    alpha_sigma: float | np.ndarray | None = None,
    student_t_df: float = 4.0,
    window_t_df: float = 12.0,
    hybrid_proj_weight: float = 0.5,
    short_motif_max_len: int = 5,
    sigma2_bg_proj: float | None = None,
    two_state_bg: bool = False,
    sigma2_bg_quiet: float | None = None,
    sigma2_bg_quiet_proj: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute emission scores for all motifs and background."""
    attr = np.asarray(attr_map.attributions, dtype=np.float64)
    base_idx = attr_map.base_indices().astype(np.int64, copy=False)
    return score_matrix_arrays(
        attr,
        base_idx,
        motifs,
        sigma2,
        sigma2_bg,
        bg_freqs,
        emission_params=emission_params,
        pwm_pseudocount=pwm_pseudocount,
        seq_weight=seq_weight,
        seq_weight_cap_len=seq_weight_cap_len,
        allow_negative_alpha=allow_negative_alpha,
        min_alpha=min_alpha,
        emission_model=emission_model,
        attr_mode=attr_mode,
        alpha_mu=alpha_mu,
        alpha_sigma=alpha_sigma,
        student_t_df=student_t_df,
        window_t_df=window_t_df,
        hybrid_proj_weight=hybrid_proj_weight,
        short_motif_max_len=short_motif_max_len,
        sigma2_bg_proj=sigma2_bg_proj,
        two_state_bg=two_state_bg,
        sigma2_bg_quiet=sigma2_bg_quiet,
        sigma2_bg_quiet_proj=sigma2_bg_quiet_proj,
    )
