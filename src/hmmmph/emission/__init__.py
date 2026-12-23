"""Emission score computation: PWM log-scores, CWM inner products, and score matrices."""

from hmmmph.emission.gaussian import (
    _sliding_inner,
    _sliding_sq_sum,
    _sliding_sq_sums_by_length,
    background_score_track,
    motif_score_track,
)
from hmmmph.emission.models import (
    _background_track_gaussian_bayes,
    _background_track_student_t,
    _log_norm_cdf,
    _score_matrix_gaussian_bayes,
    _score_matrix_student_t,
    precompute_gaussian_bayes_constants,
)
from hmmmph.emission.params import (
    _LOG2PI,
    VALID_ATTR_MODES,
    VALID_EMISSION_MODELS,
    EmissionParams,
    _normalize_cap_len,
    _resolve_attr_weights,
    information_content,
    make_emission_params,
    normalize_bg_freqs,
    resolve_alpha_priors,
    resolve_emission_params,
    resolve_sigma2_scales,
    smooth_pwm,
    template_from_pwm,
)
from hmmmph.emission.scoring import score_matrix, score_matrix_arrays

__all__ = [
    "_LOG2PI",
    "_background_track_gaussian_bayes",
    "_background_track_student_t",
    "_log_norm_cdf",
    "_normalize_cap_len",
    "_resolve_attr_weights",
    "_score_matrix_gaussian_bayes",
    "_score_matrix_student_t",
    "_sliding_inner",
    "_sliding_sq_sum",
    "_sliding_sq_sums_by_length",
    "EmissionParams",
    "VALID_ATTR_MODES",
    "VALID_EMISSION_MODELS",
    "background_score_track",
    "information_content",
    "make_emission_params",
    "motif_score_track",
    "normalize_bg_freqs",
    "precompute_gaussian_bayes_constants",
    "resolve_alpha_priors",
    "resolve_emission_params",
    "resolve_sigma2_scales",
    "score_matrix",
    "score_matrix_arrays",
    "smooth_pwm",
    "template_from_pwm",
]
