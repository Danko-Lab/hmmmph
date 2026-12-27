"""Packed emission parameters, PWM smoothing, SGEMM bucket packing, and shared config helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hmmmph.types import Motif

_LOG2PI = float(np.log(2.0 * np.pi))
_INV_SQRT2 = 1.0 / math.sqrt(2.0)

VALID_EMISSION_MODELS = ("gaussian", "gaussian_bayes", "window_t", "student_t")
VALID_ATTR_MODES = ("hypothetical", "projected", "hybrid", "adaptive")


@dataclass(frozen=True)
class EmissionParams:
    """Packed motif arrays for compiled Numba emission kernels and SGEMM buckets."""

    lengths: np.ndarray
    unique_lengths: np.ndarray
    group_idx_by_motif: np.ndarray
    templates: np.ndarray
    contrib_templates: np.ndarray
    log_pwms: np.ndarray
    f_sq_norms: np.ndarray
    c_sq_norms: np.ndarray
    col_hyp_sq: np.ndarray
    col_proj_sq: np.ndarray
    bg_freqs: np.ndarray
    pwm_pseudocount: float
    log_pwms_t: np.ndarray
    sgemm_motif_order: np.ndarray
    sgemm_bucket_k_offsets: np.ndarray
    sgemm_bucket_L: np.ndarray
    sgemm_bucket_w_offsets: np.ndarray
    sgemm_W_hyp: np.ndarray
    sgemm_W_proj: np.ndarray
    seq_weight_cap_len: float | None = None


def normalize_bg_freqs(bg_freqs: np.ndarray | None) -> np.ndarray:
    """Return a normalized 4-element float64 background base-frequency vector."""
    if bg_freqs is None:
        return np.full(4, 0.25, dtype=np.float64)
    bg = np.asarray(bg_freqs, dtype=np.float64)
    return bg / bg.sum()


def _normalize_cap_len(seq_weight_cap_len: float | None) -> float | None:
    """Normalize *seq_weight_cap_len* so ``None`` or ``<= 0`` disables capping."""
    if seq_weight_cap_len is None or seq_weight_cap_len <= 0.0:
        return None
    return float(seq_weight_cap_len)


def _resolve_attr_weights(attr_mode: str, hybrid_proj_weight: float) -> tuple[float, float]:
    """Return ``(w_proj, w_hyp)`` background channel weights for *attr_mode*."""
    if attr_mode not in VALID_ATTR_MODES:
        raise ValueError(f"attr_mode must be one of {VALID_ATTR_MODES}; got {attr_mode!r}")
    if attr_mode == "hypothetical":
        return 0.0, 1.0
    if attr_mode == "projected":
        return 1.0, 0.0
    if not (0.0 < hybrid_proj_weight < 1.0):
        raise ValueError(f"hybrid_proj_weight must be strictly in (0, 1); got {hybrid_proj_weight}")
    if attr_mode == "adaptive":
        return 1.0, 0.0
    return float(hybrid_proj_weight), 1.0 - float(hybrid_proj_weight)


def _resolve_motif_attr_weights(
    lengths: np.ndarray,
    attr_mode: str,
    hybrid_proj_weight: float,
    short_motif_max_len: int = 5,
    *,
    is_projected_scalar: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return ``(m_w_proj, m_w_hyp, bg_w_proj, bg_w_hyp)`` for uniform or ``adaptive`` modes.

    In ``adaptive`` mode, the shared background uses projected attributions ``(1.0, 0.0)``
    while motifs with ``length <= short_motif_max_len`` use 4-channel ``hybrid`` weights
    ``(hybrid_proj_weight, 1 - hybrid_proj_weight)`` when full 4-channel attributions are
    available (automatically falling back to ``projected`` on 1-channel inputs).
    """
    bg_w_proj, bg_w_hyp = _resolve_attr_weights(attr_mode, hybrid_proj_weight)
    K = int(lengths.shape[0])
    if attr_mode != "adaptive":
        return (
            np.full(K, bg_w_proj, dtype=np.float64),
            np.full(K, bg_w_hyp, dtype=np.float64),
            bg_w_proj,
            bg_w_hyp,
        )
    if short_motif_max_len < 0:
        raise ValueError(f"short_motif_max_len must be non-negative; got {short_motif_max_len}")
    m_w_proj = np.ones(K, dtype=np.float64)
    m_w_hyp = np.zeros(K, dtype=np.float64)
    if not is_projected_scalar and short_motif_max_len > 0 and K > 0:
        short_mask = lengths <= int(short_motif_max_len)
        m_w_proj[short_mask] = float(hybrid_proj_weight)
        m_w_hyp[short_mask] = 1.0 - float(hybrid_proj_weight)
    return m_w_proj, m_w_hyp, 1.0, 0.0


def resolve_sigma2_scales(
    sigma2_bg: float,
    sigma2_bg_proj: float | None = None,
    sigma2_bg_quiet: float | None = None,
    sigma2_bg_quiet_proj: float | None = None,
) -> tuple[float, float, float, float]:
    """Resolve ``(s2_hyp, s2_proj, s2_quiet_hyp, s2_quiet_proj)`` background variances."""
    s2_hyp = float(sigma2_bg)
    s2_proj = float(sigma2_bg if sigma2_bg_proj is None else sigma2_bg_proj)
    s2_quiet_hyp = float(s2_hyp if sigma2_bg_quiet is None else sigma2_bg_quiet)
    s2_quiet_proj = float(
        (s2_proj * (s2_quiet_hyp / s2_hyp) if s2_hyp > 0 else s2_proj)
        if sigma2_bg_quiet_proj is None
        else sigma2_bg_quiet_proj
    )
    return s2_hyp, s2_proj, s2_quiet_hyp, s2_quiet_proj


def resolve_alpha_priors(
    K: int,
    emission_model: str,
    alpha_mu: float | np.ndarray | None,
    alpha_sigma: float | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Broadcast and validate per-motif ``(alpha_mu, alpha_sigma)`` prior arrays."""
    mu_default, sig_default = (
        (1.0, 0.5) if emission_model in ("gaussian_bayes", "window_t") else (0.0, 0.6)
    )
    mu_arr = np.broadcast_to(
        np.asarray(mu_default if alpha_mu is None else alpha_mu, dtype=np.float64),
        (K,),
    ).astype(np.float64, copy=False)
    sig_arr = np.broadcast_to(
        np.asarray(sig_default if alpha_sigma is None else alpha_sigma, dtype=np.float64),
        (K,),
    ).astype(np.float64, copy=False)
    if np.any(sig_arr <= 0.0):
        raise ValueError(f"alpha_sigma must be positive; got {sig_arr}")
    return mu_arr, sig_arr


def smooth_pwm(
    pwm: np.ndarray,
    bg_freqs: np.ndarray | None = None,
    n_seqlets: int | None = None,
    pseudocount: float = 1.0,
    default_n_seqlets: float = 20.0,
) -> np.ndarray:
    """Apply Dirichlet pseudocount smoothing to a motif PWM.

    Passing ``pseudocount=0.0`` disables smoothing and falls back to clipping at ``1e-9``.
    """
    if pseudocount < 0.0:
        raise ValueError(f"pseudocount must be non-negative; got {pseudocount}")

    pwm_arr = np.asarray(pwm, dtype=np.float64)
    if pseudocount == 0.0:
        return np.clip(pwm_arr, 1e-9, 1.0)

    bg = normalize_bg_freqs(bg_freqs)
    eff_n = float(n_seqlets) if (n_seqlets is not None and n_seqlets > 0) else default_n_seqlets
    smoothed = (eff_n * np.clip(pwm_arr, 0.0, 1.0) + pseudocount * bg[:, np.newaxis]) / (
        eff_n + pseudocount
    )
    return np.clip(smoothed, 1e-9, 1.0)


def information_content(pwm: np.ndarray) -> np.ndarray:
    """Per-position information content (bits in ``[0, 2]``) from a ``(4, L)`` PWM."""
    pwm_safe = np.clip(pwm, 1e-9, 1.0)
    entropy = -(pwm_safe * np.log2(pwm_safe)).sum(axis=0)
    return 2.0 - entropy


def _build_sgemm_buckets(
    lengths: np.ndarray,
    templates_f32: np.ndarray,
    contrib_templates_f32: np.ndarray,
    max_buckets: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition motifs into <= *max_buckets* length buckets for dense float32 SGEMM.

    Uses exact 1-D DP over unique lengths to minimize padded FLOPs plus a small
    per-bucket GEMM launch overhead. Packs each bucket's templates contiguously
    in ``(K_b, 4 * L_b)`` order with column index ``pos * 4 + ch`` so a single
    sequence im2col matrix ``(4 * max_L, N)`` serves every bucket via zero-copy
    row slicing ``X[:4 * L_b]``.
    """
    K = int(lengths.shape[0])
    if K == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    order = np.argsort(lengths, kind="stable").astype(np.int64)
    sorted_L = lengths[order]
    uniq_L, counts = np.unique(sorted_L, return_counts=True)
    U = len(uniq_L)
    B_max = min(max_buckets, U)

    pref_cnt = np.zeros(U + 1, dtype=np.int64)
    pref_cnt[1:] = np.cumsum(counts)

    # DP[b][u] = min cost to cover first u unique lengths with b buckets
    launch_penalty = 8.0
    inf = 1e30
    dp = np.full((B_max + 1, U + 1), inf, dtype=np.float64)
    split = np.zeros((B_max + 1, U + 1), dtype=np.int64)
    dp[0, 0] = 0.0
    for b in range(1, B_max + 1):
        for u in range(b, U + 1):
            L_hi = float(uniq_L[u - 1])
            best_c = inf
            best_p = b - 1
            for p in range(b - 1, u):
                n_m = float(pref_cnt[u] - pref_cnt[p])
                cost = dp[b - 1, p] + n_m * L_hi + launch_penalty
                if cost < best_c:
                    best_c = cost
                    best_p = p
            dp[b, u] = best_c
            split[b, u] = best_p

    best_b = int(np.argmin(dp[1:, U])) + 1
    bounds: list[tuple[int, int]] = []
    cur = U
    for b in range(best_b, 0, -1):
        prev = int(split[b, cur])
        bounds.append((prev, cur))
        cur = prev
    bounds.reverse()

    bucket_k_offsets = np.zeros(best_b + 1, dtype=np.int64)
    bucket_L = np.zeros(best_b, dtype=np.int64)
    bucket_w_offsets = np.zeros(best_b + 1, dtype=np.int64)
    w_hyp_chunks: list[np.ndarray] = []
    w_proj_chunks: list[np.ndarray] = []

    for b_idx, (u0, u1) in enumerate(bounds):
        k0 = int(pref_cnt[u0])
        k1 = int(pref_cnt[u1])
        K_b = k1 - k0
        L_b = int(uniq_L[u1 - 1])
        D_b = 4 * L_b
        bucket_k_offsets[b_idx + 1] = k1
        bucket_L[b_idx] = L_b
        bucket_w_offsets[b_idx + 1] = bucket_w_offsets[b_idx] + K_b * D_b

        wh = np.zeros((K_b, D_b), dtype=np.float32)
        wp = np.zeros((K_b, D_b), dtype=np.float32)
        for r in range(K_b):
            m = int(order[k0 + r])
            L_m = int(lengths[m])
            wh[r, : 4 * L_m] = templates_f32[m, :, :L_m].T.reshape(-1)
            wp[r, : 4 * L_m] = contrib_templates_f32[m, :, :L_m].T.reshape(-1)
        w_hyp_chunks.append(wh.ravel())
        w_proj_chunks.append(wp.ravel())

    return (
        order,
        bucket_k_offsets,
        bucket_L,
        bucket_w_offsets,
        np.ascontiguousarray(np.concatenate(w_hyp_chunks), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(w_proj_chunks), dtype=np.float32),
    )


def make_emission_params(
    motifs: list[Motif],
    bg_freqs: np.ndarray | None = None,
    pwm_pseudocount: float = 1.0,
    seq_weight_cap_len: float | None = None,
) -> EmissionParams:
    """Pack motif templates, smoothed log-PWMs, lengths, and SGEMM buckets.

    When *seq_weight_cap_len* is positive, motifs longer than *seq_weight_cap_len*
    have their log-PWMs interpolated toward ``log(bg_freqs)`` with weight
    ``gamma = seq_weight_cap_len / L``. This keeps ``log_pwms <= 0`` (preserving
    exact branch-and-bound lazy PWM scoring) while bounding each motif's net
    sequence LLR to ``seq_weight * (seq_weight_cap_len / L) * (log_pwm - log_bg)``.
    """
    bg = normalize_bg_freqs(bg_freqs)
    bg_log = np.log(np.clip(bg, 1e-9, 1.0))
    cap_len = _normalize_cap_len(seq_weight_cap_len)

    K = len(motifs)
    max_len = max((m.length for m in motifs), default=0)
    lengths = np.array([m.length for m in motifs], dtype=np.int64)
    unique_lengths, group_idx_by_motif = np.unique(lengths, return_inverse=True)
    templates = np.zeros((K, 4, max_len), dtype=np.float64)
    contrib_templates = np.zeros((K, 4, max_len), dtype=np.float64)
    log_pwms = np.zeros((K, 4, max_len), dtype=np.float64)
    f_sq_norms = np.zeros(K, dtype=np.float64)
    c_sq_norms = np.zeros(K, dtype=np.float64)
    col_hyp_sq = np.zeros((K, max_len), dtype=np.float64)
    col_proj_sq = np.zeros((K, max_len), dtype=np.float64)

    for m, motif in enumerate(motifs):
        L = motif.length
        templates[m, :, :L] = np.asarray(motif.mean_hyp_contrib, dtype=np.float64)
        contrib_templates[m, :, :L] = np.asarray(motif.cwm_contrib, dtype=np.float64)
        pwm_smooth = smooth_pwm(
            motif.pwm,
            bg_freqs=bg,
            n_seqlets=motif.n_seqlets,
            pseudocount=pwm_pseudocount,
        )
        lp = np.log(pwm_smooth)
        if cap_len is not None and L > cap_len:
            gamma = cap_len / float(L)
            lp = gamma * lp + (1.0 - gamma) * bg_log[:, None]
        log_pwms[m, :, :L] = lp
        col_hyp_sq[m, :L] = (templates[m, :, :L] ** 2).sum(axis=0)
        col_proj_sq[m, :L] = (contrib_templates[m, :, :L] ** 2).sum(axis=0)
        f_sq_norms[m] = float(col_hyp_sq[m, :L].sum())
        c_sq_norms[m] = float(col_proj_sq[m, :L].sum())

    log_pwms_t = np.ascontiguousarray(np.transpose(log_pwms, (0, 2, 1)), dtype=np.float64)
    (
        sgemm_order,
        sgemm_k_off,
        sgemm_L,
        sgemm_w_off,
        sgemm_W_hyp,
        sgemm_W_proj,
    ) = _build_sgemm_buckets(
        lengths,
        np.ascontiguousarray(templates, dtype=np.float32),
        np.ascontiguousarray(contrib_templates, dtype=np.float32),
    )

    return EmissionParams(
        lengths=lengths,
        unique_lengths=unique_lengths.astype(np.int64, copy=False),
        group_idx_by_motif=group_idx_by_motif.astype(np.int64, copy=False),
        templates=templates,
        contrib_templates=contrib_templates,
        log_pwms=log_pwms,
        f_sq_norms=f_sq_norms,
        c_sq_norms=c_sq_norms,
        col_hyp_sq=col_hyp_sq,
        col_proj_sq=col_proj_sq,
        bg_freqs=bg,
        pwm_pseudocount=float(pwm_pseudocount),
        log_pwms_t=log_pwms_t,
        sgemm_motif_order=sgemm_order,
        sgemm_bucket_k_offsets=sgemm_k_off,
        sgemm_bucket_L=sgemm_L,
        sgemm_bucket_w_offsets=sgemm_w_off,
        sgemm_W_hyp=sgemm_W_hyp,
        sgemm_W_proj=sgemm_W_proj,
        seq_weight_cap_len=cap_len,
    )


def resolve_emission_params(
    motifs: list[Motif],
    emission_params: EmissionParams | None,
    bg_arr: np.ndarray,
    pwm_pseudocount: float,
    cap_len: float | None,
) -> EmissionParams:
    """Reuse *emission_params* when it matches the active config, else build fresh params."""
    if (
        emission_params is not None
        and emission_params.pwm_pseudocount == float(pwm_pseudocount)
        and emission_params.seq_weight_cap_len == cap_len
        and np.allclose(emission_params.bg_freqs, bg_arr)
    ):
        return emission_params
    return make_emission_params(
        motifs,
        bg_freqs=bg_arr,
        pwm_pseudocount=pwm_pseudocount,
        seq_weight_cap_len=cap_len,
    )
