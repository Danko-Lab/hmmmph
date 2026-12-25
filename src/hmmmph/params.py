"""
HMM parameters dataclass and routines for estimating emission variance (sigma2) and
transition probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hmmmph.types import AttributionBatch, AttributionMap, Motif, count_bases_2bit


@dataclass
class HMMParams:
    """Collected parameters for the HMMMPH emission and transition model.

    Attributes
    ----------
    sigma2 : float or np.ndarray, shape (K,)
        Per-motif Gaussian noise variance. A scalar is shared across all K
        motifs; a (K,) array allows per-motif tuning. Units: squared
        attribution per channel. Note: when estimated from residuals with the
        4-channel Gaussian model, dividing by 4*L underestimates the true
        per-DOF noise variance by ~3/4 due to the zero-sum constraint on
        mean-normalized hypothetical attributions (3 independent DOF per
        position rather than 4).
    sigma2_bg : float
        Background Gaussian noise variance. One scalar; the background state
        emits a single 4-vector per position centered at zero.
    trans_motif : float or np.ndarray, shape (K,)
        Background-to-motif transition probability for each of the K motifs.
        A scalar is broadcast to all motifs. Must satisfy sum(trans_motif) < 1;
        the remaining probability mass is the stay-in-background probability.
    """

    sigma2: float | np.ndarray
    sigma2_bg: float
    trans_motif: float | np.ndarray

    def validate(self, K: int) -> None:
        """Check that parameters are numerically valid for a K-motif model.

        Parameters
        ----------
        K : int
            Number of motifs. Used to broadcast scalar parameters and verify
            array lengths.

        Raises
        ------
        ValueError
            If any parameter is non-positive, or if sum(trans_motif) >= 1.
        """
        sigma2_arr = np.broadcast_to(np.asarray(self.sigma2, dtype=float), (K,))
        trans_arr = np.broadcast_to(np.asarray(self.trans_motif, dtype=float), (K,))

        if np.any(sigma2_arr <= 0):
            raise ValueError(f"All sigma2 values must be positive; got {sigma2_arr}")
        if self.sigma2_bg <= 0:
            raise ValueError(f"sigma2_bg must be positive; got {self.sigma2_bg}")
        if np.any(trans_arr <= 0):
            raise ValueError(f"All trans_motif values must be positive; got {trans_arr}")
        if trans_arr.sum() >= 1.0:
            raise ValueError(
                f"sum(trans_motif) = {float(trans_arr.sum()):.6g} must be < 1; "
                "reduce per-motif transition probabilities"
            )


def _residual_sq_norm(window: np.ndarray, template: np.ndarray) -> float:
    """Residual squared Frobenius norm after projecting window onto template.

    Computes the squared norm of the component of the attribution window that
    is orthogonal to the motif template — i.e. the variance unexplained by
    the template at the MLE amplitude:

        alpha_hat = <A, F>_F / ||F||_F^2
        residual  = ||A - alpha_hat * F||_F^2
                  = ||A||_F^2 - <A, F>_F^2 / ||F||_F^2

    This identity avoids constructing the residual array explicitly and is
    numerically identical to the formula used in
    ``emission.motif_score_track``.

    Parameters
    ----------
    window : np.ndarray, shape (4, L)
        Attribution window extracted at a known seqlet position.
    template : np.ndarray, shape (4, L)
        Motif template F = ``motif.mean_hyp_contrib``.

    Returns
    -------
    float
        Residual squared Frobenius norm. Always >= 0.
    """
    F_sq_norm = float((template**2).sum())
    sq_norm_A = float((window**2).sum())
    if F_sq_norm == 0.0:
        return sq_norm_A
    inner = float((window * template).sum())
    return sq_norm_A - inner**2 / F_sq_norm


def fit_sigma2(
    motifs: list[Motif],
    windows: list[tuple[Motif, np.ndarray]],
) -> np.ndarray:
    """Estimate per-motif Gaussian noise variance from known seqlet windows.

    For each (motif, window) pair the amplitude alpha_hat is analytically
    optimized out and the residual squared norm is computed. Windows are
    grouped by motif name, and within each group sigma2 is estimated as:

        sigma2_m = mean(residual_sq_norm) / (4 * L_m)

    dividing the pooled squared residual by the number of independent
    scalar observations (4 channels × L positions).

    Parameters
    ----------
    motifs : list[Motif]
        Ordered list of K motifs defining the output index ordering.
    windows : list[tuple[Motif, np.ndarray]]
        Each element is (motif_instance, window_array). The motif_instance is
        matched to ``motifs`` by name and its ``mean_hyp_contrib`` is used as
        the template. window_array must have shape (4, L) matching that
        motif's length.

    Returns
    -------
    np.ndarray, shape (K,)
        Per-motif sigma2 estimates. Motifs with no matching windows receive
        the mean of the other fitted values as a fallback, or 1.0 if no
        windows were provided at all.

    Raises
    ------
    ValueError
        If a window's shape does not match its paired motif's length.
    """
    name_to_idx = {m.name: i for i, m in enumerate(motifs)}
    K = len(motifs)

    residual_lists: list[list[float]] = [[] for _ in range(K)]

    for motif_inst, window in windows:
        L = motif_inst.length
        if window.shape != (4, L):
            raise ValueError(
                f"Window shape {window.shape} does not match motif '{motif_inst.name}' "
                f"length L={L}; expected (4, {L})"
            )
        idx = name_to_idx.get(motif_inst.name)
        if idx is None:
            continue
        residual_lists[idx].append(_residual_sq_norm(window, motif_inst.mean_hyp_contrib))

    sigma2 = np.ones(K)
    fitted_vals: list[float] = []
    for i, (motif, residuals) in enumerate(zip(motifs, residual_lists)):
        if residuals:
            s2 = float(np.mean(residuals)) / (4.0 * motif.length)
            sigma2[i] = s2
            fitted_vals.append(s2)

    fallback = float(np.mean(fitted_vals)) if fitted_vals else 1.0
    for i, residuals in enumerate(residual_lists):
        if not residuals:
            sigma2[i] = fallback

    return sigma2


def fit_sigma2_bg(background_windows: list[np.ndarray]) -> float:
    """Estimate background Gaussian noise variance from attribution windows.

    The background emission model assumes each channel at a position is
    distributed as N(0, sigma2_bg). The MLE estimate per window is:

        sigma2_bg_window = ||w||^2 / n_elements

    where n_elements = 4 for a (4,) window and 4*W for a (4, W) window.
    The final estimate is the mean across all windows.

    Parameters
    ----------
    background_windows : list[np.ndarray]
        Each element is a (4,) or (4, W) attribution array from a position or
        stretch known to be background (outside any TFModisco seqlet).

    Returns
    -------
    float
        Estimated sigma2_bg. Returns 1.0 if the input list is empty.

    Raises
    ------
    ValueError
        If any window does not have exactly 4 channels (first axis).
    """
    if not background_windows:
        return 1.0

    estimates: list[float] = []
    for w in background_windows:
        w = np.asarray(w, dtype=float)
        if w.ndim == 1:
            if w.shape[0] != 4:
                raise ValueError(f"Background window must have 4 channels; got shape {w.shape}")
        elif w.ndim == 2:
            if w.shape[0] != 4:
                raise ValueError(
                    f"Background window must have 4 rows (channels); got shape {w.shape}"
                )
        else:
            raise ValueError(f"Background window must be 1-D or 2-D; got shape {w.shape}")
        estimates.append(float((w**2).sum()) / w.size)

    return float(np.mean(estimates))


def apply_sigma2_floor(
    sigma2: np.ndarray,
    sigma2_bg: float,
    floor_frac: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Floor sigma2_bg and per-motif sigma2 to prevent normalization bonus collapse.

    Raises sigma2_bg to at least median(sigma2), then floors each per-motif
    sigma2 at floor_frac * sigma2_bg.

    The default floor_frac=1.0 ensures sigma2_m >= sigma2_bg for all motifs.
    This is critical: when sigma2_m < sigma2_bg, the motif log-likelihood gains
    a normalization bonus +2L*log(sigma2_bg/sigma2_m) that can dominate on
    near-zero attribution windows, causing degenerate neg patterns to be called
    everywhere. floor_frac=1.0 eliminates that bonus entirely.

    Parameters
    ----------
    sigma2 : np.ndarray, shape (K,)
        Per-motif variance estimates from fit_sigma2.
    sigma2_bg : float
        Background variance estimate from fit_sigma2_bg.
    floor_frac : float
        Minimum ratio sigma2_m / sigma2_bg. Default: 1.0 (sigma2_m >= sigma2_bg).

    Returns
    -------
    (sigma2_bg_floored, sigma2_floored)
    """
    sigma2_bg = max(sigma2_bg, float(np.median(sigma2)))
    sigma2 = np.maximum(sigma2, floor_frac * sigma2_bg)
    return sigma2_bg, sigma2


def make_trans_motif(
    motifs: list[Motif],
    expected_gap: float = 20.0,
    *,
    prior_mode: str = "uniform",
    seqlet_pseudocount: float = 10.0,
    seqlet_exponent: float = 1.0,
) -> np.ndarray:
    """Compute background-to-motif transition probabilities.

    With ``prior_mode="uniform"`` (default), each motif gets equal probability:

        pi_m = 1 / (K * expected_gap)   →   sum(pi_m) = 1 / expected_gap

    With ``prior_mode="seqlet"``, motif probabilities are weighted by smoothed
    TFModisco seqlet counts ``(n_m + seqlet_pseudocount) ** seqlet_exponent``
    (falling back to the median count for motifs without ``n_seqlets``), still
    normalized so ``sum(pi_m) = 1 / expected_gap``.

    ``expected_gap`` is the expected number of background positions between
    any two consecutive motif instances (regardless of type).  With this
    formulation ``log(1 - sum_pi) ≈ -1/expected_gap`` per background
    position, and the Viterbi threshold for calling a motif over background
    for L positions is approximately:

        log(K * expected_gap) - L / expected_gap  nats

    For expected_gap=20, K=150, and L=10 this is ~7.5 nats — longer motifs
    avoid L background stay steps while still paying the motif entry cost.

    If the raw values sum to >= 1 they are rescaled so that sum = 0.99,
    preserving relative weights.

    Parameters
    ----------
    motifs : list[Motif]
        The K motifs.
    expected_gap : float
        Expected number of background base pairs between any two consecutive
        motif instances. Default: 20.
    prior_mode : str
        ``"uniform"`` (default) or ``"seqlet"``.
    seqlet_pseudocount : float
        Additive pseudocount for ``prior_mode="seqlet"``. Default: 10.0.
    seqlet_exponent : float
        Power exponent on smoothed seqlet counts for ``prior_mode="seqlet"``.
        Default: 1.0.

    Returns
    -------
    np.ndarray, shape (K,)
        Per-motif transition probabilities. Always sums to < 1.

    Raises
    ------
    ValueError
        If ``motifs`` is empty, ``expected_gap`` <= 0, or ``prior_mode`` is
        unknown.
    """
    if not motifs:
        raise ValueError("motifs list must be non-empty")
    if expected_gap <= 0:
        raise ValueError(f"expected_gap must be positive; got {expected_gap}")
    if prior_mode not in ("uniform", "seqlet"):
        raise ValueError(f"prior_mode must be 'uniform' or 'seqlet'; got {prior_mode!r}")

    K = len(motifs)
    if prior_mode == "uniform":
        weights = np.ones(K, dtype=np.float64)
    else:
        known = [float(m.n_seqlets) for m in motifs if m.n_seqlets is not None]
        fallback = float(np.median(known)) if known else 1.0
        counts = np.array(
            [float(m.n_seqlets) if m.n_seqlets is not None else fallback for m in motifs],
            dtype=np.float64,
        )
        weights = np.maximum(counts + seqlet_pseudocount, 1e-6) ** seqlet_exponent

    pi = (weights / weights.sum()) / expected_gap

    total = float(pi.sum())
    if total >= 1.0:
        pi = pi * (0.99 / total)

    return pi


def fit_alpha_priors(
    motifs: list[Motif],
    windows: list[tuple[Motif, np.ndarray]],
    *,
    mode: str = "log_normal",
    min_sigma: float | None = None,
    max_sigma: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate per-motif empirical amplitude priors from TFModisco seqlet windows.

    Parameters
    ----------
    motifs : list[Motif]
        Ordered list of K motifs defining output index alignment.
    windows : list[tuple[Motif, np.ndarray]]
        Pairs of ``(motif_instance, window_array)`` from seqlets (typically
        cropped to the same calibration/decode span as *motifs*).
    mode : str
        ``"log_normal"`` (default, for Student-t emission: returns ``mu_u`` and
        ``sigma_u`` of ``log(alpha) ~ N(mu_u, sigma_u^2)``), ``"normal"``
        (for ``gaussian_bayes``: returns ``mu_m`` and ``tau_m`` of
        ``alpha ~ N_+(mu_m, tau_m^2)``), or ``"half_normal"`` (for
        ``gaussian_bayes``: zero-centered half-normal ``alpha ~ N_+(0, tau_m^2)``
        with RMS scale ``tau_m = sqrt(mu_m^2 + sigma_m^2)``, avoiding the
        discovery-threshold penalty on moderate-amplitude true binding sites).
    min_sigma, max_sigma : float or None
        Optional bounds on the estimated prior standard deviation. Defaults to
        ``(0.4, 1.0)`` for ``"log_normal"``, ``(0.25, 1.5)`` for ``"normal"``,
        and ``(0.75, 2.0)`` for ``"half_normal"``.

    Returns
    -------
    (alpha_mu, alpha_sigma) : tuple[np.ndarray, np.ndarray]
        Both shaped ``(K,)``.
    """
    if mode not in ("log_normal", "normal", "half_normal"):
        raise ValueError(f"mode must be 'log_normal', 'normal', or 'half_normal'; got {mode!r}")

    if mode == "log_normal":
        lo_sig = 0.4 if min_sigma is None else float(min_sigma)
        hi_sig = 1.0 if max_sigma is None else float(max_sigma)
        default_mu, default_sig = 0.0, 0.6
    elif mode == "normal":
        lo_sig = 0.25 if min_sigma is None else float(min_sigma)
        hi_sig = 1.5 if max_sigma is None else float(max_sigma)
        default_mu, default_sig = 1.0, 0.5
    else:
        lo_sig = 0.75 if min_sigma is None else float(min_sigma)
        hi_sig = 2.0 if max_sigma is None else float(max_sigma)
        default_mu, default_sig = 0.0, 1.0

    name_to_idx = {m.name: i for i, m in enumerate(motifs)}
    K = len(motifs)
    alpha_lists: list[list[float]] = [[] for _ in range(K)]

    for motif_inst, window in windows:
        idx = name_to_idx.get(motif_inst.name)
        if idx is None:
            continue
        template = motif_inst.mean_hyp_contrib
        if window.shape != template.shape:
            raise ValueError(
                f"Window shape {window.shape} does not match motif '{motif_inst.name}' "
                f"shape {template.shape}"
            )
        f_sq = float((template**2).sum())
        if f_sq <= 0.0:
            continue
        alpha = float((window * template).sum()) / f_sq
        if alpha > 0.0 and np.isfinite(alpha):
            alpha_lists[idx].append(alpha)

    alpha_mu = np.full(K, default_mu, dtype=np.float64)
    alpha_sigma = np.full(K, default_sig, dtype=np.float64)

    for i, vals in enumerate(alpha_lists):
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        if mode == "log_normal":
            log_a = np.log(arr)
            med = float(np.median(log_a))
            alpha_mu[i] = med
            if log_a.size >= 2:
                q25, q75 = np.percentile(log_a, [25.0, 75.0])
                iqr_sig = float((q75 - q25) / 1.3489795)
                mad_sig = float(1.4826022 * np.median(np.abs(log_a - med)))
                sig_est = max(iqr_sig, mad_sig)
                if sig_est <= 0.0:
                    sig_est = float(np.std(log_a, ddof=1))
                alpha_sigma[i] = float(np.clip(sig_est, lo_sig, hi_sig))
        else:
            med = float(np.median(arr))
            mu_est = max(0.2, med)
            sig_est = 0.5
            if arr.size >= 2:
                q25, q75 = np.percentile(arr, [25.0, 75.0])
                iqr_sig = float((q75 - q25) / 1.3489795)
                mad_sig = float(1.4826022 * np.median(np.abs(arr - med)))
                sig_est = max(iqr_sig, mad_sig)
                if sig_est <= 0.0:
                    sig_est = float(np.std(arr, ddof=1))
            if mode == "normal":
                alpha_mu[i] = mu_est
                if arr.size >= 2:
                    alpha_sigma[i] = float(np.clip(sig_est, lo_sig, hi_sig))
            else:
                alpha_mu[i] = 0.0
                norm_sig = float(np.clip(sig_est, 0.25, 1.5)) if arr.size >= 2 else 0.5
                rms = float(np.hypot(mu_est, norm_sig))
                alpha_sigma[i] = float(np.clip(rms, lo_sig, hi_sig))

    return alpha_mu, alpha_sigma


def fit_seqlet_coherence(
    motifs: list[Motif],
    windows: list[tuple[Motif, np.ndarray]],
) -> np.ndarray:
    """Estimate per-motif seqlet coherence (median hypothetical cosine similarity).

    For each ``(motif, window)`` pair, computes the cosine similarity between
    the seqlet's hypothetical attribution window and the motif's mean
    hypothetical contribution template. Incoherent/diffuse TF-MoDISco clusters
    exhibit low median cosine similarity (typically < 0.4), whereas crisp TF
    binding motifs typically exceed 0.75.

    Motifs with no matched seqlet windows default to ``1.0`` so manually
    constructed motifs without seqlet metadata are not spuriously dropped.
    """
    name_to_idx = {m.name: i for i, m in enumerate(motifs)}
    K = len(motifs)
    cos_lists: list[list[float]] = [[] for _ in range(K)]

    for motif_inst, window in windows:
        idx = name_to_idx.get(motif_inst.name)
        if idx is None:
            continue
        template = motif_inst.mean_hyp_contrib
        if window.shape != template.shape:
            raise ValueError(
                f"Window shape {window.shape} does not match motif '{motif_inst.name}' "
                f"shape {template.shape}"
            )
        t_norm = float(np.linalg.norm(template))
        w_norm = float(np.linalg.norm(window))
        if t_norm <= 0.0 or w_norm <= 0.0:
            cos_lists[idx].append(0.0)
        else:
            cos_val = float(np.dot(window.ravel(), template.ravel()) / (w_norm * t_norm))
            if np.isfinite(cos_val):
                cos_lists[idx].append(cos_val)

    coherence = np.ones(K, dtype=np.float64)
    for i, vals in enumerate(cos_lists):
        if vals:
            coherence[i] = float(np.median(vals))
    return coherence


# Theoretical median(chi^2_d / d) for robust Gaussian-consistent scale estimation.
_CHI2_MEDIAN_PER_DOF: dict[int, float] = {
    1: 0.454936423119572,
    2: 0.693147180559945,
    3: 0.788657964751128,
    4: 0.839173495008330,
}


def fit_student_t_scale(
    bg_windows: list[np.ndarray],
    sigma2_seqlets: np.ndarray | None = None,
    *,
    dof: float = 3.0,
    floor_frac: float = 0.05,
) -> float:
    """Estimate a robust per-DOF background noise scale ``s0^2`` for Student-t emissions.

    Uses the median of per-position squared norms ``||w||^2 / dof`` divided by
    the theoretical ``median(chi^2_dof / dof)`` so the estimate is unbiased for
    Gaussian noise while remaining immune to outlier peaks. When
    ``sigma2_seqlets`` is supplied, floors ``s0^2`` at
    ``floor_frac * median(sigma2_seqlets)`` so zero-padded attribution maps do
    not collapse the scale to 0.
    """
    if dof <= 0.0:
        raise ValueError(f"dof must be positive; got {dof}")

    per_pos_sq: list[float] = []
    for w in bg_windows:
        arr = np.asarray(w, dtype=np.float64)
        if arr.ndim == 1:
            per_pos_sq.append(float((arr**2).sum()) / dof)
        elif arr.ndim == 2:
            col_sq = (arr**2).sum(axis=0) / dof
            per_pos_sq.extend(col_sq.tolist())
        else:
            raise ValueError(f"Background window must be 1-D or 2-D; got shape {arr.shape}")

    scale = 0.0
    if per_pos_sq:
        vals = np.asarray(per_pos_sq, dtype=np.float64)
        nz = vals[vals > 0.0]
        if nz.size > 0:
            chi2_ratio = _CHI2_MEDIAN_PER_DOF.get(int(round(dof)), 1.0 - 2.0 / (9.0 * dof))
            scale = float(np.median(nz)) / chi2_ratio

    if sigma2_seqlets is not None and len(sigma2_seqlets) > 0:
        seqlet_floor = float(floor_frac) * float(np.median(sigma2_seqlets))
        scale = max(scale, seqlet_floor)

    if scale <= 0.0:
        return 1.0
    return scale


def fit_active_bg_scale(
    bg_windows: list[np.ndarray],
    sigma2_seqlets: np.ndarray | None = None,
    *,
    dof: float = 3.0,
    quantile: float = 85.0,
    floor_frac: float = 0.25,
) -> float:
    """Estimate active-region background noise scale for the two-state background model.

    Computes the upper *quantile* (default 85th percentile) of per-position
    squared norms ``||w||^2 / dof`` divided by ``median(chi^2_dof / dof)``,
    floored at ``floor_frac * median(sigma2_seqlets)`` (default ``0.25``) so
    sparse single-TF ChIP-seq windows whose flanks are >90% near-zero do not
    collapse the active noise scale.
    """
    if dof <= 0.0:
        raise ValueError(f"dof must be positive; got {dof}")
    if not (0.0 < quantile < 100.0):
        raise ValueError(f"quantile must be in (0, 100); got {quantile}")
    if floor_frac < 0.0:
        raise ValueError(f"floor_frac must be non-negative; got {floor_frac}")

    per_pos_sq: list[float] = []
    for w in bg_windows:
        arr = np.asarray(w, dtype=np.float64)
        if arr.ndim == 1:
            per_pos_sq.append(float((arr**2).sum()) / dof)
        elif arr.ndim == 2:
            col_sq = (arr**2).sum(axis=0) / dof
            per_pos_sq.extend(col_sq.tolist())
        else:
            raise ValueError(f"Background window must be 1-D or 2-D; got shape {arr.shape}")

    scale = 0.0
    if per_pos_sq:
        vals = np.asarray(per_pos_sq, dtype=np.float64)
        nz = vals[vals > 0.0]
        if nz.size > 0:
            chi2_ratio = _CHI2_MEDIAN_PER_DOF.get(int(round(dof)), 1.0 - 2.0 / (9.0 * dof))
            scale = float(np.percentile(nz, quantile)) / chi2_ratio

    base = fit_student_t_scale(bg_windows, sigma2_seqlets, dof=dof, floor_frac=floor_frac)
    return max(scale, base)


def sample_projected_bg_windows(
    attr_maps: list[AttributionMap] | AttributionBatch,
    max_windows: int = 20_000,
    seed: int = 0,
) -> list[np.ndarray]:
    """Sample observed-base scalar attribution values for projected scale estimation."""
    if isinstance(attr_maps, AttributionBatch):
        n = attr_maps.n_sequences
        L = attr_maps.seq_len
        total = n * L
        if total == 0:
            return []
        if total <= max_windows:
            chosen = np.arange(total, dtype=np.int64)
        else:
            rng = np.random.default_rng(seed)
            chosen = rng.choice(total, size=max_windows, replace=False)
        map_idx = chosen // L
        cols = chosen % L
        if attr_maps.is_projected_scalar:
            vals = attr_maps.attributions[map_idx, cols].astype(np.float64, copy=False)
        else:
            bases = (
                attr_maps.packed_bases[map_idx, cols >> 2] >> ((cols & 3) << 1).astype(np.uint8)
            ) & np.uint8(3)
            vals = attr_maps.attributions[map_idx, bases, cols].astype(np.float64, copy=False)
        return [vals.reshape(1, -1)]

    if not attr_maps:
        return []

    lengths = np.array([am.length for am in attr_maps], dtype=np.int64)
    total = int(lengths.sum())
    if total == 0:
        return []

    offsets = np.cumsum(lengths)
    if total <= max_windows:
        chosen = np.arange(total, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(total, size=max_windows, replace=False)

    map_idx = np.searchsorted(offsets, chosen, side="right")
    starts = np.concatenate([[0], offsets[:-1]])
    cols = chosen - starts[map_idx]

    base_cache: dict[int, np.ndarray] = {}
    out: list[np.ndarray] = []
    for m, c in zip(map_idx, cols):
        mi = int(m)
        ci = int(c)
        b_idx = base_cache.get(mi)
        if b_idx is None:
            b_idx = attr_maps[mi].base_indices()
            base_cache[mi] = b_idx
        out.append(np.array([attr_maps[mi].attributions[b_idx[ci], ci]], dtype=np.float64))
    return out


def estimate_bg_freqs(
    attr_maps: list[AttributionMap] | AttributionBatch,
    pseudocount: float = 1e-6,
) -> np.ndarray:
    """Estimate empirical A/C/G/T background frequencies from attribution maps.

    Parameters
    ----------
    attr_maps : list[AttributionMap] or AttributionBatch
        Sequences from which to count base frequencies.
    pseudocount : float
        Small additive pseudocount per nucleotide to prevent zero probabilities.

    Returns
    -------
    np.ndarray, shape (4,)
        Normalized base frequencies in A/C/G/T order. Returns uniform
        ``[0.25, 0.25, 0.25, 0.25]`` if *attr_maps* is empty or all sequences
        have length 0.
    """
    if isinstance(attr_maps, AttributionBatch):
        if attr_maps.n_sequences == 0 or attr_maps.seq_len == 0:
            return np.full(4, 0.25, dtype=np.float64)
        counts = count_bases_2bit(attr_maps.packed_bases, attr_maps.seq_len)
    else:
        counts = np.zeros(4, dtype=np.float64)
        for am in attr_maps:
            if am.length == 0:
                continue
            counts += np.bincount(am.base_indices(), minlength=4)
    if counts.sum() == 0.0:
        return np.full(4, 0.25, dtype=np.float64)
    counts += pseudocount
    return counts / counts.sum()


def sample_bg_windows(
    attr_maps: list[AttributionMap] | AttributionBatch,
    max_windows: int = 20_000,
    seed: int = 0,
) -> list[np.ndarray]:
    """Sample per-position attribution columns for ``sigma2_bg`` estimation.

    Draws at most ``max_windows`` columns uniformly at random without
    replacement across all positions in *attr_maps* in ``O(n_maps + max_windows)``
    memory (never materializing an ``O(n_maps * N)`` position list).
    """
    if isinstance(attr_maps, AttributionBatch):
        n = attr_maps.n_sequences
        L = attr_maps.seq_len
        total = n * L
        if total == 0:
            return []
        if total <= max_windows:
            chosen = np.arange(total, dtype=np.int64)
        else:
            rng = np.random.default_rng(seed)
            chosen = rng.choice(total, size=max_windows, replace=False)
        map_idx = chosen // L
        cols = chosen % L
        # Return a single (4, M) array accepted by fit_sigma2_bg / fit_*_scale
        if attr_maps.is_projected_scalar:
            bases = (
                attr_maps.packed_bases[map_idx, cols >> 2] >> ((cols & 3) << 1).astype(np.uint8)
            ) & np.uint8(3)
            sampled = np.zeros((4, chosen.size), dtype=np.float64)
            sampled[bases, np.arange(chosen.size, dtype=np.int64)] = attr_maps.attributions[
                map_idx, cols
            ]
        else:
            sampled = attr_maps.attributions[map_idx, :, cols].T.astype(np.float64, copy=False)
        return [sampled]

    if not attr_maps:
        return []

    lengths = np.array([am.length for am in attr_maps], dtype=np.int64)
    total = int(lengths.sum())
    if total == 0:
        return []

    offsets = np.cumsum(lengths)
    if total <= max_windows:
        chosen = np.arange(total, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(total, size=max_windows, replace=False)

    map_idx = np.searchsorted(offsets, chosen, side="right")
    starts = np.concatenate([[0], offsets[:-1]])
    cols = chosen - starts[map_idx]
    return [attr_maps[int(m)].attributions[:, int(c)] for m, c in zip(map_idx, cols)]
