"""
HMM parameters dataclass and routines for estimating emission variance (sigma2) and
transition probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hmmmph.types import AttributionMap, Motif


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
) -> np.ndarray:
    """Compute heuristic background-to-motif transition probabilities.

    Each motif gets equal probability:

        pi_m = 1 / (K * expected_gap)   →   sum(pi_m) = 1 / expected_gap

    ``expected_gap`` is the expected number of background positions between
    any two consecutive motif instances (regardless of type).  With this
    formulation ``log(1 - sum_pi) ≈ -1/expected_gap`` per background
    position, and the Viterbi threshold for calling a motif over background
    for L positions is approximately:

        log(K * expected_gap) - L / expected_gap  nats

    For expected_gap=20, K=150, and L=10 this is ~7.5 nats — longer motifs
    avoid L background stay steps while still paying the motif entry cost.

    With the old formula ``pi_m = L_m / (K * expected_gap)`` the sum was
    ``mean(L) / expected_gap``.  For K=150 motifs of L=30 and expected_gap=20
    that gave sum=1.5 → rescaled to 0.99, making log_stay = log(0.01) = -4.6
    per position and granting a -133 nat net advantage to calling any motif
    over background.  Every zero-attribution window was called as a motif.

    If the raw values sum to >= 1 they are rescaled so that sum = 0.99,
    preserving relative weights.

    Parameters
    ----------
    motifs : list[Motif]
        The K motifs.
    expected_gap : float
        Expected number of background base pairs between any two consecutive
        motif instances. Default: 20.

    Returns
    -------
    np.ndarray, shape (K,)
        Per-motif transition probabilities. Always sums to < 1.

    Raises
    ------
    ValueError
        If ``motifs`` is empty or ``expected_gap`` <= 0.
    """
    if not motifs:
        raise ValueError("motifs list must be non-empty")
    if expected_gap <= 0:
        raise ValueError(f"expected_gap must be positive; got {expected_gap}")

    K = len(motifs)
    pi = np.ones(K, dtype=float) / (K * expected_gap)

    total = float(pi.sum())
    if total >= 1.0:
        pi = pi * (0.99 / total)

    return pi


def estimate_bg_freqs(
    attr_maps: list[AttributionMap],
    pseudocount: float = 1e-6,
) -> np.ndarray:
    """Estimate empirical A/C/G/T background frequencies from attribution maps.

    Parameters
    ----------
    attr_maps : list[AttributionMap]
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
    attr_maps: list[AttributionMap],
    max_windows: int = 20_000,
    seed: int = 0,
) -> list[np.ndarray]:
    """Sample per-position attribution columns for ``sigma2_bg`` estimation.

    Draws at most ``max_windows`` columns uniformly at random without
    replacement across all positions in *attr_maps* in ``O(n_maps + max_windows)``
    memory (never materializing an ``O(n_maps * N)`` position list).
    """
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
