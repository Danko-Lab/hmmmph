import numpy as np
import pytest

from hmmmph.params import (
    HMMParams,
    _residual_sq_norm,
    estimate_bg_freqs,
    fit_sigma2,
    fit_sigma2_bg,
    make_trans_motif,
    sample_bg_windows,
)
from hmmmph.types import AttributionMap, Motif

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_motif(L: int = 6, seed: int = 0) -> Motif:
    rng = np.random.default_rng(seed)
    pwm = rng.dirichlet(np.ones(4) * 2, size=L).T  # (4, L)
    mhc = rng.standard_normal((4, L))
    return Motif(name=f"motif_{seed}", pwm=pwm, mean_hyp_contrib=mhc)


def make_planted_windows(
    motif: Motif,
    n_windows: int,
    true_alpha: float,
    sigma2: float,
    seed: int = 0,
) -> list[tuple[Motif, np.ndarray]]:
    """Generate noisy realizations of alpha * F + N(0, sigma2) for a motif."""
    rng = np.random.default_rng(seed)
    F = motif.mean_hyp_contrib
    return [
        (motif, true_alpha * F + rng.standard_normal(F.shape) * np.sqrt(sigma2))
        for _ in range(n_windows)
    ]


# ---------------------------------------------------------------------------
# _residual_sq_norm
# ---------------------------------------------------------------------------


class TestResidualSqNorm:
    def test_perfect_match_gives_zero(self):
        rng = np.random.default_rng(0)
        F = rng.standard_normal((4, 6))
        np.testing.assert_allclose(_residual_sq_norm(2.5 * F, F), 0.0, atol=1e-10)

    def test_orthogonal_window_gives_full_sq_norm(self):
        F = np.zeros((4, 4))
        F[0, :] = 1.0              # template lives in channel 0
        window = np.zeros((4, 4))
        window[1, :] = 1.0         # window lives in channel 1 (orthogonal)
        np.testing.assert_allclose(
            _residual_sq_norm(window, F), float((window ** 2).sum()), rtol=1e-10
        )

    def test_always_nonnegative(self):
        rng = np.random.default_rng(42)
        for _ in range(20):
            F = rng.standard_normal((4, 8))
            window = rng.standard_normal((4, 8))
            assert _residual_sq_norm(window, F) >= -1e-10

    def test_manual_1x1(self):
        # A=[[3]], F=[[2]]: alpha_hat = 6/4 = 1.5, residual = 9 - 36/4 = 0
        np.testing.assert_allclose(
            _residual_sq_norm(np.array([[3.0]]), np.array([[2.0]])), 0.0, atol=1e-12
        )

    def test_manual_partial(self):
        # A = [[1], [1], [0], [0]], F = [[1], [0], [0], [0]]
        # inner = 1, F_sq = 1, alpha_hat = 1
        # residual = ||A||^2 - 1^2/1 = 2 - 1 = 1
        A = np.array([[1.0], [1.0], [0.0], [0.0]])
        F = np.array([[1.0], [0.0], [0.0], [0.0]])
        np.testing.assert_allclose(_residual_sq_norm(A, F), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# fit_sigma2
# ---------------------------------------------------------------------------


class TestFitSigma2:
    def test_noiseless_windows_give_zero(self):
        motif = make_motif(L=6, seed=0)
        windows = make_planted_windows(motif, n_windows=1, true_alpha=2.0, sigma2=0.0, seed=0)
        result = fit_sigma2([motif], windows)
        assert result.shape == (1,)
        np.testing.assert_allclose(result[0], 0.0, atol=1e-10)

    def test_recovery_within_tolerance(self):
        """Estimate should be within 50% of planted sigma2 (500 windows)."""
        true_sigma2 = 0.5
        motif = make_motif(L=8, seed=1)
        windows = make_planted_windows(motif, 500, true_alpha=2.0, sigma2=true_sigma2, seed=1)
        result = fit_sigma2([motif], windows)
        assert abs(result[0] - true_sigma2) / true_sigma2 < 0.5

    def test_per_motif_estimates_ordered(self):
        """Two motifs with different sigma2 should produce ordered estimates."""
        motif0 = make_motif(L=6, seed=0)
        motif1 = make_motif(L=6, seed=1)
        windows = (
            make_planted_windows(motif0, 200, true_alpha=2.0, sigma2=0.1, seed=0)
            + make_planted_windows(motif1, 200, true_alpha=2.0, sigma2=5.0, seed=1)
        )
        result = fit_sigma2([motif0, motif1], windows)
        assert result.shape == (2,)
        assert result[0] < result[1]

    def test_missing_motif_gets_fallback(self):
        """Motif absent from windows receives the mean of fitted motifs."""
        motif0 = make_motif(L=6, seed=0)
        motif1 = make_motif(L=6, seed=1)  # no windows
        windows = make_planted_windows(motif0, 100, true_alpha=2.0, sigma2=1.0, seed=0)
        result = fit_sigma2([motif0, motif1], windows)
        np.testing.assert_allclose(result[1], result[0])

    def test_empty_windows_returns_all_ones(self):
        motifs = [make_motif(L=5, seed=i) for i in range(3)]
        result = fit_sigma2(motifs, [])
        np.testing.assert_allclose(result, 1.0)

    def test_output_shape(self):
        motifs = [make_motif(L=5, seed=i) for i in range(4)]
        windows = make_planted_windows(motifs[0], 50, true_alpha=1.5, sigma2=0.5, seed=0)
        assert fit_sigma2(motifs, windows).shape == (4,)

    def test_wrong_window_shape_raises(self):
        motif = make_motif(L=6, seed=0)
        bad_window = np.zeros((4, 5))  # motif has L=6
        with pytest.raises(ValueError, match="shape"):
            fit_sigma2([motif], [(motif, bad_window)])

    def test_all_positive(self):
        motif = make_motif(L=7, seed=2)
        windows = make_planted_windows(motif, 100, true_alpha=3.0, sigma2=0.3, seed=2)
        assert np.all(fit_sigma2([motif], windows) > 0)

    def test_unknown_motif_name_silently_skipped(self):
        """Windows for a motif not in the list are silently ignored."""
        motif_in_list = make_motif(L=6, seed=0)
        motif_not_in_list = make_motif(L=6, seed=99)
        windows = make_planted_windows(motif_not_in_list, 50, true_alpha=2.0, sigma2=1.0, seed=0)
        result = fit_sigma2([motif_in_list], windows)
        np.testing.assert_allclose(result, 1.0)  # fallback


# ---------------------------------------------------------------------------
# fit_sigma2_bg
# ---------------------------------------------------------------------------


class TestFitSigma2Bg:
    def test_recovery_1d_windows(self):
        """sigma2_bg from (4,) samples within 15% of true value (1000 windows)."""
        true_sigma2 = 2.0
        rng = np.random.default_rng(0)
        windows = [rng.standard_normal(4) * np.sqrt(true_sigma2) for _ in range(1000)]
        np.testing.assert_allclose(fit_sigma2_bg(windows), true_sigma2, rtol=0.15)

    def test_recovery_2d_windows(self):
        """(4, W) windows should also recover sigma2 within 20%."""
        true_sigma2 = 1.5
        rng = np.random.default_rng(1)
        windows = [rng.standard_normal((4, 5)) * np.sqrt(true_sigma2) for _ in range(500)]
        np.testing.assert_allclose(fit_sigma2_bg(windows), true_sigma2, rtol=0.20)

    def test_near_zero_windows_give_near_zero(self):
        windows = [np.full(4, 1e-6) for _ in range(100)]
        assert fit_sigma2_bg(windows) < 1e-9

    def test_empty_returns_one(self):
        assert fit_sigma2_bg([]) == 1.0

    def test_wrong_channel_count_1d_raises(self):
        with pytest.raises(ValueError, match="4"):
            fit_sigma2_bg([np.zeros(3)])

    def test_wrong_channel_count_2d_raises(self):
        with pytest.raises(ValueError, match="4"):
            fit_sigma2_bg([np.zeros((5, 10))])

    def test_3d_raises(self):
        with pytest.raises(ValueError, match="1-D or 2-D"):
            fit_sigma2_bg([np.zeros((4, 5, 6))])

    def test_result_positive(self):
        rng = np.random.default_rng(42)
        windows = [rng.standard_normal(4) for _ in range(100)]
        assert fit_sigma2_bg(windows) > 0.0


# ---------------------------------------------------------------------------
# make_trans_motif
# ---------------------------------------------------------------------------


class TestMakeTransMotif:
    def test_sum_less_than_one(self):
        motifs = [make_motif(L=6, seed=i) for i in range(5)]
        assert make_trans_motif(motifs).sum() < 1.0

    def test_sum_less_than_one_many_motifs(self):
        """K=100 motifs with expected_gap=20 gives sum=0.05, well below 1."""
        motifs = [make_motif(L=20, seed=i) for i in range(100)]
        pi = make_trans_motif(motifs, expected_gap=20.0)
        assert pi.sum() < 1.0
        np.testing.assert_allclose(pi.sum(), 1 / 20.0, rtol=1e-10)

    def test_equal_for_different_lengths(self):
        short = Motif(name="s", pwm=np.full((4, 4), 0.25), mean_hyp_contrib=np.zeros((4, 4)))
        long_ = Motif(name="l", pwm=np.full((4, 8), 0.25), mean_hyp_contrib=np.zeros((4, 8)))
        pi = make_trans_motif([short, long_], expected_gap=100.0)
        np.testing.assert_allclose(pi[1] / pi[0], 1.0, rtol=1e-10)

    def test_output_shape(self):
        motifs = [make_motif(L=5, seed=i) for i in range(3)]
        assert make_trans_motif(motifs).shape == (3,)

    def test_all_positive(self):
        motifs = [make_motif(L=6, seed=i) for i in range(4)]
        assert np.all(make_trans_motif(motifs) > 0)

    def test_larger_gap_gives_smaller_pi(self):
        motifs = [make_motif(L=6, seed=i) for i in range(3)]
        assert np.all(make_trans_motif(motifs, 100.0) < make_trans_motif(motifs, 5.0))

    def test_clamping_preserves_ratios(self):
        """When rescaling triggers, uniform-length motifs stay uniform."""
        motifs = [make_motif(L=10, seed=i) for i in range(10)]
        pi = make_trans_motif(motifs, expected_gap=0.5)
        assert pi.sum() < 1.0
        np.testing.assert_allclose(pi / pi[0], np.ones(10), rtol=1e-10)

    def test_empty_motifs_raises(self):
        with pytest.raises(ValueError):
            make_trans_motif([])

    def test_nonpositive_gap_raises(self):
        with pytest.raises(ValueError):
            make_trans_motif([make_motif()], expected_gap=0.0)

    def test_negative_gap_raises(self):
        with pytest.raises(ValueError):
            make_trans_motif([make_motif()], expected_gap=-5.0)


# ---------------------------------------------------------------------------
# HMMParams
# ---------------------------------------------------------------------------


class TestHMMParams:
    def test_validate_passes_scalar_params(self):
        HMMParams(sigma2=0.5, sigma2_bg=1.0, trans_motif=0.05).validate(K=3)

    def test_validate_passes_array_params(self):
        HMMParams(
            sigma2=np.array([0.5, 0.6, 0.7]),
            sigma2_bg=1.0,
            trans_motif=np.array([0.05, 0.03, 0.04]),
        ).validate(K=3)

    def test_validate_fails_zero_sigma2(self):
        with pytest.raises(ValueError, match="sigma2"):
            HMMParams(sigma2=0.0, sigma2_bg=1.0, trans_motif=0.05).validate(K=1)

    def test_validate_fails_negative_sigma2(self):
        with pytest.raises(ValueError, match="sigma2"):
            HMMParams(sigma2=-0.1, sigma2_bg=1.0, trans_motif=0.05).validate(K=1)

    def test_validate_fails_zero_sigma2_bg(self):
        with pytest.raises(ValueError, match="sigma2_bg"):
            HMMParams(sigma2=1.0, sigma2_bg=0.0, trans_motif=0.05).validate(K=1)

    def test_validate_fails_zero_trans_motif(self):
        with pytest.raises(ValueError, match="trans_motif"):
            HMMParams(sigma2=1.0, sigma2_bg=1.0, trans_motif=0.0).validate(K=1)

    def test_validate_fails_trans_sum_equal_one(self):
        with pytest.raises(ValueError, match="sum"):
            HMMParams(sigma2=1.0, sigma2_bg=1.0, trans_motif=np.array([0.5, 0.5])).validate(K=2)

    def test_validate_fails_trans_sum_above_one(self):
        with pytest.raises(ValueError, match="sum"):
            HMMParams(sigma2=1.0, sigma2_bg=1.0, trans_motif=0.6).validate(K=2)

    def test_scalar_trans_valid_for_small_k(self):
        """0.4 scalar × K=2 = 0.8 < 1 — valid."""
        HMMParams(sigma2=1.0, sigma2_bg=1.0, trans_motif=0.4).validate(K=2)

    def test_scalar_trans_invalid_for_large_k(self):
        """0.4 scalar × K=3 = 1.2 >= 1 — invalid."""
        with pytest.raises(ValueError, match="sum"):
            HMMParams(sigma2=1.0, sigma2_bg=1.0, trans_motif=0.4).validate(K=3)

    def test_constructed_from_fit_functions_passes_validate(self):
        """End-to-end: params from fit_* helpers must pass validate."""
        motif = make_motif(L=6, seed=0)
        motifs = [motif]
        windows = make_planted_windows(motif, 100, true_alpha=2.0, sigma2=0.5, seed=0)
        rng = np.random.default_rng(0)
        bg_windows = [rng.standard_normal(4) * 0.3 for _ in range(200)]

        p = HMMParams(
            sigma2=fit_sigma2(motifs, windows),
            sigma2_bg=fit_sigma2_bg(bg_windows),
            trans_motif=make_trans_motif(motifs, expected_gap=20.0),
        )
        p.validate(K=len(motifs))


class TestEstimateBgFreqsAndSampling:
    def test_estimate_bg_freqs_gc_rich(self):
        am = AttributionMap(sequence="GGGGCCCCAT", attributions=np.zeros((4, 10)))
        freqs = estimate_bg_freqs([am], pseudocount=0.0)
        np.testing.assert_allclose(freqs, [0.1, 0.4, 0.4, 0.1])

    def test_estimate_bg_freqs_empty_returns_uniform(self):
        np.testing.assert_allclose(estimate_bg_freqs([]), [0.25, 0.25, 0.25, 0.25])

    def test_sample_bg_windows_variable_lengths_and_cap(self):
        am1 = AttributionMap(sequence="ACGT", attributions=np.ones((4, 4)))
        am2 = AttributionMap(sequence="ACGTACGT", attributions=np.full((4, 8), 2.0))
        all_w = sample_bg_windows([am1, am2], max_windows=100)
        assert len(all_w) == 12
        capped = sample_bg_windows([am1, am2], max_windows=5, seed=7)
        assert len(capped) == 5
        assert all(w.shape == (4,) for w in capped)
