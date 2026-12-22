import numpy as np
import pytest  # noqa

from hmmmph.emission import (
    _score_motif_rows_numpy,
    _sliding_inner,
    _sliding_log_pwm,
    _sliding_sq_sum,
    _sliding_sq_sums_by_length,
    background_score_track,
    information_content,
    make_emission_params,
    motif_score_track,
    score_matrix,
    smooth_pwm,
    template_from_pwm,
)
from hmmmph.types import AttributionMap, Motif

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def uniform_pwm(L: int) -> np.ndarray:
    return np.full((4, L), 0.25)


def conserved_pwm(L: int, base: int = 0) -> np.ndarray:
    pwm = np.zeros((4, L))
    pwm[base] = 1.0
    return pwm


def make_motif(L: int = 6, seed: int = 0) -> Motif:
    rng = np.random.default_rng(seed)
    pwm = rng.dirichlet(np.ones(4) * 2, size=L).T  # (4, L), cols sum to 1
    mhc = rng.standard_normal((4, L))
    return Motif(name="test", pwm=pwm, mean_hyp_contrib=mhc)


def make_attr_map(seq: str, seed: int = 0) -> AttributionMap:
    rng = np.random.default_rng(seed)
    return AttributionMap(sequence=seq, attributions=rng.standard_normal((4, len(seq))))


def score_matrix_reference(
    attr_map: AttributionMap,
    motifs: list[Motif],
    sigma2: float | np.ndarray,
    sigma2_bg: float,
    bg_freqs: np.ndarray | None = None,
    *,
    pwm_pseudocount: float = 1.0,
    seq_weight: float = 1.0,
    allow_negative_alpha: bool = False,
    min_alpha: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-grouping reference implementation for exactness tests."""
    K = len(motifs)
    N = attr_map.length
    attr = attr_map.attributions
    base_idx = attr_map.base_indices()

    if bg_freqs is None:
        bg_arr = np.full(4, 0.25)
    else:
        bg_arr = np.asarray(bg_freqs, dtype=float)
        bg_arr = bg_arr / bg_arr.sum()
    bg_log_freqs = np.log(np.clip(bg_arr, 1e-9, 1.0))
    sigma2_arr = np.broadcast_to(np.asarray(sigma2, dtype=float), (K,))

    scores = np.full((K + 1, N), -np.inf)
    alphas = np.zeros((K, N))
    scores[K] = background_score_track(
        attr, base_idx, bg_log_freqs, sigma2_bg, seq_weight=seq_weight
    )

    for m, motif in enumerate(motifs):
        L = motif.length
        if L > N:
            continue

        F = motif.mean_hyp_contrib
        F_sq_norm = float((F**2).sum())
        if F_sq_norm <= 0.0:
            continue
        inner = _sliding_inner(attr, F)
        motif_alphas = inner / F_sq_norm
        sq_sum = _sliding_sq_sum(attr, L)
        explained = inner**2 / F_sq_norm
        log_attr = -2.0 * L * (np.log(2.0 * np.pi) + np.log(sigma2_arr[m])) - (
            sq_sum - explained
        ) / (2.0 * sigma2_arr[m])
        pwm_s = smooth_pwm(
            motif.pwm,
            bg_freqs=bg_arr,
            n_seqlets=motif.n_seqlets,
            pseudocount=pwm_pseudocount,
        )
        log_seq = _sliding_log_pwm(pwm_s, base_idx)
        row_scores = seq_weight * log_seq + log_attr
        if not allow_negative_alpha:
            row_scores = np.where(motif_alphas > 0.0, row_scores, -np.inf)
        if min_alpha > 0.0:
            row_scores = np.where(motif_alphas >= min_alpha, row_scores, -np.inf)

        n_valid = N - L + 1
        scores[m, :n_valid] = row_scores
        alphas[m, :n_valid] = motif_alphas

    return scores, alphas


# ---------------------------------------------------------------------------
# information_content
# ---------------------------------------------------------------------------


class TestInformationContent:
    def test_uniform_is_zero(self):
        ic = information_content(uniform_pwm(5))
        np.testing.assert_allclose(ic, 0.0, atol=1e-10)

    def test_conserved_is_two(self):
        ic = information_content(conserved_pwm(5))
        np.testing.assert_allclose(ic, 2.0, atol=1e-6)

    def test_shape(self):
        pwm = np.random.default_rng(0).dirichlet(np.ones(4), size=8).T
        assert information_content(pwm).shape == (8,)

    def test_values_in_range(self):
        pwm = np.random.default_rng(42).dirichlet(np.ones(4), size=10).T
        ic = information_content(pwm)
        assert np.all(ic >= -1e-10)
        assert np.all(ic <= 2.0 + 1e-10)


# ---------------------------------------------------------------------------
# template_from_pwm
# ---------------------------------------------------------------------------


class TestTemplateFromPWM:
    def test_shape(self):
        assert template_from_pwm(uniform_pwm(6)).shape == (4, 6)

    def test_uniform_pwm_gives_zero_template(self):
        # IC = 0 everywhere → template should be all zeros
        T = template_from_pwm(uniform_pwm(6))
        np.testing.assert_allclose(T, 0.0, atol=1e-10)

    def test_conserved_position_dominates(self):
        pwm = uniform_pwm(4).copy()
        pwm[:, 2] = [1.0, 0.0, 0.0, 0.0]  # position 2 fully conserved for A
        T = template_from_pwm(pwm)
        # Position 2 should have larger magnitude than degenerate positions
        assert np.abs(T[:, 2]).sum() > np.abs(T[:, 0]).sum()


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


class TestSlidingInner:
    def test_single_position_all_ones(self):
        attr = np.array([[1.0], [2.0], [3.0], [4.0]])
        template = np.ones((4, 1))
        np.testing.assert_allclose(_sliding_inner(attr, template), [10.0])

    def test_known_two_position_window(self):
        attr = np.zeros((4, 3))
        attr[0] = [1.0, 2.0, 3.0]
        template = np.zeros((4, 2))
        template[0] = [1.0, 1.0]
        # i=0: 1*1 + 2*1 = 3; i=1: 2*1 + 3*1 = 5
        np.testing.assert_allclose(_sliding_inner(attr, template), [3.0, 5.0])

    def test_shape(self):
        rng = np.random.default_rng(0)
        result = _sliding_inner(rng.standard_normal((4, 20)), rng.standard_normal((4, 6)))
        assert result.shape == (15,)

    def test_orthogonal_template_gives_zero(self):
        # attr has signal only on channel 0; template only on channel 1
        attr = np.zeros((4, 5))
        attr[0] = 1.0
        template = np.zeros((4, 3))
        template[1] = 1.0
        np.testing.assert_allclose(_sliding_inner(attr, template), 0.0)


class TestSlidingSqSum:
    def test_known_value(self):
        attr = np.zeros((4, 3))
        attr[0] = [1.0, 2.0, 3.0]
        # Window 0: 1² + 2² = 5; window 1: 2² + 3² = 13
        np.testing.assert_allclose(_sliding_sq_sum(attr, L=2), [5.0, 13.0])

    def test_shape(self):
        assert _sliding_sq_sum(np.ones((4, 10)), L=4).shape == (7,)

    def test_uniform_ones(self):
        # All entries are 1; window of length L over 4 channels: sum = 4*L
        L = 3
        result = _sliding_sq_sum(np.ones((4, 8)), L=L)
        np.testing.assert_allclose(result, 4.0 * L)


class TestSlidingSqSumsByLength:
    def test_matches_individual_sliding_sq_sum(self):
        rng = np.random.default_rng(0)
        attr = rng.standard_normal((4, 12))
        lengths = np.array([2, 5, 9])

        result = _sliding_sq_sums_by_length(attr, lengths)

        assert result.shape == (3, 12)
        for g, L in enumerate(lengths):
            expected = _sliding_sq_sum(attr, int(L))
            np.testing.assert_allclose(result[g, : expected.shape[0]], expected)
            np.testing.assert_allclose(result[g, expected.shape[0] :], 0.0)

    def test_length_longer_than_sequence_is_left_zero(self):
        result = _sliding_sq_sums_by_length(np.ones((4, 4)), np.array([2, 10]))
        np.testing.assert_allclose(result[0, :3], 8.0)
        np.testing.assert_allclose(result[0, 3:], 0.0)
        np.testing.assert_allclose(result[1], 0.0)


class TestSlidingLogPWM:
    def test_perfect_match_gives_zero(self):
        # PWM = conserved A; sequence = "AAA"
        pwm = conserved_pwm(2, base=0)
        base_idx = np.array([0, 0, 0])  # AAA
        np.testing.assert_allclose(_sliding_log_pwm(pwm, base_idx), [0.0, 0.0])

    def test_mismatch_penalises(self):
        pwm = conserved_pwm(2, base=0)
        match_idx = np.array([0, 0, 0])  # AAA — matches
        miss_idx = np.array([1, 0, 0])  # CAA — first position misses
        s_match = _sliding_log_pwm(pwm, match_idx)
        s_miss = _sliding_log_pwm(pwm, miss_idx)
        assert s_match[0] > s_miss[0]

    def test_shape(self):
        assert _sliding_log_pwm(uniform_pwm(4), np.zeros(10, dtype=int)).shape == (7,)

    def test_uniform_pwm_constant(self):
        # log(0.25) * L * 2 at every position regardless of sequence
        L = 3
        result = _sliding_log_pwm(uniform_pwm(L), np.array([0, 1, 2, 3, 0]))
        expected = np.log(0.25) * L
        np.testing.assert_allclose(result, expected, rtol=1e-6)


# ---------------------------------------------------------------------------
# motif_score_track
# ---------------------------------------------------------------------------


class TestMotifScoreTrack:
    def test_output_shapes(self):
        motif = make_motif(L=6)
        attr = np.random.default_rng(0).standard_normal((4, 20))
        base_idx = np.zeros(20, dtype=int)
        scores, alphas = motif_score_track(attr, base_idx, motif, sigma2=1.0)
        assert scores.shape == (15,)
        assert alphas.shape == (15,)

    def test_alpha_recovery_noiseless(self):
        """MLE alpha at the planted position should match the true alpha exactly."""
        rng = np.random.default_rng(0)
        L, N = 6, 30
        true_alpha = 2.5
        motif = make_motif(L=L, seed=1)
        F = motif.mean_hyp_contrib

        # Place true signal at position 10; zero everywhere else
        attr = np.zeros((4, N))
        attr[:, 10 : 10 + L] = true_alpha * F

        base_idx = rng.integers(0, 4, size=N)
        _, alphas = motif_score_track(attr, base_idx, motif, sigma2=1.0)
        np.testing.assert_allclose(alphas[10], true_alpha, rtol=1e-6)

    def test_highest_score_at_planted_position(self):
        """Score should peak at the planted position under tight noise."""
        rng = np.random.default_rng(2)
        L, N = 6, 50
        true_alpha, sigma2 = 3.0, 0.01
        motif = make_motif(L=L, seed=3)
        F, pwm = motif.mean_hyp_contrib, motif.pwm
        consensus = pwm.argmax(axis=0)

        attr = rng.standard_normal((4, N)) * np.sqrt(sigma2) * 0.1
        planted = 20
        attr[:, planted : planted + L] = true_alpha * F

        base_idx = rng.integers(0, 4, size=N)
        base_idx[planted : planted + L] = consensus  # match consensus to boost PWM score

        scores, _ = motif_score_track(attr, base_idx, motif, sigma2=sigma2)
        assert scores.argmax() == planted

    def test_score_decreases_with_larger_sigma2(self):
        """At a matched position, a tighter sigma2 should give a higher score."""
        L, N = 6, 20
        motif = make_motif(L=L, seed=4)
        F = motif.mean_hyp_contrib

        attr = np.zeros((4, N))
        attr[:, 5 : 5 + L] = 2.0 * F  # perfect match at position 5

        base_idx = np.zeros(N, dtype=int)
        scores_tight, _ = motif_score_track(attr, base_idx, motif, sigma2=0.1)
        scores_loose, _ = motif_score_track(attr, base_idx, motif, sigma2=10.0)
        # Tight sigma2 should score a good match higher, but the *relative* rank
        # at the planted position should dominate in both cases.
        # Here we simply check the planted position score is higher for tight sigma2.
        assert scores_tight[5] > scores_loose[5]

    def test_llr_near_zero_on_random_window(self):
        """LLR attribution term should be near zero on a random (zero-mean) window."""
        rng = np.random.default_rng(42)
        L, N = 10, 100
        motif = make_motif(L=L, seed=10)
        # Random noise window — no motif signal planted
        attr = rng.standard_normal((4, N)) * 0.01
        base_idx = np.zeros(N, dtype=int)
        scores, _ = motif_score_track(attr, base_idx, motif, sigma2=1.0)
        # LLR term = explained / (2*sigma2) ≥ 0; PWM term is constant (uniform base_idx)
        # On noise, explained ≈ 0 → scores ≈ PWM constant; must be much smaller than
        # a genuine signal window
        # Plant a genuine signal for comparison
        attr_signal = np.zeros((4, N))
        attr_signal[:, 50 : 50 + L] = 3.0 * motif.mean_hyp_contrib
        scores_signal, _ = motif_score_track(attr_signal, base_idx, motif, sigma2=1.0)
        assert scores_signal[50] > scores.max()



# ---------------------------------------------------------------------------
# background_score_track
# ---------------------------------------------------------------------------


class TestBackgroundScoreTrack:
    def test_shape(self):
        bg_log_freqs = np.log(np.full(4, 0.25))
        result = background_score_track(
            np.ones((4, 10)), np.zeros(10, dtype=int), bg_log_freqs, sigma2_bg=1.0
        )
        assert result.shape == (10,)

    def test_zero_attribution_scores_higher(self):
        """Near-zero attribution should score better in background than large."""
        bg_log_freqs = np.log(np.full(4, 0.25))
        base_idx = np.zeros(2, dtype=int)
        s_small = background_score_track(np.zeros((4, 2)), base_idx, bg_log_freqs, 1.0)
        s_large = background_score_track(np.ones((4, 2)) * 5.0, base_idx, bg_log_freqs, 1.0)
        assert np.all(s_small > s_large)

    def test_matching_base_frequency_improves_score(self):
        """Higher bg frequency for the observed base → better sequence score."""
        base_idx = np.zeros(3, dtype=int)  # all A (index 0)
        attr = np.zeros((4, 3))
        bg_high = np.log([0.9, 0.1 / 3, 0.1 / 3, 0.1 / 3])
        bg_uniform = np.log(np.full(4, 0.25))
        s_high = background_score_track(attr, base_idx, bg_high, sigma2_bg=1.0)
        s_uniform = background_score_track(attr, base_idx, bg_uniform, sigma2_bg=1.0)
        assert np.all(s_high > s_uniform)


# ---------------------------------------------------------------------------
# score_matrix
# ---------------------------------------------------------------------------


class TestScoreMatrix:
    def test_shapes(self):
        attr_map = make_attr_map("ACGTACGTAC")
        motifs = [make_motif(L=4, seed=i) for i in range(3)]
        scores, alphas = score_matrix(attr_map, motifs, sigma2=1.0, sigma2_bg=1.0)
        assert scores.shape == (4, 10)
        assert alphas.shape == (3, 10)

    def test_background_row_all_finite(self):
        attr_map = make_attr_map("ACGTACGT")
        scores, _ = score_matrix(attr_map, [], sigma2=1.0, sigma2_bg=1.0)
        assert np.all(np.isfinite(scores[0]))  # K=0, background is row 0

    def test_invalid_positions_are_neg_inf(self):
        attr_map = make_attr_map("ACGTACGT")  # N=8
        motif = make_motif(L=5)  # L=5, valid starts: 0..3
        scores, _ = score_matrix(
            attr_map,
            [motif],
            sigma2=1.0,
            sigma2_bg=1.0,
            allow_negative_alpha=True,
        )
        assert np.all(np.isfinite(scores[0, :4]))
        assert np.all(scores[0, 4:] == -np.inf)

    def test_negative_and_min_alpha_masked_inside_score_matrix(self):
        motif = make_motif(L=4, seed=7)
        attr = np.zeros((4, 16))
        attr[:, 0:4] = -2.0 * motif.mean_hyp_contrib
        attr[:, 6:10] = 0.2 * motif.mean_hyp_contrib
        attr[:, 12:16] = 1.5 * motif.mean_hyp_contrib
        attr_map = AttributionMap(sequence="ACGT" * 4, attributions=attr)

        scores, alphas = score_matrix(
            attr_map,
            [motif],
            sigma2=1.0,
            sigma2_bg=1.0,
            allow_negative_alpha=False,
            min_alpha=0.5,
        )
        assert alphas[0, 0] < 0
        assert scores[0, 0] == -np.inf
        assert 0.0 < alphas[0, 6] < 0.5
        assert scores[0, 6] == -np.inf
        assert alphas[0, 12] > 1.0
        assert np.isfinite(scores[0, 12])

    def test_zero_norm_template_produces_neg_inf_not_nan(self):
        zero_motif = Motif(
            name="zero",
            pwm=np.full((4, 4), 0.25),
            mean_hyp_contrib=np.zeros((4, 4)),
        )
        attr_map = make_attr_map("ACGTACGT", seed=5)
        scores, alphas = score_matrix(attr_map, [zero_motif], sigma2=1.0, sigma2_bg=1.0)
        assert np.all(scores[0] == -np.inf)
        assert not np.any(np.isnan(scores))
        assert np.all(alphas[0] == 0.0)

    def test_smooth_pwm_eliminates_hard_zero_cliff(self):
        pwm = conserved_pwm(4, base=0)  # A=1, C/G/T=0
        smoothed = smooth_pwm(pwm, bg_freqs=np.full(4, 0.25), n_seqlets=20, pseudocount=1.0)
        raw = smooth_pwm(pwm, pseudocount=0.0)
        assert np.log(smoothed[1, 0]) > -5.0
        assert np.log(raw[1, 0]) < -20.0
        np.testing.assert_allclose(smoothed.sum(axis=0), 1.0)

    def test_seq_weight_zero_is_sequence_invariant(self):
        motif = make_motif(L=4, seed=11)
        rng = np.random.default_rng(11)
        attr = rng.standard_normal((4, 12))
        am1 = AttributionMap(sequence="AAAAAAAAAAAA", attributions=attr)
        am2 = AttributionMap(sequence="CCCCCCCCCCCC", attributions=attr)
        s1, a1 = score_matrix(am1, [motif], sigma2=1.0, sigma2_bg=1.0, seq_weight=0.0)
        s2, a2 = score_matrix(am2, [motif], sigma2=1.0, sigma2_bg=1.0, seq_weight=0.0)
        np.testing.assert_allclose(s1, s2, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(a1, a2, rtol=1e-12, atol=1e-12)

    def test_numba_matches_numpy_for_all_phase1_knobs(self):
        attr_map = make_attr_map("ACGTACGTACGT", seed=99)
        motifs = [make_motif(L=L, seed=400 + i) for i, L in enumerate([4, 6, 4])]
        sigma2 = np.array([0.5, 1.0, 1.5])
        bg = np.array([0.15, 0.35, 0.35, 0.15])

        for seq_weight in (0.0, 0.5, 1.0):
            for allow_neg in (False, True):
                for min_alpha in (0.0, 0.25):
                    scores_auto, alphas_auto = score_matrix(
                        attr_map,
                        motifs,
                        sigma2=sigma2,
                        sigma2_bg=1.2,
                        bg_freqs=bg,
                        pwm_pseudocount=2.0,
                        seq_weight=seq_weight,
                        allow_negative_alpha=allow_neg,
                        min_alpha=min_alpha,
                    )
                    scores_np = np.full_like(scores_auto, -np.inf)
                    alphas_np = np.zeros_like(alphas_auto)
                    scores_np[-1] = background_score_track(
                        attr_map.attributions,
                        attr_map.base_indices(),
                        np.log(bg),
                        1.2,
                        seq_weight=seq_weight,
                    )
                    _score_motif_rows_numpy(
                        attr_map.attributions,
                        attr_map.base_indices(),
                        motifs,
                        sigma2,
                        scores_np,
                        alphas_np,
                        bg_freqs=bg,
                        pwm_pseudocount=2.0,
                        seq_weight=seq_weight,
                        allow_negative_alpha=allow_neg,
                        min_alpha=min_alpha,
                    )
                    np.testing.assert_allclose(scores_auto, scores_np, rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(alphas_auto, alphas_np, rtol=1e-12, atol=1e-12)

    def test_motif_longer_than_sequence(self):
        attr_map = make_attr_map("ACGT")  # N=4
        motif = make_motif(L=10)
        scores, alphas = score_matrix(attr_map, [motif], sigma2=1.0, sigma2_bg=1.0)
        assert np.all(scores[0] == -np.inf)
        assert np.all(alphas[0] == 0.0)

    def test_per_motif_sigma2_array(self):
        attr_map = make_attr_map("ACGTACGTACGT")
        motifs = [make_motif(L=4, seed=i) for i in range(2)]
        sigma2_arr = np.array([0.5, 2.0])
        scores_arr, _ = score_matrix(attr_map, motifs, sigma2=sigma2_arr, sigma2_bg=1.0)
        scores_scalar, _ = score_matrix(attr_map, motifs, sigma2=1.0, sigma2_bg=1.0)
        assert scores_arr.shape == (3, 12)
        # Different sigma2 → different scores
        assert not np.allclose(scores_arr[0], scores_scalar[0])

    def test_planted_motif_end_to_end(self):
        """Planted motif should have the highest motif score at the planted position."""
        rng = np.random.default_rng(7)
        L, N, planted = 6, 40, 15
        true_alpha, sigma2 = 3.0, 0.01

        motif = make_motif(L=L, seed=5)
        F, pwm = motif.mean_hyp_contrib, motif.pwm
        consensus = pwm.argmax(axis=0)

        seq_arr = rng.choice(list("ACGT"), size=N)
        for j in range(L):
            seq_arr[planted + j] = "ACGT"[consensus[j]]
        seq = "".join(seq_arr)

        attr = rng.standard_normal((4, N)) * 0.05
        attr[:, planted : planted + L] = true_alpha * F

        attr_map = AttributionMap(sequence=seq, attributions=attr)
        scores, alphas = score_matrix(attr_map, [motif], sigma2=sigma2, sigma2_bg=1.0)

        valid_scores = scores[0, : N - L + 1]
        assert valid_scores.argmax() == planted
        np.testing.assert_allclose(alphas[0, planted], true_alpha, rtol=0.01)

    @pytest.mark.parametrize(
        ("lengths", "sigma2"),
        [
            ([6, 6, 6, 6], 0.7),
            ([4, 6, 9, 6, 4], np.array([0.4, 0.7, 1.1, 1.4, 2.0])),
            ([6, 20, 5], np.array([0.5, 1.5, 2.5])),
        ],
    )
    def test_matches_reference_for_length_grouping_cases(self, lengths, sigma2):
        attr_map = make_attr_map("ACGTACGTACGT", seed=123)
        motifs = [make_motif(L=L, seed=100 + i) for i, L in enumerate(lengths)]

        scores, alphas = score_matrix(attr_map, motifs, sigma2=sigma2, sigma2_bg=1.3)
        ref_scores, ref_alphas = score_matrix_reference(
            attr_map,
            motifs,
            sigma2=sigma2,
            sigma2_bg=1.3,
        )

        np.testing.assert_allclose(scores, ref_scores, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(alphas, ref_alphas, rtol=1e-12, atol=1e-12)

    def test_prepacked_emission_params_match_default(self):
        attr_map = make_attr_map("ACGTACGTACGT", seed=456)
        motifs = [make_motif(L=L, seed=200 + i) for i, L in enumerate([4, 6, 6])]
        sigma2 = np.array([0.6, 1.2, 1.8])
        params = make_emission_params(motifs)

        scores, alphas = score_matrix(
            attr_map,
            motifs,
            sigma2=sigma2,
            sigma2_bg=1.3,
            emission_params=params,
        )
        ref_scores, ref_alphas = score_matrix(
            attr_map,
            motifs,
            sigma2=sigma2,
            sigma2_bg=1.3,
        )

        np.testing.assert_allclose(scores, ref_scores, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(alphas, ref_alphas, rtol=1e-12, atol=1e-12)

    def test_prepacked_emission_params_include_length_groups(self):
        motifs = [make_motif(L=L, seed=300 + i) for i, L in enumerate([6, 4, 6, 9, 4])]
        params = make_emission_params(motifs)

        np.testing.assert_array_equal(params.lengths, [6, 4, 6, 9, 4])
        np.testing.assert_array_equal(params.unique_lengths, [4, 6, 9])
        np.testing.assert_array_equal(params.group_idx_by_motif, [1, 0, 1, 2, 0])
