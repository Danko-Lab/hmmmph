"""Tests for Phase 2 emission models, attribution modes, priors, and 2-state background."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from hmmmph.cli import _build_parser, _run_annotate
from hmmmph.emission import (
    _background_track_gaussian_bayes,
    _background_track_student_t,
    _log_norm_cdf,
    _score_matrix_gaussian_bayes,
    _score_matrix_student_t,
    make_emission_params,
    score_matrix,
)
from hmmmph.params import (
    fit_active_bg_scale,
    fit_alpha_priors,
    fit_seqlet_coherence,
    fit_student_t_scale,
    make_trans_motif,
    sample_projected_bg_windows,
)
from hmmmph.types import AttributionMap, Motif
from hmmmph.viterbi import (
    ViterbiDecoder,
    _two_state_log_transitions,
    _viterbi_dp_two_state,
    annotate,
    make_decoder_params,
)


def _make_gata_motif(scale: float = 1.0) -> Motif:
    """Conserved 4 bp GATA motif with mean-centered hypothetical contribs and CWM."""
    bases = [2, 0, 3, 0]  # G A T A
    pwm = np.full((4, 4), 0.01)
    mhc = np.full((4, 4), -scale / 3.0)
    contrib = np.zeros((4, 4))
    for j, b in enumerate(bases):
        pwm[b, j] = 0.97
        mhc[b, j] = scale
        contrib[b, j] = scale
    return Motif(
        name="GATA",
        pwm=pwm,
        mean_hyp_contrib=mhc,
        contrib_scores=contrib,
        n_seqlets=200,
    )


def _make_random_motif(L: int = 6, seed: int = 0, n_seqlets: int = 100) -> Motif:
    rng = np.random.default_rng(seed)
    pwm = rng.dirichlet(np.ones(4) * 0.5, size=L).T
    mhc = rng.standard_normal((4, L))
    mhc -= mhc.mean(axis=0, keepdims=True)
    contrib = pwm * mhc
    return Motif(
        name=f"motif_{seed}",
        pwm=pwm,
        mean_hyp_contrib=mhc,
        contrib_scores=contrib,
        n_seqlets=n_seqlets,
    )


# ---------------------------------------------------------------------------
# Kernel exactness (Numba vs scalar)
# ---------------------------------------------------------------------------


class TestPhase2KernelExactness:
    @pytest.mark.parametrize("attr_mode", ["hypothetical", "projected", "hybrid"])
    def test_gaussian_bayes_numba_matches_scalar(self, attr_mode):
        rng = np.random.default_rng(10)
        motifs = [_make_random_motif(L=L, seed=i) for i, L in enumerate([4, 6, 8])]
        N = 40
        seq = "".join(rng.choice(list("ACGT"), size=N))
        attr = rng.standard_normal((4, N))
        attr -= attr.mean(axis=0, keepdims=True)
        am = AttributionMap(sequence=seq, attributions=attr)

        params = make_emission_params(motifs)
        base_idx = am.base_indices().astype(np.int64)
        obs_attr = attr[base_idx, np.arange(N)]
        obs_sq = obs_attr * obs_attr
        hyp_sq = (attr**2).sum(axis=0)
        w_proj = {"hypothetical": 0.0, "projected": 1.0, "hybrid": 0.5}[attr_mode]
        w_hyp = 1.0 - w_proj
        alpha_mu = np.array([1.0, 0.8, 1.2])
        alpha_sigma = np.array([0.5, 0.4, 0.7])

        s_sc = np.full((len(motifs) + 1, N), -np.inf)
        a_sc = np.zeros((len(motifs), N))
        s_nb = np.full((len(motifs) + 1, N), -np.inf)
        a_nb = np.zeros((len(motifs), N))

        args_common = (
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
            alpha_mu,
            alpha_sigma,
            0.8,
            0.6,
            np.full(len(motifs), w_proj, dtype=np.float64),
            np.full(len(motifs), w_hyp, dtype=np.float64),
            w_proj,
            w_hyp,
            1.0,
            False,
            0.0,
        )
        _score_matrix_gaussian_bayes.py_func(*args_common, s_sc, a_sc)
        _score_matrix_gaussian_bayes(*args_common, s_nb, a_nb)

        np.testing.assert_allclose(s_nb, s_sc, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(a_nb, a_sc, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("attr_mode", ["hypothetical", "projected", "hybrid"])
    def test_student_t_numba_matches_scalar(self, attr_mode):
        rng = np.random.default_rng(11)
        motifs = [_make_random_motif(L=L, seed=20 + i) for i, L in enumerate([4, 6, 8])]
        N = 40
        seq = "".join(rng.choice(list("ACGT"), size=N))
        attr = rng.standard_normal((4, N))
        attr -= attr.mean(axis=0, keepdims=True)
        am = AttributionMap(sequence=seq, attributions=attr)

        params = make_emission_params(motifs)
        base_idx = am.base_indices().astype(np.int64)
        obs_attr = attr[base_idx, np.arange(N)]
        obs_sq = obs_attr * obs_attr
        hyp_sq = (attr**2).sum(axis=0)
        w_proj = {"hypothetical": 0.0, "projected": 1.0, "hybrid": 0.5}[attr_mode]
        w_hyp = 1.0 - w_proj
        alpha_mu = np.array([0.0, -0.1, 0.2])
        alpha_sigma = np.array([0.6, 0.5, 0.7])

        s_sc = np.full((len(motifs) + 1, N), -np.inf)
        a_sc = np.zeros((len(motifs), N))
        s_nb = np.full((len(motifs) + 1, N), -np.inf)
        a_nb = np.zeros((len(motifs), N))

        args_common = (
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
            alpha_mu,
            alpha_sigma,
            0.5,
            0.4,
            4.0,
            w_proj,
            w_hyp,
            1.0,
            False,
            0.0,
        )
        _score_matrix_student_t.py_func(*args_common, s_sc, a_sc)
        _score_matrix_student_t(*args_common, s_nb, a_nb)

        np.testing.assert_allclose(s_nb, s_sc, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(a_nb, a_sc, rtol=1e-12, atol=1e-12)

    def test_two_state_viterbi_numba_matches_scalar(self):
        rng = np.random.default_rng(12)
        motifs = [_make_random_motif(L=L, seed=30 + i) for i, L in enumerate([4, 6, 6])]
        K, N = len(motifs), 80
        scores = rng.standard_normal((K + 2, N)) - 3.0
        scores[K] = rng.standard_normal(N) - 0.5  # bg_quiet
        scores[K + 1] = rng.standard_normal(N) - 1.5  # bg_active
        scores[1, 30] = 10.0  # strong planted motif
        alphas = np.abs(rng.standard_normal((K, N)))

        params = make_decoder_params(motifs, trans_motif=0.05 / K)
        t_args = _two_state_log_transitions(params.log_trans, params.log_stay, 200.0, 150.0)

        res_sc = _viterbi_dp_two_state.py_func(scores, alphas, params.lengths, *t_args)
        res_nb = _viterbi_dp_two_state(scores, alphas, params.lengths, *t_args)

        assert res_sc[5] == res_nb[5]
        n = res_sc[5]
        for k in range(5):
            np.testing.assert_array_equal(res_sc[k][:n], res_nb[k][:n])

    def test_log_norm_cdf_tail_stability(self):
        assert np.isclose(_log_norm_cdf(0.0), np.log(0.5), atol=1e-10)
        assert np.isclose(_log_norm_cdf(10.0), 0.0, atol=1e-10)
        # Deep negative tail must stay finite and match asymptotic -z^2/2
        val = _log_norm_cdf(-20.0)
        assert np.isfinite(val)
        assert -205.0 < val < -200.0


# ---------------------------------------------------------------------------
# Core mathematical guarantees of Phase 2
# ---------------------------------------------------------------------------


class TestPhase2MathematicalProperties:
    def test_student_t_rejects_zero_attribution_consensus_match(self):
        """A conserved 10 bp consensus match with near-zero attribution must NOT fire."""
        L = 10
        pwm = np.full((4, L), 0.005)
        mhc = np.full((4, L), -0.5)
        contrib = np.zeros((4, L))
        for j in range(L):
            b = j % 4
            pwm[b, j] = 0.985
            mhc[b, j] = 1.5
            contrib[b, j] = 1.5
        motif = Motif(
            name="STRONG10",
            pwm=pwm,
            mean_hyp_contrib=mhc,
            contrib_scores=contrib,
            n_seqlets=500,
        )

        N = 40
        seq = "CCCC" * 2 + "ACGTACGTAC" + "CCCC" * 5 + "CC"
        # Tiny positive noise (alpha_mle ~ 1e-4) — no real binding signal!
        rng = np.random.default_rng(0)
        attr = rng.standard_normal((4, N)) * 1e-4
        attr[:, 8:18] = 1e-4 * motif.mean_hyp_contrib
        am = AttributionMap(sequence=seq, attributions=attr)

        # Legacy homoscedastic gaussian fires purely on the +13 nat PWM log-odds!
        legacy_anns = annotate(
            am,
            [motif],
            trans_motif=0.001,
            sigma2=0.1,
            sigma2_bg=0.1,
            emission_model="gaussian",
        )
        assert len(legacy_anns) >= 1

        # Student-t + Log-Normal prior rejects the unbound consensus match even in
        # single-background mode with full seq_weight=1.0.
        st_anns = annotate(
            am,
            [motif],
            trans_motif=0.001,
            sigma2=0.1,
            sigma2_bg=0.1,
            emission_model="student_t",
            attr_mode="hybrid",
        )
        assert st_anns == []

        # gaussian_bayes rejects it cleanly with two-state quiet/active background
        # (or with tighter normal prior tau=0.3 in single-background mode).
        gb_two_anns = annotate(
            am,
            [motif],
            trans_motif=0.001,
            sigma2=0.1,
            sigma2_bg=0.1,
            sigma2_bg_quiet=1e-4,
            emission_model="gaussian_bayes",
            attr_mode="hybrid",
            background_model="two_state",
        )
        assert gb_two_anns == []

        gb_tight_anns = annotate(
            am,
            [motif],
            trans_motif=0.001,
            sigma2=0.1,
            sigma2_bg=0.1,
            alpha_sigma=0.3,
            emission_model="gaussian_bayes",
            attr_mode="hybrid",
        )
        assert gb_tight_anns == []

    @pytest.mark.parametrize("attr_mode", ["projected", "hybrid"])
    def test_rejects_broken_cryptic_site_but_recovers_real_site(self, attr_mode):
        """1-bp broken AATA (positive hyp on missing G, negative obs on A) is rejected."""
        gata = _make_gata_motif(scale=1.5)
        N = 40
        # Position 6..10 = broken AATA; Position 24..28 = real GATA
        seq = "CCCCCC" + "AATA" + "CCCCCCCCCCCCCC" + "GATA" + "CCCCCCCCCCCC"
        attr = np.zeros((4, N))

        # Broken AATA: strong counterfactual on G at pos 6, negative on observed A!
        attr[:, 6:10] = 0.8 * gata.mean_hyp_contrib
        attr[0, 6] = -0.3  # observed A is negative
        attr[0, 7] = -0.05  # weak/negative observed bases on broken motif
        attr[3, 8] = -0.05
        attr[0, 9] = -0.05

        # Real GATA at pos 24..28
        attr[:, 24:28] = 1.0 * gata.mean_hyp_contrib

        am = AttributionMap(sequence=seq, attributions=attr)
        anns = annotate(
            am,
            [gata],
            trans_motif=0.01,
            sigma2=0.1,
            sigma2_bg=0.1,
            emission_model="student_t",
            attr_mode=attr_mode,
        )
        starts = [a.start for a in anns]
        assert 24 in starts
        assert 6 not in starts

    def test_student_t_resists_massive_unrelated_outlier_peak(self):
        """A huge 20x peak with low cosine match must not brute-force a bad motif."""
        gata = _make_gata_motif(scale=1.0)
        # Construct an unrelated template with small positive overlap (cos ~ 0.15)
        bad_signal = np.zeros((4, 4))
        bad_signal[1, :] = 1.0  # C channel huge
        bad_signal[2, 0] = 0.2  # tiny positive dot with GATA
        bad_signal -= bad_signal.mean(axis=0, keepdims=True)

        N = 40
        seq = "C" * N
        attr = np.zeros((4, N))
        attr[:, 15:19] = 20.0 * bad_signal  # massive 20x peak!
        am = AttributionMap(sequence=seq, attributions=attr)

        anns_t = annotate(
            am,
            [gata],
            trans_motif=0.01,
            sigma2=0.05,
            sigma2_bg=0.05,
            emission_model="student_t",
            attr_mode="hypothetical",
            seq_weight=0.0,
        )
        assert anns_t == []

    def test_student_t_recovers_both_weak_and_strong_genuine_peaks(self):
        """Log-Normal prior + Student-t cleanly recovers 0.5x and 5x genuine peaks."""
        gata = _make_gata_motif(scale=1.0)
        N = 50
        seq = "C" * 8 + "GATA" + "C" * 20 + "GATA" + "C" * 14
        rng = np.random.default_rng(5)
        attr = rng.standard_normal((4, N)) * 0.05
        attr[:, 8:12] = 0.5 * gata.mean_hyp_contrib
        attr[:, 32:36] = 5.0 * gata.mean_hyp_contrib
        am = AttributionMap(sequence=seq, attributions=attr)

        anns = annotate(
            am,
            [gata],
            trans_motif=0.01,
            sigma2=0.02,
            sigma2_bg=0.02,
            emission_model="student_t",
            attr_mode="hybrid",
        )
        by_start = {a.start: a for a in anns}
        assert 8 in by_start
        assert 32 in by_start
        assert 0.25 < by_start[8].alpha < 1.0
        assert 3.0 < by_start[32].alpha < 7.0

    def test_two_state_background_isolates_active_peak_from_quiet_flanks(self):
        """Two-state background ignores quiet consensus flanks and calls peak motif."""
        gata = _make_gata_motif(scale=1.5)
        N = 120
        # Quiet flank has a consensus GATA at pos 10; active peak (pos 50..90) has real GATA at 65
        seq = list("C" * N)
        seq[10:14] = list("GATA")
        seq[65:69] = list("GATA")
        rng = np.random.default_rng(9)
        attr = rng.standard_normal((4, N)) * 0.005  # quiet flank sigma^2 ~ 2.5e-5
        attr[:, 50:90] = rng.standard_normal((4, 40)) * 0.3  # active peak background
        attr[:, 65:69] = 1.2 * gata.mean_hyp_contrib
        am = AttributionMap(sequence="".join(seq), attributions=attr)

        anns = annotate(
            am,
            [gata],
            trans_motif=0.01,
            sigma2=0.1,
            sigma2_bg=0.1,
            sigma2_bg_quiet=1e-4,
            emission_model="gaussian_bayes",
            attr_mode="hybrid",
            background_model="two_state",
        )
        starts = [a.start for a in anns]
        assert 65 in starts
        assert 10 not in starts


# ---------------------------------------------------------------------------
# Phase 2 parameter helpers
# ---------------------------------------------------------------------------


class TestPhase2ParamHelpers:
    def test_make_trans_motif_seqlet_prior_weights_by_count(self):
        m_rare = _make_random_motif(L=6, seed=1, n_seqlets=10)
        m_common = _make_random_motif(L=6, seed=2, n_seqlets=1000)
        pi = make_trans_motif(
            [m_rare, m_common],
            expected_gap=20.0,
            prior_mode="seqlet",
            seqlet_pseudocount=10.0,
        )
        np.testing.assert_allclose(pi.sum(), 1.0 / 20.0)
        assert pi[1] > pi[0] * 10.0

    def test_fit_alpha_priors_recovers_empirical_distribution(self):
        motif = _make_gata_motif(scale=1.0)
        rng = np.random.default_rng(3)
        true_alphas = np.exp(rng.normal(0.1, 0.5, size=100))
        windows = [
            (motif, a * motif.mean_hyp_contrib + rng.standard_normal((4, 4)) * 0.05)
            for a in true_alphas
        ]
        mu_u, sig_u = fit_alpha_priors([motif], windows, mode="log_normal")
        assert abs(mu_u[0] - 0.1) < 0.2
        assert 0.4 <= sig_u[0] <= 1.0

        mu_n, sig_n = fit_alpha_priors([motif], windows, mode="normal")
        assert 0.5 < mu_n[0] < 2.0
        assert 0.25 <= sig_n[0] <= 1.5

    def test_fit_alpha_priors_is_robust_to_right_tail_outliers(self):
        motif = _make_gata_motif(scale=1.0)
        rng = np.random.default_rng(11)
        # 95% tight distribution around alpha=0.6 (sd=0.15) + 5% huge 25x outliers
        alphas = list(rng.normal(0.6, 0.15, size=95).clip(0.2, 1.2)) + [25.0] * 5
        windows = [(motif, a * motif.mean_hyp_contrib) for a in alphas]
        mu_n, sig_n = fit_alpha_priors([motif], windows, mode="normal")
        assert abs(mu_n[0] - 0.6) < 0.1
        # Robust IQR/MAD sigma stays near floor/true scale (NOT blown up to 1.5!)
        assert sig_n[0] < 0.45

    def test_fit_seqlet_coherence_separates_coherent_and_noisy_motifs(self):
        m_good = _make_gata_motif(scale=1.0)
        m_good.name = "good"
        m_bad = _make_random_motif(L=10, seed=7)
        m_bad.name = "bad"
        m_empty = _make_random_motif(L=6, seed=8)
        m_empty.name = "empty"
        rng = np.random.default_rng(13)
        windows = [
            (m_good, 1.2 * m_good.mean_hyp_contrib + rng.normal(0, 0.05, (4, 4))) for _ in range(30)
        ] + [(m_bad, rng.normal(0, 1.0, (4, 10))) for _ in range(30)]
        coh = fit_seqlet_coherence([m_good, m_bad, m_empty], windows)
        assert coh[0] > 0.9
        assert coh[1] < 0.3
        assert coh[2] == 1.0

    def test_seq_weight_cap_len_bounds_long_motif_sequence_llr_and_matches_batch(self):
        from hmmmph.emission import make_emission_params
        from hmmmph.types import AttributionBatch

        short_m = _make_gata_motif(scale=1.0)
        short_m.name = "short"
        # Build a 40-bp high-IC motif
        rng = np.random.default_rng(19)
        pwm_long = np.full((4, 40), 0.02 / 3.0)
        seq_idx = rng.integers(0, 4, size=40)
        pwm_long[seq_idx, np.arange(40)] = 0.98
        mhc_long = np.zeros((4, 40))
        mhc_long[seq_idx, np.arange(40)] = 0.2
        long_m = Motif(name="long", pwm=pwm_long, mean_hyp_contrib=mhc_long, n_seqlets=100)

        bg = np.array([0.2, 0.3, 0.3, 0.2])
        ep_uncapped = make_emission_params([short_m, long_m], bg_freqs=bg, seq_weight_cap_len=None)
        ep_capped = make_emission_params([short_m, long_m], bg_freqs=bg, seq_weight_cap_len=10.0)

        # Short motif (L=4 <= 10) is completely unchanged
        np.testing.assert_allclose(ep_capped.log_pwms[0, :, :4], ep_uncapped.log_pwms[0, :, :4])
        # Long motif (L=40 > 10): log_pwms stays <= 0 and LLR vs bg scales by 10/40 = 0.25
        assert np.all(ep_capped.log_pwms[1, :, :40] <= 0.0)
        bg_log = np.log(bg)[:, None]
        llr_uncapped = ep_uncapped.log_pwms[1, :, :40] - bg_log
        llr_capped = ep_capped.log_pwms[1, :, :40] - bg_log
        np.testing.assert_allclose(llr_capped, 0.25 * llr_uncapped, atol=1e-12)

        # Fast annotate_batch must match score_matrix + decode with cap & length-neutral
        am = AttributionMap(
            sequence="".join("ACGT"[b] for b in rng.integers(0, 4, size=80)),
            attributions=rng.normal(0, 0.05, (4, 80)),
        )
        am.attributions[:, 20:60] += mhc_long
        dec = ViterbiDecoder(
            [short_m, long_m],
            trans_motif=0.05,
            bg_freqs=bg,
            seq_weight_cap_len=10.0,
            background_model="two_state",
            length_neutral_transitions=True,
        )
        ref = dec.annotate(
            am,
            sigma2=0.01,
            sigma2_bg=0.01,
            bg_freqs=bg,
            emission_model="gaussian_bayes",
            attr_mode="hybrid",
            seq_weight=0.25,
            sigma2_bg_quiet=0.002,
        )
        batch = AttributionBatch(
            attributions=am.attributions[None].astype(np.float32),
            base_indices=am.base_indices()[None].astype(np.uint8),
            sequence_ids=["0"],
        )
        fast = dec.annotate_batch(
            batch,
            sigma2=0.01,
            sigma2_bg=0.01,
            bg_freqs=bg,
            emission_model="gaussian_bayes",
            attr_mode="hybrid",
            seq_weight=0.25,
            sigma2_bg_quiet=0.002,
        )[0][1]
        assert [(a.motif_name, a.start, a.end, a.strand) for a in fast] == [
            (a.motif_name, a.start, a.end, a.strand) for a in ref
        ]

    def test_length_neutral_transitions_removes_long_motif_discount(self):
        short_m = _make_random_motif(L=4, seed=1)
        ref_m = _make_random_motif(L=8, seed=2)
        long_m = _make_random_motif(L=50, seed=3)
        dec_std = ViterbiDecoder(
            [short_m, ref_m, long_m],
            trans_motif=0.05,
            background_model="two_state",
            length_neutral_transitions=False,
        )
        dec_neu = ViterbiDecoder(
            [short_m, ref_m, long_m],
            trans_motif=0.05,
            background_model="two_state",
            length_neutral_transitions=True,
            transition_ref_len=8.0,
        )
        lta_std, *_, laa, _, _ = dec_std._two_state_trans
        lta_neu = dec_neu._two_state_trans[0]
        # Ref length (8 bp) is unchanged; 50 bp loses the 42*|log_aa| free discount
        np.testing.assert_allclose(lta_neu[1], lta_std[1])
        np.testing.assert_allclose(lta_neu[2] - lta_std[2], 42.0 * laa)
        assert lta_neu[2] < lta_std[2] - 2.0
        # Net transition cost relative to L steps of bg_active is identical across all lengths
        net_costs = lta_neu - np.array([4.0, 8.0, 50.0]) * laa
        np.testing.assert_allclose(net_costs, net_costs[0])

    def test_fit_student_t_scale_is_outlier_robust(self):
        rng = np.random.default_rng(4)
        # 95% Gaussian noise (sigma^2 = 0.01) + 5% huge 100x peak outliers
        bg = [rng.standard_normal(4) * 0.1 for _ in range(950)]
        bg += [rng.standard_normal(4) * 10.0 for _ in range(50)]
        # Make zero-sum (3 DOF)
        bg = [w - w.mean() for w in bg]
        scale = fit_student_t_scale(bg, dof=3.0)
        # Should be close to true noise ~0.01, NOT blown up to ~5.0 by outliers
        assert 0.005 < scale < 0.05

    def test_fit_active_bg_scale_tracks_upper_quantile_without_motif_blowup(self):
        rng = np.random.default_rng(9)
        # 80% quiet flanks (sigma=0.05) + 20% active regulatory noise (sigma=0.15)
        bg = [rng.standard_normal(4) * 0.05 for _ in range(800)]
        bg += [rng.standard_normal(4) * 0.15 for _ in range(200)]
        bg = [w - w.mean() for w in bg]
        quiet = fit_student_t_scale(bg, dof=3.0)
        # Even if noisy 50-bp motif residuals have huge median=1.0, active scale stays empirical
        noisy_motif_s2 = np.array([1.0, 1.5, 2.0])
        active = fit_active_bg_scale(bg, noisy_motif_s2, dof=3.0, quantile=90.0, floor_frac=0.05)
        assert active > quiet * 2.0
        assert active < 0.25  # never blown up to median(noisy_motif_s2) = 1.5

    def test_fit_active_bg_scale_default_floor_protects_sparse_windows(self):
        # Sparse single-TF ChIP-seq-like window: 95% near-zero flanks + 5% active sites
        bg = [np.array([1e-4]) for _ in range(950)] + [np.array([0.5]) for _ in range(50)]
        seqlet_s2 = np.array([0.08, 0.10, 0.12])
        # Default quantile=85 falls in the quiet 95% flank, so default floor_frac=0.25 kicks in
        active_sparse = fit_active_bg_scale(bg, seqlet_s2, dof=1.0)
        assert np.isclose(active_sparse, 0.25 * 0.10)
        # Broad active assay where q85 > 0.25 * median(seqlet_s2) stays purely empirical
        broad_bg = [np.array([0.3]) for _ in range(1000)]
        active_broad = fit_active_bg_scale(broad_bg, seqlet_s2, dof=1.0)
        assert active_broad > 0.25 * 0.10
        with pytest.raises(ValueError, match="floor_frac"):
            fit_active_bg_scale(bg, seqlet_s2, dof=1.0, floor_frac=-0.1)

    def test_sample_projected_bg_windows_returns_1d_scalars(self):
        am = AttributionMap(sequence="ACGTACGT", attributions=np.arange(32.0).reshape(4, 8))
        samples = sample_projected_bg_windows([am], max_windows=100)
        assert len(samples) == 8
        assert all(w.shape == (1,) for w in samples)


# ---------------------------------------------------------------------------
# End-to-end CLI tests for Phase 2 flags
# ---------------------------------------------------------------------------


class TestPhase2CLI:
    def _make_dataset(self, tmp_path):
        gata = _make_gata_motif(scale=1.5)
        N = 40
        rng = np.random.default_rng(42)
        maps = []
        for s in range(4):
            seq = list("C" * N)
            seq[12:16] = list("GATA")
            attr = rng.standard_normal((4, N)) * 0.05
            attr -= attr.mean(axis=0, keepdims=True)
            attr[:, 12:16] = 1.2 * gata.mean_hyp_contrib
            maps.append(AttributionMap(sequence="".join(seq), attributions=attr))

        h5_path = tmp_path / "motifs.h5"
        with h5py.File(h5_path, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=gata.pwm.T)
            pg.create_dataset("hypothetical_contribs", data=gata.mean_hyp_contrib.T)
            pg.create_dataset("contrib_scores", data=gata.cwm_contrib.T)
            hyp = gata.mean_hyp_contrib.T[None, :, :] + rng.standard_normal((20, 4, 4)) * 0.15
            pg.create_dataset("seqlets/hypothetical_contribs", data=hyp)

        attr_arr = np.stack([m.attributions for m in maps]).astype(np.float32)
        ohe_arr = np.zeros((len(maps), 4, N), dtype=np.int8)
        bmap = {"A": 0, "C": 1, "G": 2, "T": 3}
        for ex, m in enumerate(maps):
            for pos, ch in enumerate(m.sequence):
                ohe_arr[ex, bmap[ch], pos] = 1
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path, attr_arr)
        np.savez(ohe_path, ohe_arr)
        return h5_path, attr_path, ohe_path

    @pytest.mark.parametrize(
        ("emission_model", "attr_mode", "bg_model"),
        [
            ("student_t", "hybrid", "single"),
            ("student_t", "projected", "single"),
            ("student_t", "hypothetical", "single"),
            ("student_t", "hybrid", "two_state"),
            ("gaussian_bayes", "hybrid", "single"),
            ("gaussian_bayes", "hybrid", "two_state"),
            ("gaussian", "hypothetical", "single"),
        ],
    )
    def test_cli_phase2_combinations_recover_planted_motif(
        self, tmp_path, emission_model, attr_mode, bg_model
    ):
        h5, attr, ohe = self._make_dataset(tmp_path)
        out = tmp_path / f"out_{emission_model}_{attr_mode}_{bg_model}.tsv"
        parser = _build_parser()
        args = parser.parse_args(
            [
                "annotate",
                "--motifs",
                str(h5),
                "--attr",
                str(attr),
                "--ohe",
                str(ohe),
                "--output",
                str(out),
                "--emission-model",
                emission_model,
                "--attr-mode",
                attr_mode,
                "--background-model",
                bg_model,
                "--prior-mode",
                "seqlet",
            ]
        )
        _run_annotate(args)
        rows = [line.split("\t") for line in out.read_text().splitlines()[1:]]
        assert any(int(r[3]) == 12 and int(r[4]) == 16 and r[2] == "+" for r in rows)

    def test_tata_vs_ta_disambiguation_under_student_t_hybrid(self):
        """Student-t + hybrid cleanly calls one TATA on TATA and one TA on TA."""
        ta_bases = [3, 0]
        tata_bases = [3, 0, 3, 0, 0, 0, 0]

        def _mk(name, bases):
            L = len(bases)
            pwm = np.full((4, L), 0.05)
            mhc = np.full((4, L), -0.4)
            contrib = np.zeros((4, L))
            for j, b in enumerate(bases):
                pwm[b, j] = 0.85
                mhc[b, j] = 1.2
                contrib[b, j] = 1.2
            return Motif(name=name, pwm=pwm, mean_hyp_contrib=mhc, contrib_scores=contrib)

        ta = _mk("TA_inr", ta_bases)
        tata = _mk("TATA", tata_bases)

        rng = np.random.default_rng(77)
        N = 50
        # Map 1: genuine TATA at pos 15..22
        seq_tata = list("C" * N)
        seq_tata[15:22] = list("TATAAAA")
        attr_tata = rng.standard_normal((4, N)) * 0.05
        attr_tata -= attr_tata.mean(axis=0, keepdims=True)
        attr_tata[:, 15:22] = 1.1 * tata.mean_hyp_contrib
        anns_tata = annotate(
            AttributionMap("".join(seq_tata), attr_tata),
            [tata, ta],
            trans_motif=0.01,
            sigma2=0.02,
            sigma2_bg=0.02,
            emission_model="student_t",
            attr_mode="hybrid",
        )
        assert any(a.motif_name == "TATA" and a.start == 15 for a in anns_tata)
        assert not any(a.motif_name == "TA_inr" and 15 <= a.start < 22 for a in anns_tata)

        # Map 2: genuine TA initiator at pos 20..22
        seq_ta = list("C" * N)
        seq_ta[20:22] = list("TA")
        attr_ta = rng.standard_normal((4, N)) * 0.05
        attr_ta -= attr_ta.mean(axis=0, keepdims=True)
        attr_ta[:, 20:22] = 1.1 * ta.mean_hyp_contrib
        anns_ta = annotate(
            AttributionMap("".join(seq_ta), attr_ta),
            [tata, ta],
            trans_motif=0.01,
            sigma2=0.02,
            sigma2_bg=0.02,
            emission_model="student_t",
            attr_mode="hybrid",
        )
        assert any(a.motif_name == "TA_inr" and a.start == 20 for a in anns_ta)
        assert not any(a.motif_name == "TATA" for a in anns_ta)

    def test_two_state_background_tracks_helper_shapes(self):
        hyp_sq = np.ones(10)
        obs_sq = np.ones(10) * 0.5
        base_idx = np.zeros(10, dtype=np.int64)
        bg_log = np.log(np.full(4, 0.25))
        t1 = _background_track_gaussian_bayes(
            hyp_sq, obs_sq, base_idx, bg_log, 1.0, 1.0, 0.5, 0.5, 1.0
        )
        t2 = _background_track_student_t(
            hyp_sq, obs_sq, base_idx, bg_log, 1.0, 1.0, 4.0, 0.5, 0.5, 1.0
        )
        assert t1.shape == (10,)
        assert t2.shape == (10,)

    def test_decoder_validates_two_state_score_shape(self):
        motif = _make_gata_motif()
        decoder = ViterbiDecoder([motif], trans_motif=0.05, background_model="two_state")
        scores_1bg, alphas = score_matrix(
            AttributionMap("ACGTACGT", np.zeros((4, 8))),
            [motif],
            sigma2=1.0,
            sigma2_bg=1.0,
            two_state_bg=False,
        )
        with pytest.raises(ValueError, match="Two-state"):
            decoder.decode(scores_1bg, alphas)
