import numpy as np
import pytest  # noqa

from hmmmph.emission import score_matrix
from hmmmph.types import AttributionMap, Motif, expand_revcomp_motifs
from hmmmph.viterbi import (
    ViterbiDecoder,
    _precompute_group_best,
    _viterbi_dp,
    _viterbi_dp_grouped,
    annotate,
    make_decoder_params,
    viterbi,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_motif(L: int = 6, seed: int = 0) -> Motif:
    rng = np.random.default_rng(seed)
    pwm = rng.dirichlet(np.ones(4) * 2, size=L).T  # (4, L)
    mhc = rng.standard_normal((4, L))
    return Motif(name=f"motif_{seed}", pwm=pwm, mean_hyp_contrib=mhc)


def make_planted_attr_map(
    motif: Motif,
    planted: int,
    N: int,
    true_alpha: float = 3.0,
    sigma2: float = 0.01,
    seed: int = 0,
) -> AttributionMap:
    """Attribution map with motif signal planted at a known position."""
    rng = np.random.default_rng(seed)
    L = motif.length
    consensus = motif.pwm.argmax(axis=0)

    seq_arr = rng.choice(list("ACGT"), size=N)
    for j in range(L):
        seq_arr[planted + j] = "ACGT"[consensus[j]]
    seq = "".join(seq_arr)

    attr = rng.standard_normal((4, N)) * np.sqrt(sigma2) * 0.1
    attr[:, planted : planted + L] = true_alpha * motif.mean_hyp_contrib

    return AttributionMap(sequence=seq, attributions=attr)


# ---------------------------------------------------------------------------
# viterbi()
# ---------------------------------------------------------------------------


class TestViterbi:
    def test_no_motifs_returns_empty(self):
        scores = np.zeros((1, 10))  # K=0, background row only
        alphas = np.zeros((0, 10))
        result = viterbi(scores, alphas, [], trans_motif=0.1)
        assert result == []

    def test_motif_longer_than_sequence_returns_empty(self):
        motif = make_motif(L=10)
        attr_map = AttributionMap(sequence="ACGT", attributions=np.zeros((4, 4)))
        scores, alphas = score_matrix(attr_map, [motif], sigma2=1.0, sigma2_bg=1.0)
        result = viterbi(scores, alphas, [motif], trans_motif=0.1)
        assert result == []

    def test_returns_list_of_annotations(self):
        motif = make_motif(L=4)
        attr_map = make_planted_attr_map(motif, planted=5, N=20)
        scores, alphas = score_matrix(attr_map, [motif], sigma2=0.01, sigma2_bg=1.0)
        result = viterbi(scores, alphas, [motif], trans_motif=0.1)
        assert isinstance(result, list)
        for ann in result:
            assert ann.motif_name == motif.name
            assert ann.end - ann.start == motif.length

    def test_single_planted_motif_recovered(self):
        motif = make_motif(L=6, seed=1)
        planted, N = 10, 40
        attr_map = make_planted_attr_map(motif, planted=planted, N=N, seed=1)
        scores, alphas = score_matrix(attr_map, [motif], sigma2=0.01, sigma2_bg=1.0)
        anns = viterbi(scores, alphas, [motif], trans_motif=0.1)
        starts = [a.start for a in anns]
        assert planted in starts

    def test_motif_at_sequence_start(self):
        motif = make_motif(L=5, seed=2)
        attr_map = make_planted_attr_map(motif, planted=0, N=30, seed=2)
        scores, alphas = score_matrix(attr_map, [motif], sigma2=0.01, sigma2_bg=1.0)
        anns = viterbi(scores, alphas, [motif], trans_motif=0.1)
        assert any(a.start == 0 for a in anns)

    def test_motif_at_sequence_end(self):
        motif = make_motif(L=5, seed=3)
        N = 30
        planted = N - motif.length
        attr_map = make_planted_attr_map(motif, planted=planted, N=N, seed=3)
        scores, alphas = score_matrix(attr_map, [motif], sigma2=0.01, sigma2_bg=1.0)
        anns = viterbi(scores, alphas, [motif], trans_motif=0.1)
        assert any(a.start == planted for a in anns)

    def test_alpha_matches_planted(self):
        motif = make_motif(L=6, seed=4)
        planted, true_alpha = 8, 2.5
        attr_map = make_planted_attr_map(
            motif, planted=planted, N=30, true_alpha=true_alpha, seed=4
        )
        scores, alphas = score_matrix(attr_map, [motif], sigma2=0.01, sigma2_bg=1.0)
        anns = viterbi(scores, alphas, [motif], trans_motif=0.1)
        planted_anns = [a for a in anns if a.start == planted]
        assert len(planted_anns) == 1
        np.testing.assert_allclose(planted_anns[0].alpha, true_alpha, rtol=0.05)

    def test_two_planted_motifs_recovered(self):
        motif = make_motif(L=5, seed=5)
        N = 60
        planted1, planted2 = 5, 40
        rng = np.random.default_rng(5)
        consensus = motif.pwm.argmax(axis=0)

        seq_arr = rng.choice(list("ACGT"), size=N)
        for p in [planted1, planted2]:
            for j in range(motif.length):
                seq_arr[p + j] = "ACGT"[consensus[j]]
        seq = "".join(seq_arr)

        attr = rng.standard_normal((4, N)) * 0.05
        for p in [planted1, planted2]:
            attr[:, p : p + motif.length] = 3.0 * motif.mean_hyp_contrib
        attr_map = AttributionMap(sequence=seq, attributions=attr)

        scores, alphas = score_matrix(attr_map, [motif], sigma2=0.01, sigma2_bg=1.0)
        anns = viterbi(scores, alphas, [motif], trans_motif=0.1)
        starts = {a.start for a in anns}
        assert planted1 in starts
        assert planted2 in starts

    def test_annotations_sorted_by_start(self):
        motif = make_motif(L=4, seed=6)
        N = 50
        rng = np.random.default_rng(6)
        consensus = motif.pwm.argmax(axis=0)

        seq_arr = rng.choice(list("ACGT"), size=N)
        for p in [5, 25, 40]:
            for j in range(motif.length):
                seq_arr[p + j] = "ACGT"[consensus[j]]
        seq = "".join(seq_arr)

        attr = rng.standard_normal((4, N)) * 0.05
        for p in [5, 25, 40]:
            attr[:, p : p + motif.length] = 3.0 * motif.mean_hyp_contrib
        attr_map = AttributionMap(sequence=seq, attributions=attr)

        scores, alphas = score_matrix(attr_map, [motif], sigma2=0.01, sigma2_bg=1.0)
        anns = viterbi(scores, alphas, [motif], trans_motif=0.1)
        assert anns == sorted(anns, key=lambda a: a.start)

    def test_no_signal_returns_empty(self):
        """Near-zero attribution everywhere — no motif should be called."""
        motif = make_motif(L=6, seed=7)
        N = 40
        rng = np.random.default_rng(7)
        seq = "".join(rng.choice(list("ACGT"), size=N))
        attr = rng.standard_normal((4, N)) * 0.001  # tiny noise, no motif signal
        attr_map = AttributionMap(sequence=seq, attributions=attr)

        # Large sigma2 (background fits attribution well); small trans_motif
        scores, alphas = score_matrix(attr_map, [motif], sigma2=100.0, sigma2_bg=1.0)
        anns = viterbi(scores, alphas, [motif], trans_motif=1e-6)
        assert anns == []

    def test_per_motif_trans_array(self):
        """Scalar and matching per-motif array give the same result."""
        motif = make_motif(L=5, seed=8)
        attr_map = make_planted_attr_map(motif, planted=6, N=25, seed=8)
        scores, alphas = score_matrix(attr_map, [motif], sigma2=0.01, sigma2_bg=1.0)
        anns_scalar = viterbi(scores, alphas, [motif], trans_motif=0.1)
        anns_array = viterbi(scores, alphas, [motif], trans_motif=np.array([0.1]))
        assert [(a.start, a.end) for a in anns_scalar] == [(a.start, a.end) for a in anns_array]

    def test_reusable_decoder_matches_viterbi(self):
        """ViterbiDecoder should reuse params without changing decode output."""
        motifs = [make_motif(L=L, seed=i) for i, L in enumerate([5, 5, 7, 9])]
        attr_map = make_planted_attr_map(motifs[1], planted=8, N=40, seed=11)
        scores, alphas = score_matrix(attr_map, motifs, sigma2=0.01, sigma2_bg=1.0)

        decoder = ViterbiDecoder(motifs, trans_motif=0.02)
        expected = viterbi(scores, alphas, motifs, trans_motif=0.02)
        result = decoder.decode(scores, alphas)

        assert result == expected


# ---------------------------------------------------------------------------
# annotate()
# ---------------------------------------------------------------------------


class TestAnnotate:
    def test_matches_manual_pipeline(self):
        """annotate() wrapper should give same result as score_matrix + viterbi + alpha filter."""
        motif = make_motif(L=5, seed=9)
        attr_map = make_planted_attr_map(motif, planted=7, N=25, seed=9)
        sigma2, sigma2_bg, trans = 0.01, 1.0, 0.1

        scores, alphas = score_matrix(attr_map, [motif], sigma2=sigma2, sigma2_bg=sigma2_bg)
        expected = [a for a in viterbi(scores, alphas, [motif], trans_motif=trans) if a.alpha > 0]
        result = annotate(attr_map, [motif], trans_motif=trans, sigma2=sigma2, sigma2_bg=sigma2_bg)

        assert [(a.start, a.end, a.motif_name) for a in result] == [
            (a.start, a.end, a.motif_name) for a in expected
        ]

    def test_min_alpha_filters_output(self):
        motif = make_motif(L=5, seed=10)
        attr_map = make_planted_attr_map(motif, planted=7, N=25, seed=10)
        anns_lo = annotate(
            attr_map,
            [motif],
            trans_motif=0.1,
            sigma2=0.01,
            sigma2_bg=1.0,
            min_alpha=0.0,
        )
        anns_hi = annotate(
            attr_map,
            [motif],
            trans_motif=0.1,
            sigma2=0.01,
            sigma2_bg=1.0,
            min_alpha=2.0,
        )
        assert all(a.alpha >= 2.0 for a in anns_hi)
        assert {(a.start, a.end) for a in anns_hi} <= {(a.start, a.end) for a in anns_lo}

    def test_no_motifs(self):
        attr_map = AttributionMap(sequence="ACGTACGT", attributions=np.zeros((4, 8)))
        assert annotate(attr_map, [], trans_motif=0.1) == []

    def test_revcomp_motif_recovered_with_minus_strand(self):
        motif = make_motif(L=6, seed=21)
        rc = motif.reverse_complement()
        planted = 10
        am = make_planted_attr_map(rc, planted=planted, N=35, true_alpha=3.0, seed=21)
        expanded = expand_revcomp_motifs([motif])
        anns = annotate(am, expanded, trans_motif=0.05, sigma2=0.01, sigma2_bg=1.0)
        hits = [a for a in anns if a.start == planted]
        assert len(hits) == 1
        assert hits[0].motif_name == motif.name
        assert hits[0].strand == "-"

    def test_negative_alpha_does_not_shadow_overlapping_positive_motif(self):
        """A stronger anti-correlated motif must not block an overlapping positive motif."""
        rng = np.random.default_rng(77)
        m_pos = make_motif(L=6, seed=31)
        m_anti = Motif(
            name="anti_blocker",
            pwm=m_pos.pwm.copy(),
            mean_hyp_contrib=-m_pos.mean_hyp_contrib.copy(),
        )
        # Make anti_blocker overlap by shifting 1 bp and having huge negative correlation
        N = 30
        planted = 10
        seq_arr = rng.choice(list("ACGT"), size=N)
        for j in range(m_pos.length):
            seq_arr[planted + j] = "ACGT"[m_pos.pwm.argmax(axis=0)[j]]
        attr = np.zeros((4, N))
        attr[:, planted : planted + m_pos.length] = 2.0 * m_pos.mean_hyp_contrib
        am = AttributionMap(sequence="".join(seq_arr), attributions=attr)

        # Put m_anti FIRST so ties or stronger anti-match would win if negative alpha were allowed
        anns = annotate(
            am,
            [m_anti, m_pos],
            trans_motif=0.05,
            sigma2=np.array([0.005, 0.05]),  # m_anti even has tighter sigma2!
            sigma2_bg=1.0,
            filter_negative_alpha=True,
        )
        hits = [a for a in anns if a.start == planted]
        assert len(hits) == 1
        assert hits[0].motif_name == m_pos.name
        assert hits[0].alpha > 0.0


# ---------------------------------------------------------------------------
# Kernel equivalence: scalar, numpy, numba
# ---------------------------------------------------------------------------


class TestKernelEquivalence:
    """Compiled, pure-Python, and length-grouped DP kernels must produce bit-identical outputs."""

    def _make_kernel_inputs(self, N=60, K=4, L=5, seed=0):
        motifs = [make_motif(L=L, seed=s) for s in range(K)]
        attr_map = make_planted_attr_map(motifs[0], planted=10, N=N, seed=seed)
        scores, alphas = score_matrix(attr_map, motifs, sigma2=0.01, sigma2_bg=1.0)
        lengths = np.array([m.length for m in motifs], dtype=np.int64)
        log_trans = np.full(K, np.log(0.5 / K))
        log_stay = float(np.log(0.5))
        return scores.astype(np.float64), alphas.astype(np.float64), lengths, log_trans, log_stay

    def test_compiled_matches_scalar(self):
        args = self._make_kernel_inputs(seed=1)
        s_starts, s_ends, s_idx, s_alphas, s_scores, s_n = _viterbi_dp.py_func(*args)
        c_starts, c_ends, c_idx, c_alphas, c_scores, c_n = _viterbi_dp(*args)
        assert s_n == c_n
        np.testing.assert_array_equal(s_starts[:s_n], c_starts[:c_n])
        np.testing.assert_array_equal(s_ends[:s_n], c_ends[:c_n])
        np.testing.assert_array_equal(s_idx[:s_n], c_idx[:c_n])
        np.testing.assert_array_almost_equal(s_alphas[:s_n], c_alphas[:c_n])
        np.testing.assert_array_almost_equal(s_scores[:s_n], c_scores[:c_n])

    def test_equivalence_no_annotations(self):
        """Compiled and pure-Python kernels agree when no motifs are found."""
        args = self._make_kernel_inputs(N=30, K=2, seed=2)
        scores, alphas, lengths, log_trans, log_stay = args
        scores[:-1] = -1000.0
        args = scores, alphas, lengths, log_trans, log_stay
        *_, n_a = _viterbi_dp.py_func(*args)
        *_, n_b = _viterbi_dp(*args)
        assert n_a == n_b == 0

    def test_grouped_matches_scalar_with_shared_lengths(self):
        lengths_by_motif = [4, 4, 6, 6, 9]
        motifs = [make_motif(L=L, seed=i) for i, L in enumerate(lengths_by_motif)]
        attr_map = make_planted_attr_map(motifs[2], planted=12, N=70, seed=3)
        scores, alphas = score_matrix(attr_map, motifs, sigma2=0.01, sigma2_bg=1.0)
        params = make_decoder_params(motifs, trans_motif=0.05 / len(motifs))
        gb_val, gb_mot = _precompute_group_best(
            scores, params.log_trans, params.group_idx_by_motif, params.unique_lengths.shape[0]
        )

        args_scalar = (
            scores.astype(np.float64),
            alphas.astype(np.float64),
            params.lengths,
            params.log_trans,
            params.log_stay,
        )
        args_grouped = (
            scores.astype(np.float64),
            alphas.astype(np.float64),
            params.lengths,
            params.unique_lengths,
            gb_val,
            gb_mot,
            params.log_stay,
        )
        s_starts, s_ends, s_idx, s_alphas, s_scores, s_n = _viterbi_dp(*args_scalar)
        g_starts, g_ends, g_idx, g_alphas, g_scores, g_n = _viterbi_dp_grouped.py_func(
            *args_grouped
        )
        c_starts, c_ends, c_idx, c_alphas, c_scores, c_n = _viterbi_dp_grouped(*args_grouped)

        assert s_n == g_n == c_n
        np.testing.assert_array_equal(s_starts[:s_n], g_starts[:g_n])
        np.testing.assert_array_equal(s_ends[:s_n], g_ends[:g_n])
        np.testing.assert_array_equal(s_idx[:s_n], g_idx[:g_n])
        np.testing.assert_array_almost_equal(s_alphas[:s_n], g_alphas[:g_n])
        np.testing.assert_array_almost_equal(s_scores[:s_n], g_scores[:g_n])
        np.testing.assert_array_equal(s_starts[:s_n], c_starts[:c_n])
        np.testing.assert_array_equal(s_ends[:s_n], c_ends[:c_n])
        np.testing.assert_array_equal(s_idx[:s_n], c_idx[:c_n])
        np.testing.assert_array_almost_equal(s_alphas[:s_n], c_alphas[:c_n])
        np.testing.assert_array_almost_equal(s_scores[:s_n], c_scores[:c_n])

    def test_grouped_tie_break_matches_scalar(self):
        motifs = [make_motif(L=4, seed=i) for i in range(3)]
        N = 12
        scores = np.zeros((4, N), dtype=np.float64)
        alphas = np.ones((3, N), dtype=np.float64)
        scores[-1] = -10.0
        params = make_decoder_params(motifs, trans_motif=0.05)
        gb_val, gb_mot = _precompute_group_best(
            scores, params.log_trans, params.group_idx_by_motif, params.unique_lengths.shape[0]
        )

        args_scalar = scores, alphas, params.lengths, params.log_trans, params.log_stay
        args_grouped = (
            scores,
            alphas,
            params.lengths,
            params.unique_lengths,
            gb_val,
            gb_mot,
            params.log_stay,
        )
        s_starts, _, s_idx, _, _, s_n = _viterbi_dp(*args_scalar)
        g_starts, _, g_idx, _, _, g_n = _viterbi_dp_grouped(*args_grouped)

        assert s_n == g_n
        np.testing.assert_array_equal(s_starts[:s_n], g_starts[:g_n])
        np.testing.assert_array_equal(s_idx[:s_n], g_idx[:g_n])
        assert np.all(g_idx[:g_n] == 0)

    def test_grouped_precompute_compiled_matches_scalar(self):
        motifs = [make_motif(L=L, seed=i) for i, L in enumerate([4, 4, 6, 6, 6])]
        params = make_decoder_params(motifs, trans_motif=0.05 / len(motifs))
        rng = np.random.default_rng(12)
        scores = rng.standard_normal((len(motifs) + 1, 30)).astype(np.float64)
        scores[0, 3] = -np.inf
        scores[1, 3] = -np.inf
        scores[2:5, 8] = 2.0

        exp_val, expected = _precompute_group_best.py_func(
            scores,
            params.log_trans,
            params.group_idx_by_motif,
            params.unique_lengths.shape[0],
        )
        comp_val, compiled = _precompute_group_best(
            scores,
            params.log_trans,
            params.group_idx_by_motif,
            params.unique_lengths.shape[0],
        )

        np.testing.assert_array_equal(expected, compiled)
        np.testing.assert_allclose(exp_val, comp_val)
        assert expected[params.group_idx_by_motif[2], 8] == 2

    def test_annotate_batch_matches_sequential_two_state_hybrid(self):
        from hmmmph.types import AttributionBatch, expand_revcomp_motifs

        motifs = expand_revcomp_motifs([make_motif(L=5, seed=0), make_motif(L=8, seed=1)])
        maps = [make_planted_attr_map(motifs[0], planted=12, N=60, seed=s) for s in range(6)]
        attr_arr = np.stack([m.attributions for m in maps]).astype(np.float32)
        base_arr = np.stack([m.base_indices() for m in maps]).astype(np.uint8)
        batch = AttributionBatch(attributions=attr_arr, base_indices=base_arr)

        trans = np.full(len(motifs), 0.05 / len(motifs))
        decoder = ViterbiDecoder(
            motifs,
            trans,
            background_model="two_state",
            expected_quiet_len=200.0,
            expected_active_len=150.0,
        )
        seq_res = [
            (
                str(i),
                decoder.annotate(
                    AttributionMap(
                        sequence=m.sequence,
                        attributions=m.attributions.astype(np.float32).astype(np.float64),
                    ),
                    sigma2=0.05,
                    sigma2_bg=0.05,
                    seq_weight=0.25,
                    emission_model="gaussian_bayes",
                    attr_mode="hybrid",
                    sigma2_bg_proj=0.05,
                    sigma2_bg_quiet=0.01,
                    sigma2_bg_quiet_proj=0.01,
                ),
            )
            for i, m in enumerate(maps)
        ]
        batch_1 = decoder.annotate_batch(
            batch,
            sigma2=0.05,
            sigma2_bg=0.05,
            seq_weight=0.25,
            emission_model="gaussian_bayes",
            attr_mode="hybrid",
            sigma2_bg_proj=0.05,
            sigma2_bg_quiet=0.01,
            sigma2_bg_quiet_proj=0.01,
            n_workers=1,
            chunk_size=2,
        )
        batch_2 = decoder.annotate_batch(
            batch,
            sigma2=0.05,
            sigma2_bg=0.05,
            seq_weight=0.25,
            emission_model="gaussian_bayes",
            attr_mode="hybrid",
            sigma2_bg_proj=0.05,
            sigma2_bg_quiet=0.01,
            sigma2_bg_quiet_proj=0.01,
            n_workers=2,
            chunk_size=2,
        )
        assert len(batch_1) == len(batch_2) == len(seq_res)
        for (sid_s, a_s), (sid_1, a_1), (sid_2, a_2) in zip(seq_res, batch_1, batch_2):
            assert sid_s == sid_1 == sid_2
            assert [(x.motif_name, x.strand, x.start, x.end) for x in a_s] == [
                (x.motif_name, x.strand, x.start, x.end) for x in a_1
            ]
            assert [(x.motif_name, x.strand, x.start, x.end) for x in a_s] == [
                (x.motif_name, x.strand, x.start, x.end) for x in a_2
            ]
            for x, y in zip(a_s, a_2):
                assert np.isclose(x.alpha, y.alpha, rtol=1e-6, atol=1e-6)
                assert np.isclose(x.log_score, y.log_score, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("bg_model", ["single", "two_state"])
    @pytest.mark.parametrize("attr_mode", ["projected", "hybrid", "hypothetical"])
    @pytest.mark.parametrize("seq_weight", [0.0, 0.25, 1.0])
    def test_fused_gb_pruning_exact_parity_all_modes(self, bg_model, attr_mode, seq_weight):
        """Background-floor branch-and-bound pruning matches scalar decoding bit-for-bit."""
        from hmmmph.types import AttributionBatch

        m1 = make_motif(L=6, seed=1)
        m2 = make_motif(L=10, seed=2)
        motifs = [m1, m1.reverse_complement(), m2, m2.reverse_complement()]
        N = 120
        maps = []
        for s in range(6):
            am = make_planted_attr_map(
                m1 if s % 2 == 0 else m2,
                planted=25 + 5 * s,
                N=N,
                true_alpha=1.8 if s % 2 == 0 else 1.2,
                sigma2=0.5,
                seed=50 + s,
            )
            maps.append(am)
        attrs = np.stack([m.attributions.astype(np.float32) for m in maps], axis=0)
        bases = np.stack([m.base_indices() for m in maps], axis=0)
        batch_4 = AttributionBatch(attributions=attrs, base_indices=bases)

        decoder = ViterbiDecoder(
            motifs,
            trans_motif=0.02,
            bg_freqs=np.array([0.2, 0.3, 0.3, 0.2]),
            background_model=bg_model,
            length_neutral_transitions=True,
        )
        ref = [
            decoder.annotate(
                AttributionMap(
                    sequence=m.sequence,
                    attributions=m.attributions.astype(np.float32).astype(np.float64),
                ),
                sigma2=0.08,
                sigma2_bg=0.08,
                bg_freqs=np.array([0.2, 0.3, 0.3, 0.2]),
                seq_weight=seq_weight,
                emission_model="gaussian_bayes",
                attr_mode=attr_mode,
                sigma2_bg_proj=0.08,
                sigma2_bg_quiet=0.02,
                sigma2_bg_quiet_proj=0.02,
            )
            for m in maps
        ]
        got = decoder.annotate_batch(
            batch_4,
            sigma2=0.08,
            sigma2_bg=0.08,
            bg_freqs=np.array([0.2, 0.3, 0.3, 0.2]),
            seq_weight=seq_weight,
            emission_model="gaussian_bayes",
            attr_mode=attr_mode,
            sigma2_bg_proj=0.08,
            sigma2_bg_quiet=0.02,
            sigma2_bg_quiet_proj=0.02,
            n_workers=1,
            chunk_size=3,
        )
        for a_ref, (_, a_got) in zip(ref, got):
            assert [(x.motif_name, x.strand, x.start, x.end) for x in a_ref] == [
                (x.motif_name, x.strand, x.start, x.end) for x in a_got
            ]
            for x, y in zip(a_ref, a_got):
                assert np.isclose(x.alpha, y.alpha, rtol=1e-4, atol=1e-4)
                assert np.isclose(x.log_score, y.log_score, rtol=1e-4, atol=1e-4)

        if attr_mode == "projected":
            row_i = np.arange(len(maps), dtype=np.int64)[:, None]
            col_i = np.arange(N, dtype=np.int64)[None, :]
            scalar_attrs = attrs[row_i, bases, col_i]
            batch_2d = AttributionBatch(attributions=scalar_attrs, base_indices=bases)
            assert batch_2d.is_projected_scalar
            got_2d = decoder.annotate_batch(
                batch_2d,
                sigma2=0.08,
                sigma2_bg=0.08,
                bg_freqs=np.array([0.2, 0.3, 0.3, 0.2]),
                seq_weight=seq_weight,
                emission_model="gaussian_bayes",
                attr_mode="projected",
                sigma2_bg_proj=0.08,
                sigma2_bg_quiet=0.02,
                sigma2_bg_quiet_proj=0.02,
                n_workers=1,
                chunk_size=3,
            )
            for (_, a_4), (_, a_2) in zip(got, got_2d):
                assert [(x.motif_name, x.strand, x.start, x.end) for x in a_4] == [
                    (x.motif_name, x.strand, x.start, x.end) for x in a_2
                ]
            # Compact 2-D batch rejects hybrid/hypothetical/gaussian
            with pytest.raises(ValueError, match="projected"):
                decoder.annotate_batch(
                    batch_2d,
                    sigma2=0.08,
                    sigma2_bg=0.08,
                    emission_model="gaussian_bayes",
                    attr_mode="hybrid",
                )
            with pytest.raises(ValueError, match="projected"):
                decoder.annotate_batch(
                    batch_2d,
                    sigma2=0.08,
                    sigma2_bg=0.08,
                    emission_model="gaussian",
                    attr_mode="projected",
                )
