"""Tests for exact semi-Markov Forward–Backward posterior inference."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import h5py
import numpy as np
import pytest

from hmmmph.cli import _build_parser, _run_annotate
from hmmmph.emission import score_matrix
from hmmmph.io import (
    load_annotations,
    project_annotations_to_genome,
    write_annotations,
    write_genomic_hits_tsv,
)
from hmmmph.report import write_report
from hmmmph.types import Annotation, AttributionBatch, AttributionMap, Motif, pack_bases_2bit
from hmmmph.viterbi import ForwardBackwardResult, ViterbiDecoder, annotate, viterbi


def _logsumexp(vals: np.ndarray | list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.max(arr))
    if not math.isfinite(m):
        return m
    return m + float(np.log(np.sum(np.exp(arr - m))))


def _make_motif(name: str, consensus: str, scale: float = 1.0, strand: str = "+") -> Motif:
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    L = len(consensus)
    pwm = np.full((4, L), 0.02, dtype=np.float64)
    cwm = np.full((4, L), -0.1 * scale, dtype=np.float64)
    for j, ch in enumerate(consensus):
        b = base_map[ch]
        pwm[b, j] = 0.94
        cwm[b, j] = 1.0 * scale
    return Motif(
        name=name,
        pwm=pwm,
        mean_hyp_contrib=cwm,
        strand=strand,
        n_seqlets=100,
        contrib_scores=pwm * cwm,
    )


def _brute_force_single(
    scores: np.ndarray,
    lengths: np.ndarray,
    log_trans: np.ndarray,
    log_stay: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Enumerate all valid single-state semi-Markov segmentations of [0, N)."""
    K = lengths.shape[0]
    N = scores.shape[1]
    bg = scores[K]

    paths: list[tuple[float, list[tuple[int, int, int]]]] = []

    def dfs(pos: int, score_acc: float, segs: list[tuple[int, int, int]]) -> None:
        if pos == N:
            paths.append((score_acc, list(segs)))
            return
        # Background step
        segs.append((-1, pos, pos + 1))
        dfs(pos + 1, score_acc + log_stay + bg[pos], segs)
        segs.pop()
        # Motif steps
        for m in range(K):
            L = int(lengths[m])
            if pos + L <= N and np.isfinite(scores[m, pos]):
                segs.append((m, pos, pos + L))
                dfs(pos + L, score_acc + log_trans[m] + scores[m, pos], segs)
                segs.pop()

    dfs(0, 0.0, [])
    log_weights = np.array([w for w, _ in paths], dtype=np.float64)
    log_z = _logsumexp(log_weights)
    probs = np.exp(log_weights - log_z)

    bg_post = np.zeros(N, dtype=np.float64)
    seg_post = np.zeros((K, N), dtype=np.float64)
    for p, (_, segs) in zip(probs, paths):
        for m, s, _ in segs:
            if m == -1:
                bg_post[s] += p
            else:
                seg_post[m, s] += p
    return log_z, bg_post, seg_post


def _brute_force_two_state(
    scores: np.ndarray,
    lengths: np.ndarray,
    two_state_trans: tuple[np.ndarray, float, float, float, float, float, float],
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate all valid two-state semi-Markov segmentations of [0, N)."""
    log_trans_a, log_qq, log_qa, log_aq, log_aa, log_init_q, log_init_a = two_state_trans
    K = lengths.shape[0]
    N = scores.shape[1]
    bg_q = scores[K]
    bg_a = scores[K + 1]

    paths: list[tuple[float, list[tuple[int, int, int]]]] = []

    # state: 0 = quiet, 1 = active
    def dfs(pos: int, state: int, score_acc: float, segs: list[tuple[int, int, int]]) -> None:
        if pos == N:
            paths.append((score_acc, list(segs)))
            return
        if state == 0:
            segs.append((-2, pos, pos + 1))
            dfs(pos + 1, 0, score_acc + log_qq + bg_q[pos], segs)
            segs.pop()
            segs.append((-1, pos, pos + 1))
            dfs(pos + 1, 1, score_acc + log_qa + bg_a[pos], segs)
            segs.pop()
        else:
            segs.append((-2, pos, pos + 1))
            dfs(pos + 1, 0, score_acc + log_aq + bg_q[pos], segs)
            segs.pop()
            segs.append((-1, pos, pos + 1))
            dfs(pos + 1, 1, score_acc + log_aa + bg_a[pos], segs)
            segs.pop()
            for m in range(K):
                L = int(lengths[m])
                if pos + L <= N and np.isfinite(scores[m, pos]):
                    segs.append((m, pos, pos + L))
                    dfs(pos + L, 1, score_acc + log_trans_a[m] + scores[m, pos], segs)
                    segs.pop()

    dfs(0, 0, log_init_q, [])
    dfs(0, 1, log_init_a, [])

    log_weights = np.array([w for w, _ in paths], dtype=np.float64)
    log_z = _logsumexp(log_weights)
    probs = np.exp(log_weights - log_z)

    bg_q_post = np.zeros(N, dtype=np.float64)
    bg_a_post = np.zeros(N, dtype=np.float64)
    seg_post = np.zeros((K, N), dtype=np.float64)
    for p, (_, segs) in zip(probs, paths):
        for m, s, _ in segs:
            if m == -2:
                bg_q_post[s] += p
            elif m == -1:
                bg_a_post[s] += p
            else:
                seg_post[m, s] += p
    return log_z, bg_q_post, bg_a_post, seg_post


class TestForwardBackwardExactness:
    @pytest.mark.parametrize("length_neutral", [False, True])
    def test_single_state_matches_brute_force(self, length_neutral: bool) -> None:
        rng = np.random.default_rng(42)
        motifs = [_make_motif("M1", "ACG"), _make_motif("M2", "TTGG")]
        N = 10
        decoder = ViterbiDecoder(
            motifs,
            trans_motif=0.05,
            background_model="single",
            length_neutral_transitions=length_neutral,
        )
        scores = np.full((3, N), -np.inf, dtype=np.float64)
        scores[0, : N - 2] = rng.normal(-1.0, 2.0, size=N - 2)
        scores[1, : N - 3] = rng.normal(-1.5, 2.5, size=N - 3)
        scores[1, 2] = -np.inf  # verify -inf entries are handled cleanly
        scores[2, :] = rng.normal(-1.0, 0.5, size=N)

        fb = decoder.forward_backward(scores)
        seg_post = decoder.segment_posteriors(scores, fb=fb)
        bf_log_z, bf_bg, bf_seg = _brute_force_single(
            scores, decoder.params.lengths, decoder.params.log_trans, decoder.params.log_stay
        )

        assert isinstance(fb, ForwardBackwardResult)
        assert fb.alpha_q is None and fb.beta_q is None and fb.bg_quiet_posterior is None
        assert math.isclose(fb.log_z, bf_log_z, abs_tol=1e-11)
        assert math.isclose(fb.log_z, float(fb.beta_a[0]), abs_tol=1e-11)
        np.testing.assert_allclose(fb.bg_active_posterior, bf_bg, atol=1e-11)
        np.testing.assert_allclose(fb.any_motif_posterior, 1.0 - bf_bg, atol=1e-11)
        np.testing.assert_allclose(seg_post, bf_seg, atol=1e-11)

        # Partition of unity at every position t
        cov = np.zeros(N, dtype=np.float64)
        for m_idx, m in enumerate(motifs):
            for s in range(N - m.length + 1):
                cov[s : s + m.length] += seg_post[m_idx, s]
        np.testing.assert_allclose(cov + fb.bg_active_posterior, np.ones(N), atol=1e-11)

    @pytest.mark.parametrize("length_neutral", [False, True])
    def test_two_state_matches_brute_force(self, length_neutral: bool) -> None:
        rng = np.random.default_rng(123)
        motifs = [_make_motif("M1", "ACG"), _make_motif("M2", "TTGG"), _make_motif("M3", "CCA")]
        N = 9
        decoder = ViterbiDecoder(
            motifs,
            trans_motif=np.array([0.04, 0.03, 0.02]),
            background_model="two_state",
            expected_quiet_len=10.0,
            expected_active_len=8.0,
            length_neutral_transitions=length_neutral,
        )
        scores = np.full((5, N), -np.inf, dtype=np.float64)
        for m_idx, m in enumerate(motifs):
            scores[m_idx, : N - m.length + 1] = rng.normal(-0.5, 2.0, size=N - m.length + 1)
        scores[0, 1] = -np.inf
        scores[3, :] = rng.normal(-0.8, 0.7, size=N)  # bg_quiet
        scores[4, :] = rng.normal(-1.2, 0.6, size=N)  # bg_active

        fb = decoder.forward_backward(scores)
        seg_post = decoder.segment_posteriors(scores, fb=fb)
        bf_log_z, bf_q, bf_a, bf_seg = _brute_force_two_state(
            scores, decoder.params.lengths, decoder._two_state_trans
        )

        assert fb.bg_quiet_posterior is not None
        assert fb.alpha_q is not None and fb.beta_q is not None
        assert math.isclose(fb.log_z, bf_log_z, abs_tol=1e-11)
        log_z_bwd = _logsumexp(
            [
                decoder._two_state_trans[5] + fb.beta_q[0],
                decoder._two_state_trans[6] + fb.beta_a[0],
            ]
        )
        assert math.isclose(fb.log_z, log_z_bwd, abs_tol=1e-11)
        np.testing.assert_allclose(fb.bg_quiet_posterior, bf_q, atol=1e-11)
        np.testing.assert_allclose(fb.bg_active_posterior, bf_a, atol=1e-11)
        np.testing.assert_allclose(fb.any_motif_posterior, 1.0 - bf_q - bf_a, atol=1e-11)
        np.testing.assert_allclose(seg_post, bf_seg, atol=1e-11)

        # Exact partition of unity at every position t
        cov = np.zeros(N, dtype=np.float64)
        for m_idx, m in enumerate(motifs):
            for s in range(N - m.length + 1):
                cov[s : s + m.length] += seg_post[m_idx, s]
        np.testing.assert_allclose(
            cov + fb.bg_quiet_posterior + fb.bg_active_posterior, np.ones(N), atol=1e-11
        )


class TestPosteriorDiagnostics:
    def test_paralog_ambiguity_vs_unambiguous_hit(self) -> None:
        # Two identical paralog motifs competing on a strong planted site
        m1 = _make_motif("PARALOG_A", "GATAAG", scale=2.0)
        m2 = _make_motif("PARALOG_B", "GATAAG", scale=2.0)
        seq = "CCCCCCCCCC" + "GATAAG" + "CCCCCCCCCC"
        attrs = np.zeros((4, len(seq)), dtype=np.float64)
        attrs[:, 10:16] = m1.mean_hyp_contrib * 1.5
        am = AttributionMap(sequence=seq, attributions=attrs)

        # Single unambiguous motif -> both posterior_prob and motif_occupancy ~ 1.0
        anns_single = annotate(
            am,
            [m1],
            trans_motif=0.05,
            sigma2=0.1,
            sigma2_bg=0.1,
            emission_model="gaussian_bayes",
            attr_mode="projected",
            background_model="two_state",
            sigma2_bg_proj=0.1,
            sigma2_bg_quiet=0.01,
            sigma2_bg_quiet_proj=0.01,
            compute_posteriors=True,
        )
        assert len(anns_single) == 1
        assert anns_single[0].posterior_prob is not None
        assert anns_single[0].motif_occupancy is not None
        assert anns_single[0].posterior_prob > 0.99
        assert anns_single[0].motif_occupancy > 0.99

        # Competing identical paralogs -> posterior_prob ~ 0.50, motif_occupancy ~ 1.0
        anns_comp = annotate(
            am,
            [m1, m2],
            trans_motif=0.025,
            sigma2=0.1,
            sigma2_bg=0.1,
            emission_model="gaussian_bayes",
            attr_mode="projected",
            background_model="two_state",
            sigma2_bg_proj=0.1,
            sigma2_bg_quiet=0.01,
            sigma2_bg_quiet_proj=0.01,
            compute_posteriors=True,
        )
        assert len(anns_comp) == 1
        assert anns_comp[0].posterior_prob is not None
        assert anns_comp[0].motif_occupancy is not None
        assert 0.45 <= anns_comp[0].posterior_prob <= 0.55
        assert anns_comp[0].motif_occupancy > 0.99

    def test_viterbi_convenience_compute_posteriors(self) -> None:
        m = _make_motif("M", "ACGTAC", scale=1.5)
        seq = "TTTT" + "ACGTAC" + "TTTT"
        attrs = np.zeros((4, len(seq)), dtype=np.float64)
        attrs[:, 4:10] = m.mean_hyp_contrib
        am = AttributionMap(sequence=seq, attributions=attrs)
        scores, alphas = score_matrix(am, [m], sigma2=0.2, sigma2_bg=0.2)
        anns_no = viterbi(scores, alphas, [m], trans_motif=0.05)
        anns_yes = viterbi(scores, alphas, [m], trans_motif=0.05, compute_posteriors=True)
        assert len(anns_no) == len(anns_yes) == 1
        assert anns_no[0].posterior_prob is None
        assert anns_yes[0].posterior_prob is not None
        assert anns_yes[0].motif_occupancy is not None
        assert 0.0 <= anns_yes[0].posterior_prob <= anns_yes[0].motif_occupancy <= 1.0


class TestFusedGaussianBayesParity:
    @pytest.mark.parametrize("bg_model", ["single", "two_state"])
    @pytest.mark.parametrize("attr_mode", ["projected", "hybrid"])
    def test_fused_batch_matches_exact_score_matrix_posteriors(
        self, bg_model: str, attr_mode: str
    ) -> None:
        rng = np.random.default_rng(7)
        motifs = [
            _make_motif("M1", "GATAAG", scale=1.4),
            _make_motif("M2", "CACGTG", scale=1.2),
            _make_motif("M3", "TATAAA", scale=1.3),
            _make_motif("M4", "GGGCGGCC", scale=1.1),
        ]
        N = 80
        n_seqs = 6
        bases_list = []
        attrs_3d = rng.normal(0.0, 0.08, size=(n_seqs, 4, N)).astype(np.float32)
        base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
        for i in range(n_seqs):
            b = rng.integers(0, 4, size=N, dtype=np.uint8)
            # Plant 1-2 motifs per sequence at varying strengths
            for j, ch in enumerate("GATAAG"):
                b[15 + j] = base_map[ch]
            attrs_3d[i, :, 15:21] += (motifs[0].mean_hyp_contrib * (0.6 + 0.3 * i)).astype(
                np.float32
            )
            if i % 2 == 0:
                for j, ch in enumerate("GGGCGGCC"):
                    b[45 + j] = base_map[ch]
                attrs_3d[i, :, 45:53] += (motifs[3].mean_hyp_contrib * 1.1).astype(np.float32)
            bases_list.append(b)
        packed = pack_bases_2bit(np.stack(bases_list, axis=0))

        if attr_mode == "projected":
            # Test compact 2-D scalar AttributionBatch path as well
            scalar = np.empty((n_seqs, N), dtype=np.float32)
            for i in range(n_seqs):
                scalar[i] = attrs_3d[i, bases_list[i], np.arange(N)]
            batch = AttributionBatch(
                attributions=scalar,
                packed_bases=packed,
                sequence_ids=[str(i) for i in range(n_seqs)],
            )
        else:
            batch = AttributionBatch(
                attributions=attrs_3d,
                packed_bases=packed,
                sequence_ids=[str(i) for i in range(n_seqs)],
            )

        decoder = ViterbiDecoder(
            motifs,
            trans_motif=0.01,
            background_model=bg_model,
            length_neutral_transitions=True,
        )
        kw = dict(
            sigma2=0.08,
            sigma2_bg=0.08,
            sigma2_bg_proj=0.08,
            sigma2_bg_quiet=0.01,
            sigma2_bg_quiet_proj=0.01,
            seq_weight=0.25,
            emission_model="gaussian_bayes",
            attr_mode=attr_mode,
            alpha_mu=np.full(len(motifs), 1.0),
            alpha_sigma=np.full(len(motifs), 0.5),
        )
        res_no = decoder.annotate_batch(batch, compute_posteriors=False, n_workers=2, **kw)
        res_yes = decoder.annotate_batch(batch, compute_posteriors=True, n_workers=2, **kw)

        # Reference exact unpruned per-sequence decoding
        maps = batch.to_attribution_maps()
        total_hits = 0
        for i in range(n_seqs):
            anns_no = res_no[i][1]
            anns_yes = res_yes[i][1]
            anns_ref = decoder.annotate(maps[i], compute_posteriors=True, **kw)

            # Bit-for-bit identical Viterbi hits between compute_posteriors False & True
            assert len(anns_no) == len(anns_yes) == len(anns_ref)
            for a0, a1, ar in zip(anns_no, anns_yes, anns_ref):
                total_hits += 1
                assert (a0.motif_name, a0.start, a0.end, a0.strand) == (
                    a1.motif_name,
                    a1.start,
                    a1.end,
                    a1.strand,
                )
                assert a0.alpha == a1.alpha
                assert a0.log_score == a1.log_score
                assert a0.posterior_prob is None and a0.motif_occupancy is None
                assert a1.posterior_prob is not None and a1.motif_occupancy is not None
                assert ar.posterior_prob is not None and ar.motif_occupancy is not None
                assert abs(a1.posterior_prob - ar.posterior_prob) < 1e-4
                assert abs(a1.motif_occupancy - ar.motif_occupancy) < 1e-4
                assert a1.posterior_prob <= a1.motif_occupancy + 1e-12
        assert total_hits >= n_seqs


class TestPosteriorIOCliAndReport:
    def test_tsv_round_trip_with_and_without_posteriors(self, tmp_path: Path) -> None:
        anns_plain = [("0", [Annotation("M1", 10, 16, 1.2, 12.5, "+")])]
        p_plain = tmp_path / "plain.tsv"
        write_annotations(p_plain, anns_plain)
        hdr_plain = p_plain.read_text().splitlines()[0]
        assert hdr_plain == "sequence_id\tmotif_name\tstrand\tstart\tend\talpha\tlog_score"
        loaded_plain = load_annotations(p_plain)
        assert loaded_plain["0"][0].posterior_prob is None
        assert loaded_plain["0"][0].motif_occupancy is None

        anns_post = [
            (
                "0",
                [
                    Annotation(
                        "M1", 10, 16, 1.2, 12.5, "+", posterior_prob=0.91, motif_occupancy=0.98
                    )
                ],
            )
        ]
        p_post = tmp_path / "post.tsv"
        write_annotations(p_post, anns_post)
        hdr_post = p_post.read_text().splitlines()[0]
        assert (
            hdr_post == "sequence_id\tmotif_name\tstrand\tstart\tend\talpha\tlog_score"
            "\tposterior_prob\tmotif_occupancy"
        )
        loaded_post = load_annotations(p_post)
        assert math.isclose(loaded_post["0"][0].posterior_prob or 0.0, 0.91, rel_tol=1e-5)
        assert math.isclose(loaded_post["0"][0].motif_occupancy or 0.0, 0.98, rel_tol=1e-5)

        # Genomic projection & TSV export carry posteriors
        ghits = project_annotations_to_genome(anns_post, {"0": ("chr1", 1000)})
        assert len(ghits) == 1
        assert ghits[0].posterior_prob == 0.91
        assert ghits[0].motif_occupancy == 0.98
        g_tsv = tmp_path / "genomic.tsv"
        write_genomic_hits_tsv(g_tsv, ghits)
        g_hdr = g_tsv.read_text().splitlines()[0]
        assert g_hdr.endswith("\tposterior_prob\tmotif_occupancy")

    def test_cli_posteriors_min_posterior_and_report(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(11)
        m = _make_motif("pos_pattern_0", "GATAAG", scale=2.0)
        L, N, n_seqs = m.length, 100, 6

        # Write minimal TF-MoDISco H5
        h5_path = tmp_path / "modisco.h5"
        with h5py.File(h5_path, "w") as f:
            p0 = f.create_group("pos_patterns").create_group("pattern_0")
            p0.create_dataset("sequence", data=m.pwm.T)
            p0.create_dataset("hypothetical_contribs", data=m.mean_hyp_contrib.T)
            p0.create_dataset("contrib_scores", data=m.cwm_contrib.T)
            sq = p0.create_group("seqlets")
            seqlet_hyps = np.stack(
                [m.mean_hyp_contrib.T + rng.normal(0, 0.05, size=(L, 4)) for _ in range(12)],
                axis=0,
            )
            sq.create_dataset("hypothetical_contribs", data=seqlet_hyps)
            sq.create_dataset("example_idx", data=np.arange(n_seqs, dtype=np.int64))
            sq.create_dataset("start", data=np.full(n_seqs, 40, dtype=np.int64))
            sq.create_dataset("end", data=np.full(n_seqs, 40 + L, dtype=np.int64))
            sq.create_dataset("is_revcomp", data=np.zeros(n_seqs, dtype=bool))

        # Write OHE & attr .npz with strong planted sites
        ohe = np.zeros((n_seqs, 4, N), dtype=np.float32)
        attr = rng.normal(0.0, 0.02, size=(n_seqs, 4, N)).astype(np.float32)
        base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
        for i in range(n_seqs):
            b = rng.integers(0, 4, size=N)
            for j, ch in enumerate("GATAAG"):
                b[40 + j] = base_map[ch]
            ohe[i, b, np.arange(N)] = 1.0
            attr[i, :, 40 : 40 + L] += (m.mean_hyp_contrib * 1.2).astype(np.float32)

        ohe_path = tmp_path / "ohe.npz"
        attr_path = tmp_path / "attr.npz"
        np.savez(ohe_path, arr_0=ohe)
        np.savez(attr_path, arr_0=attr)

        out_tsv = tmp_path / "hits_post.tsv"
        args = _build_parser().parse_args(
            [
                "annotate",
                "--motifs",
                str(h5_path),
                "--attr",
                str(attr_path),
                "--ohe",
                str(ohe_path),
                "--output",
                str(out_tsv),
                "--posteriors",
                "--min-posterior",
                "0.5",
                "--no-revcomp",
            ]
        )
        assert args.posteriors is True
        assert args.min_posterior == 0.5
        assert args.min_occupancy == 0.0
        _run_annotate(args)

        loaded = load_annotations(out_tsv)
        assert len(loaded) == n_seqs
        for anns in loaded.values():
            assert len(anns) >= 1
            for a in anns:
                assert a.posterior_prob is not None and a.posterior_prob >= 0.5
                assert a.motif_occupancy is not None and a.motif_occupancy >= a.posterior_prob

        # Verify --min-occupancy auto-enables --posteriors and validates bounds
        out_occ_tsv = tmp_path / "hits_occ.tsv"
        args_occ = _build_parser().parse_args(
            [
                "annotate",
                "--motifs",
                str(h5_path),
                "--attr",
                str(attr_path),
                "--ohe",
                str(ohe_path),
                "--output",
                str(out_occ_tsv),
                "--no-posteriors",
                "--min-occupancy",
                "0.8",
                "--no-revcomp",
            ]
        )
        assert args_occ.posteriors is False
        assert args_occ.min_occupancy == 0.8
        _run_annotate(args_occ)
        loaded_occ = load_annotations(out_occ_tsv)
        assert len(loaded_occ) == n_seqs
        for anns in loaded_occ.values():
            assert len(anns) >= 1
            for a in anns:
                assert a.posterior_prob is not None
                assert a.motif_occupancy is not None and a.motif_occupancy >= 0.8

        args_bad = _build_parser().parse_args(
            [
                "annotate",
                "--motifs",
                str(h5_path),
                "--attr",
                str(attr_path),
                "--ohe",
                str(ohe_path),
                "--output",
                str(tmp_path / "bad.tsv"),
                "--min-occupancy",
                "1.5",
            ]
        )
        with pytest.raises(ValueError, match="--min-occupancy"):
            _run_annotate(args_bad)

        # Verify report surfaces posterior columns in HTML and companion TSV
        rep_html = tmp_path / "report.html"
        tsv_dir = tmp_path / "tsvs"
        write_report(
            annotations_path=out_tsv,
            motifs_path=h5_path,
            output_path=rep_html,
            tsv_dir=tsv_dir,
        )
        html_text = rep_html.read_text()
        assert "Mean P(hit)" in html_text
        assert "Mean P(any)" in html_text
        with (tsv_dir / "motif_report.tsv").open() as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            assert reader.fieldnames is not None
            assert "mean_posterior" in reader.fieldnames
            assert "median_posterior" in reader.fieldnames
            assert "mean_occupancy" in reader.fieldnames
            row = next(reader)
            assert float(row["mean_posterior"]) >= 0.5
            assert float(row["mean_occupancy"]) >= float(row["mean_posterior"]) - 1e-4
