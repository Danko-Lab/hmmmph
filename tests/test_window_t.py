"""Unit tests for multivariate window Student-t (``window_t``), ``llr``, and ``hit_cosine``."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hmmmph.emission import score_matrix
from hmmmph.io import (
    AnnotationWriter,
    load_annotations,
    project_annotations_to_genome,
    write_annotations,
    write_genomic_hits_tsv,
)
from hmmmph.params import make_trans_motif
from hmmmph.types import (
    Annotation,
    AttributionBatch,
    AttributionMap,
    Motif,
    expand_revcomp_motifs,
)
from hmmmph.viterbi import ViterbiDecoder

_BASES = np.array(list("ACGT"))


def _make_motif(name: str, consensus: str, scale: float = 1.0, n_seqlets: int = 100) -> Motif:
    L = len(consensus)
    pwm = np.full((4, L), 0.02, dtype=np.float64)
    cwm_hyp = np.full((4, L), -0.15 * scale, dtype=np.float64)
    cwm_proj = np.zeros((4, L), dtype=np.float64)
    idx_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    for j, ch in enumerate(consensus):
        b = idx_map[ch]
        pwm[b, j] = 0.94
        cwm_hyp[b, j] = 0.45 * scale
        cwm_proj[b, j] = 0.45 * scale
    return Motif(
        name=name,
        pwm=pwm,
        mean_hyp_contrib=cwm_hyp,
        n_seqlets=n_seqlets,
        contrib_scores=cwm_proj,
    )


def _implant_synthetic_batch(
    motifs_fwd: list[Motif],
    n_seqs: int = 12,
    seq_len: int = 140,
    seed: int = 123,
) -> tuple[list[AttributionMap], AttributionBatch, AttributionBatch]:
    rng = np.random.default_rng(seed)
    base_idx = rng.integers(0, 4, size=(n_seqs, seq_len), dtype=np.uint8)
    attrs = rng.normal(0.0, 0.05, size=(n_seqs, 4, seq_len)).astype(np.float32)
    # Zero-center hypothetical channels per position
    attrs -= attrs.mean(axis=1, keepdims=True)

    for i in range(n_seqs):
        m = motifs_fwd[i % len(motifs_fwd)]
        L = m.length
        st = 20 + (i * 7) % 40
        amp = 0.8 + 0.3 * (i % 4)
        cons = np.argmax(m.pwm, axis=0)
        base_idx[i, st : st + L] = cons
        attrs[i, :, st : st + L] += (amp * m.mean_hyp_contrib).astype(np.float32)

        # Also plant a secondary motif or high-energy noisy spike
        st2 = 85 + (i * 5) % 25
        if i % 2 == 0:
            m2 = motifs_fwd[(i + 1) % len(motifs_fwd)].reverse_complement()
            L2 = m2.length
            base_idx[i, st2 : st2 + L2] = np.argmax(m2.pwm, axis=0)
            attrs[i, :, st2 : st2 + L2] += (0.7 * m2.mean_hyp_contrib).astype(np.float32)
        else:
            # High-variance uncorrelated spike
            spike = rng.normal(0.0, 0.8, size=(4, 10)).astype(np.float32)
            spike -= spike.mean(axis=0, keepdims=True)
            attrs[i, :, st2 : st2 + 10] += spike

    maps = [
        AttributionMap(
            sequence="".join(_BASES[base_idx[i]]),
            attributions=attrs[i].astype(np.float64),
        )
        for i in range(n_seqs)
    ]
    batch_4ch = AttributionBatch(
        attrs,
        base_indices=base_idx,
        sequence_ids=[f"seq_{i}" for i in range(n_seqs)],
    )
    scalar = attrs[np.arange(n_seqs)[:, None], base_idx, np.arange(seq_len)[None, :]]
    batch_scalar = AttributionBatch(
        np.ascontiguousarray(scalar, dtype=np.float32),
        base_indices=base_idx,
        sequence_ids=[f"seq_{i}" for i in range(n_seqs)],
    )
    return maps, batch_4ch, batch_scalar


@pytest.mark.parametrize("attr_mode", ["projected", "hypothetical", "hybrid"])
@pytest.mark.parametrize("alpha_mu", [0.0, 1.0])
def test_window_t_converges_to_gaussian_bayes_as_nu_grows(attr_mode: str, alpha_mu: float) -> None:
    """As ``window_t_df -> inf``, ``window_t`` matches ``gaussian_bayes`` identically."""
    motifs = expand_revcomp_motifs([_make_motif("M1", "ACGTACGT"), _make_motif("M2", "TTAGGCCAAT")])
    maps, _, _ = _implant_synthetic_batch(motifs[::2], n_seqs=2, seq_len=130, seed=7)
    s_gb, a_gb = score_matrix(
        maps[0],
        motifs,
        sigma2=0.05,
        sigma2_bg=0.05,
        emission_model="gaussian_bayes",
        attr_mode=attr_mode,
        alpha_mu=alpha_mu,
        alpha_sigma=0.6,
        seq_weight=0.4,
        two_state_bg=True,
        sigma2_bg_quiet=0.005,
    )
    s_wt, a_wt = score_matrix(
        maps[0],
        motifs,
        sigma2=0.05,
        sigma2_bg=0.05,
        emission_model="window_t",
        window_t_df=1e7,
        attr_mode=attr_mode,
        alpha_mu=alpha_mu,
        alpha_sigma=0.6,
        seq_weight=0.4,
        two_state_bg=True,
        sigma2_bg_quiet=0.005,
    )
    np.testing.assert_allclose(a_wt, a_gb, rtol=1e-10, atol=1e-10)
    finite = np.isfinite(s_gb)
    assert np.array_equal(finite, np.isfinite(s_wt))
    np.testing.assert_allclose(s_wt[finite], s_gb[finite], rtol=1e-4, atol=1e-4)


def test_window_t_penalizes_low_cosine_high_energy_spikes() -> None:
    """For equal inner product, ``window_t`` strictly prefers high-cosine clean hits over spikes."""
    motif = _make_motif("M1", "ACGTACGT", scale=1.0)
    L = motif.length
    # Clean window: exact copy of motif CWM (cosine = 1.0)
    clean_attr = np.zeros((4, L), dtype=np.float64)
    clean_attr[:] = motif.cwm_contrib
    # Noisy spike window: same inner product with motif CWM, plus large orthogonal energy
    orth = np.zeros((4, L), dtype=np.float64)
    for j, ch in enumerate("ACGTACGT"):
        b = {"A": 0, "C": 1, "G": 2, "T": 3}[ch]
        orth[b, j] = 1.0 if (j % 2 == 0) else -1.0
    # Make orth strictly orthogonal to motif.cwm_contrib along observed bases
    proj_dot = float((orth * motif.cwm_contrib).sum())
    assert abs(proj_dot) < 1e-12
    noisy_attr = clean_attr + 2.5 * orth

    clean_map = AttributionMap(sequence="ACGTACGT", attributions=clean_attr)
    noisy_map = AttributionMap(sequence="ACGTACGT", attributions=noisy_attr)

    # Under gaussian_bayes, motif - bg_active LLR is identical for both windows
    sg_c, _ = score_matrix(
        clean_map,
        [motif],
        sigma2=0.05,
        sigma2_bg=0.05,
        emission_model="gaussian_bayes",
        attr_mode="projected",
        alpha_mu=0.0,
        alpha_sigma=0.8,
        seq_weight=0.0,
    )
    sg_n, _ = score_matrix(
        noisy_map,
        [motif],
        sigma2=0.05,
        sigma2_bg=0.05,
        emission_model="gaussian_bayes",
        attr_mode="projected",
        alpha_mu=0.0,
        alpha_sigma=0.8,
        seq_weight=0.0,
    )
    llr_gb_clean = float(sg_c[0, 0] - sg_c[1].sum())
    llr_gb_noisy = float(sg_n[0, 0] - sg_n[1].sum())
    assert math.isclose(llr_gb_clean, llr_gb_noisy, rel_tol=1e-9, abs_tol=1e-9)

    # Under window_t, clean hit has strictly higher LLR than low-cosine noisy spike
    sw_c, _ = score_matrix(
        clean_map,
        [motif],
        sigma2=0.05,
        sigma2_bg=0.05,
        emission_model="window_t",
        window_t_df=12.0,
        attr_mode="projected",
        alpha_mu=0.0,
        alpha_sigma=0.8,
        seq_weight=0.0,
    )
    sw_n, _ = score_matrix(
        noisy_map,
        [motif],
        sigma2=0.05,
        sigma2_bg=0.05,
        emission_model="window_t",
        window_t_df=12.0,
        attr_mode="projected",
        alpha_mu=0.0,
        alpha_sigma=0.8,
        seq_weight=0.0,
    )
    llr_wt_clean = float(sw_c[0, 0] - sw_c[1].sum())
    llr_wt_noisy = float(sw_n[0, 0] - sw_n[1].sum())
    assert llr_wt_clean > llr_wt_noisy + 2.0


@pytest.mark.parametrize("bg_model", ["single", "two_state"])
@pytest.mark.parametrize("alpha_mu", [0.0, 1.0])
def test_window_t_zero_attribution_invariance(bg_model: str, alpha_mu: float) -> None:
    """Zero-attribution sequences yield zero hits under ``window_t``."""
    motifs = expand_revcomp_motifs([_make_motif("M1", "ACGTACGT"), _make_motif("M2", "GGCCTT")])
    trans = make_trans_motif(motifs, expected_gap=10.0, prior_mode="seqlet", seqlet_exponent=0.5)
    decoder = ViterbiDecoder(motifs, trans, background_model=bg_model)
    seq_len = 80
    base_idx = np.zeros((4, seq_len), dtype=np.uint8)
    base_idx[:, 10:18] = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.uint8)
    zero_batch = AttributionBatch(
        np.zeros((4, seq_len), dtype=np.float32),
        base_indices=base_idx,
    )
    res = decoder.annotate_batch(
        zero_batch,
        sigma2_bg=0.02,
        sigma2_bg_quiet=0.002,
        emission_model="window_t",
        window_t_df=12.0,
        attr_mode="projected",
        alpha_mu=alpha_mu,
        alpha_sigma=0.8,
        seq_weight=0.4,
        compute_posteriors=True,
    )
    assert all(len(anns) == 0 for _, anns in res)


@pytest.mark.parametrize("attr_mode", ["projected", "hypothetical", "hybrid"])
@pytest.mark.parametrize("bg_model", ["single", "two_state"])
@pytest.mark.parametrize("alpha_mu", [0.0, 1.0])
def test_window_t_fused_batch_matches_reference_exact_with_posteriors(
    attr_mode: str, bg_model: str, alpha_mu: float
) -> None:
    """Fused SGEMM + Stage-0 + halo-FB ``window_t`` matches reference ``annotate()`` exactly."""
    motifs_fwd = [
        _make_motif("M1", "ACGTACGT", scale=1.0, n_seqlets=200),
        _make_motif("M2", "TTAGGCCAAT", scale=0.8, n_seqlets=80),
        _make_motif("M3", "CGCGAA", scale=0.9, n_seqlets=50),
    ]
    motifs = expand_revcomp_motifs(motifs_fwd)
    maps, batch_4ch, batch_scalar = _implant_synthetic_batch(
        motifs_fwd, n_seqs=10, seq_len=130, seed=42
    )
    trans = make_trans_motif(motifs, expected_gap=10.0, prior_mode="seqlet", seqlet_exponent=0.5)
    decoder = ViterbiDecoder(
        motifs,
        trans,
        background_model=bg_model,
        length_neutral_transitions=True,
        seq_weight_cap_len=10.0,
    )

    kwargs = dict(
        sigma2=0.03,
        sigma2_bg=0.03,
        sigma2_bg_proj=0.02,
        sigma2_bg_quiet=0.004,
        sigma2_bg_quiet_proj=0.003,
        emission_model="window_t",
        window_t_df=12.0,
        attr_mode=attr_mode,
        alpha_mu=alpha_mu,
        alpha_sigma=0.75,
        seq_weight=0.4,
        compute_posteriors=True,
    )
    ref_results = [decoder.annotate(am, **kwargs) for am in maps]
    fused_results = decoder.annotate_batch(batch_4ch, n_workers=2, chunk_size=4, **kwargs)

    assert len(fused_results) == len(ref_results)
    total_hits = 0
    for ref_anns, (_, fused_anns) in zip(ref_results, fused_results):
        assert len(fused_anns) == len(ref_anns)
        for ra, fa in zip(ref_anns, fused_anns):
            total_hits += 1
            assert fa.motif_name == ra.motif_name
            assert fa.strand == ra.strand
            assert fa.start == ra.start
            assert fa.end == ra.end
            assert math.isclose(fa.alpha, ra.alpha, rel_tol=1e-4, abs_tol=1e-4)
            assert math.isclose(fa.log_score, ra.log_score, rel_tol=1e-4, abs_tol=1e-4)
            assert ra.llr is not None and fa.llr is not None
            assert math.isclose(fa.llr, ra.llr, rel_tol=1e-4, abs_tol=1e-4)
            assert ra.hit_cosine is not None and fa.hit_cosine is not None
            assert -1.0 <= fa.hit_cosine <= 1.0
            assert math.isclose(fa.hit_cosine, ra.hit_cosine, rel_tol=1e-4, abs_tol=1e-4)
            assert ra.posterior_prob is not None and fa.posterior_prob is not None
            assert ra.motif_occupancy is not None and fa.motif_occupancy is not None
            assert abs(fa.posterior_prob - ra.posterior_prob) < 1e-4
            assert abs(fa.motif_occupancy - ra.motif_occupancy) < 1e-4
            assert 0.0 <= fa.posterior_prob <= fa.motif_occupancy + 1e-12 <= 1.0 + 1e-12
    assert total_hits > 0

    if attr_mode == "projected":
        scalar_results = decoder.annotate_batch(batch_scalar, n_workers=2, chunk_size=4, **kwargs)
        for (_, fa_list), (_, sc_list) in zip(fused_results, scalar_results):
            assert len(sc_list) == len(fa_list)
            for fa, sa in zip(fa_list, sc_list):
                assert (sa.motif_name, sa.strand, sa.start, sa.end) == (
                    fa.motif_name,
                    fa.strand,
                    fa.start,
                    fa.end,
                )
                assert math.isclose(sa.llr or 0.0, fa.llr or 0.0, rel_tol=1e-5, abs_tol=1e-5)
                assert math.isclose(
                    sa.hit_cosine or 0.0, fa.hit_cosine or 0.0, rel_tol=1e-5, abs_tol=1e-5
                )


def test_llr_and_hit_cosine_exact_values_and_tsv_roundtrip(tmp_path) -> None:
    """Exact ``hit_cosine == 1.0`` on noiseless implant and clean TSV/genomic round-trip."""
    motif = _make_motif("M1", "ACGTACGT", scale=1.0)
    motifs = expand_revcomp_motifs([motif])
    N = 60
    seq = "T" * 20 + "ACGTACGT" + "T" * (N - 28)
    attr = np.zeros((4, N), dtype=np.float64)
    attr[:, 20:28] = 1.5 * motif.cwm_contrib
    am = AttributionMap(sequence=seq, attributions=attr)

    trans = make_trans_motif(motifs, expected_gap=10.0)
    decoder = ViterbiDecoder(motifs, trans, background_model="two_state")
    anns = decoder.annotate(
        am,
        sigma2_bg=0.05,
        sigma2_bg_quiet=0.005,
        emission_model="window_t",
        window_t_df=12.0,
        attr_mode="projected",
        alpha_mu=0.0,
        alpha_sigma=1.0,
        seq_weight=0.4,
        compute_posteriors=True,
    )
    assert len(anns) == 1
    hit = anns[0]
    assert hit.start == 20 and hit.end == 28
    assert hit.llr is not None and hit.llr > 0.0
    assert hit.hit_cosine is not None and math.isclose(hit.hit_cosine, 1.0, abs_tol=1e-6)

    # write_annotations auto-detects both metrics and posteriors
    tsv_path = tmp_path / "hits.tsv"
    write_annotations(tsv_path, [("seq0", anns)])
    hdr = tsv_path.read_text().splitlines()[0]
    assert (
        hdr == "sequence_id\tmotif_name\tstrand\tstart\tend\talpha\tlog_score"
        "\tllr\thit_cosine\tposterior_prob\tmotif_occupancy"
    )
    loaded = load_annotations(tsv_path)["seq0"][0]
    assert loaded.llr is not None and math.isclose(loaded.llr, hit.llr, rel_tol=1e-4)
    assert loaded.hit_cosine is not None and math.isclose(loaded.hit_cosine, 1.0, abs_tol=1e-4)

    # Streaming AnnotationWriter with metrics only (no posteriors)
    stream_path = tmp_path / "stream.tsv"
    with AnnotationWriter(stream_path, include_posteriors=False, include_metrics=True) as w:
        w.write_batch([("seq0", anns)])
    assert (
        stream_path.read_text().splitlines()[0]
        == "sequence_id\tmotif_name\tstrand\tstart\tend\talpha\tlog_score\tllr\thit_cosine"
    )
    loaded_stream = load_annotations(stream_path)["seq0"][0]
    assert loaded_stream.llr is not None and loaded_stream.posterior_prob is None

    # GenomicHit projection + TSV round-trip
    ghits = project_annotations_to_genome([("seq0", anns)], {"seq0": ("chr1", 1000)})
    assert len(ghits) == 1
    assert ghits[0].llr == hit.llr and ghits[0].hit_cosine == hit.hit_cosine
    g_tsv = tmp_path / "genomic.tsv"
    write_genomic_hits_tsv(g_tsv, ghits)
    assert (
        g_tsv.read_text()
        .splitlines()[0]
        .endswith("\tllr\thit_cosine\tposterior_prob\tmotif_occupancy")
    )


def test_window_t_df_validation() -> None:
    """Non-positive ``window_t_df`` raises ``ValueError`` cleanly."""
    motif = _make_motif("M1", "ACGTACGT")
    am = AttributionMap(sequence="A" * 20, attributions=np.zeros((4, 20)))
    with pytest.raises(ValueError, match="window_t_df must be positive"):
        score_matrix(
            am,
            [motif],
            sigma2=0.1,
            sigma2_bg=0.1,
            emission_model="window_t",
            window_t_df=0.0,
        )
    with pytest.raises(ValueError, match="hit_cosine must be in"):
        Annotation("M1", 0, 8, 1.0, 1.0, hit_cosine=1.5)


@pytest.mark.parametrize("emission_model", ["window_t", "gaussian_bayes"])
@pytest.mark.parametrize("bg_model", ["single", "two_state"])
def test_adaptive_short_motif_fused_matches_reference_and_fallback(
    emission_model: str, bg_model: str
) -> None:
    """``attr_mode='adaptive'`` matches reference on mixed short/long motifs and falls back."""
    motifs_fwd = [
        _make_motif("INR4", "CAGT", scale=1.1, n_seqlets=150),  # L=4 <= 5 -> hybrid
        _make_motif("INR5", "TATGA", scale=1.0, n_seqlets=120),  # L=5 <= 5 -> hybrid
        _make_motif("TATA6", "TATAAA", scale=1.0, n_seqlets=100),  # L=6 > 5 -> projected
        _make_motif("LONG8", "ACGTACGT", scale=0.9, n_seqlets=80),  # L=8 > 5 -> projected
    ]
    motifs = expand_revcomp_motifs(motifs_fwd)
    maps, batch_4ch, batch_scalar = _implant_synthetic_batch(
        motifs_fwd, n_seqs=10, seq_len=130, seed=123
    )
    trans = make_trans_motif(motifs, expected_gap=10.0, prior_mode="seqlet", seqlet_exponent=0.5)
    decoder = ViterbiDecoder(
        motifs,
        trans,
        background_model=bg_model,
        length_neutral_transitions=True,
        seq_weight_cap_len=10.0,
    )

    kwargs = dict(
        sigma2=0.03,
        sigma2_bg=0.03,
        sigma2_bg_proj=0.02,
        sigma2_bg_quiet=0.004,
        sigma2_bg_quiet_proj=0.003,
        emission_model=emission_model,
        window_t_df=12.0,
        attr_mode="adaptive",
        short_motif_max_len=5,
        alpha_mu=0.0,
        alpha_sigma=0.75,
        seq_weight=0.25,
        min_alpha=0.25,
        compute_posteriors=True,
    )
    ref_results = [decoder.annotate(am, **kwargs) for am in maps]
    fused_results = decoder.annotate_batch(batch_4ch, n_workers=2, chunk_size=4, **kwargs)

    total_hits = 0
    saw_short = False
    saw_long = False
    for ref_anns, (_, fused_anns) in zip(ref_results, fused_results):
        assert len(fused_anns) == len(ref_anns)
        for ra, fa in zip(ref_anns, fused_anns):
            total_hits += 1
            if fa.end - fa.start <= 5:
                saw_short = True
            else:
                saw_long = True
            assert (fa.motif_name, fa.strand, fa.start, fa.end) == (
                ra.motif_name,
                ra.strand,
                ra.start,
                ra.end,
            )
            assert math.isclose(fa.alpha, ra.alpha, rel_tol=1e-4, abs_tol=1e-4)
            assert math.isclose(fa.log_score, ra.log_score, rel_tol=1e-4, abs_tol=1e-4)
            assert ra.llr is not None and fa.llr is not None
            assert math.isclose(fa.llr, ra.llr, rel_tol=1e-4, abs_tol=1e-4)
            assert ra.hit_cosine is not None and fa.hit_cosine is not None
            assert math.isclose(fa.hit_cosine, ra.hit_cosine, rel_tol=1e-4, abs_tol=1e-4)
            assert ra.posterior_prob is not None and fa.posterior_prob is not None
            assert ra.motif_occupancy is not None and fa.motif_occupancy is not None
            assert abs(fa.posterior_prob - ra.posterior_prob) < 1e-4
            assert abs(fa.motif_occupancy - ra.motif_occupancy) < 1e-4
    assert total_hits > 0 and saw_short and saw_long

    # Automatic fallback to projected on 1-channel scalar batch OR short_motif_max_len=0
    proj_kwargs = dict(kwargs, attr_mode="projected")
    proj_scalar = decoder.annotate_batch(batch_scalar, n_workers=2, chunk_size=4, **proj_kwargs)
    adapt_scalar = decoder.annotate_batch(batch_scalar, n_workers=2, chunk_size=4, **kwargs)
    for (_, ps), (_, ads) in zip(proj_scalar, adapt_scalar):
        assert [(a.motif_name, a.strand, a.start, a.end) for a in ads] == [
            (a.motif_name, a.strand, a.start, a.end) for a in ps
        ]

    proj_4ch = decoder.annotate_batch(batch_4ch, n_workers=2, chunk_size=4, **proj_kwargs)
    adapt_l0 = decoder.annotate_batch(
        batch_4ch, n_workers=2, chunk_size=4, **dict(kwargs, short_motif_max_len=0)
    )
    for (_, p4), (_, a0) in zip(proj_4ch, adapt_l0):
        assert [(a.motif_name, a.strand, a.start, a.end) for a in a0] == [
            (a.motif_name, a.strand, a.start, a.end) for a in p4
        ]

    # Zero-attribution invariance under adaptive mode
    zero_batch = AttributionBatch(
        np.zeros_like(batch_4ch.attributions),
        packed_bases=batch_4ch.packed_bases,
    )
    zero_res = decoder.annotate_batch(zero_batch, n_workers=1, **kwargs)
    assert all(len(anns) == 0 for _, anns in zero_res)


def test_adaptive_cli_and_validation() -> None:
    """CLI parses ``--attr-mode adaptive --short-motif-max-len`` and validates emission model."""
    from hmmmph.cli import _build_parser

    parser = _build_parser()
    args = parser.parse_args(
        [
            "annotate",
            "--motifs",
            "m.h5",
            "--attr",
            "a.npz",
            "--ohe",
            "o.npz",
            "--output",
            "out.tsv",
            "--attr-mode",
            "adaptive",
            "--short-motif-max-len",
            "5",
        ]
    )
    assert args.attr_mode == "adaptive"
    assert args.short_motif_max_len == 5

    motif = _make_motif("M1", "CAGT")
    am = AttributionMap(sequence="A" * 20, attributions=np.zeros((4, 20)))
    with pytest.raises(ValueError, match="attr_mode='adaptive'"):
        score_matrix(
            am,
            [motif],
            sigma2=0.1,
            sigma2_bg=0.1,
            emission_model="student_t",
            attr_mode="adaptive",
        )
