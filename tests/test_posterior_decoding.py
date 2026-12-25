"""Tests for exact semi-Markov MEA posterior decoding (dense, sparse, fused, and CLI)."""

from __future__ import annotations

import numpy as np
import pytest

from hmmmph.emission import score_matrix
from hmmmph.params import make_trans_motif
from hmmmph.types import AttributionBatch, AttributionMap, Motif, expand_revcomp_motifs
from hmmmph.viterbi import ViterbiDecoder, annotate


def _make_motif(name: str, consensus: str, scale: float = 1.0, strand: str = "+") -> Motif:
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    L = len(consensus)
    pwm = np.full((4, L), 0.02, dtype=np.float64)
    cwm = np.full((4, L), -0.05 * scale, dtype=np.float64)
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


def _make_planted_batch(
    motifs: list[Motif],
    n_seqs: int = 8,
    seq_len: int = 120,
    seed: int = 123,
    projected_scalar: bool = False,
) -> tuple[AttributionBatch, list[AttributionMap]]:
    rng = np.random.default_rng(seed)
    alphabet = np.array(list("ACGT"))
    base_idx = rng.integers(0, 4, size=(n_seqs, seq_len), dtype=np.uint8)
    attrs = rng.normal(0.0, 0.12, size=(n_seqs, 4, seq_len)).astype(np.float32)

    for i in range(n_seqs):
        # Plant 2 motifs at well-separated positions with varying amplitudes
        for slot, pos in enumerate((18, 70)):
            m = motifs[(i + slot) % len(motifs)]
            L = m.length
            cons_bases = np.argmax(m.pwm, axis=0).astype(np.uint8)
            base_idx[i, pos : pos + L] = cons_bases
            amp = 0.45 if (i % 2 == 0 and slot == 1) else 0.95
            attrs[i, :, pos : pos + L] += (amp * m.mean_hyp_contrib).astype(np.float32)

    maps: list[AttributionMap] = []
    for i in range(n_seqs):
        seq = "".join(alphabet[base_idx[i]])
        maps.append(AttributionMap(sequence=seq, attributions=attrs[i].astype(np.float64)))

    if projected_scalar:
        obs = attrs[np.arange(n_seqs)[:, None], base_idx, np.arange(seq_len)[None, :]]
        batch = AttributionBatch(attributions=obs, base_indices=base_idx)
    else:
        batch = AttributionBatch(attributions=attrs, base_indices=base_idx)
    return batch, maps


def test_mea_occupancy_rescues_split_mass_twin_motifs() -> None:
    """When posterior mass splits across paralogs so MAP picks bg, occupancy MEA rescues it."""
    m1 = _make_motif("paralog_A", "ACGTAC")
    m2 = _make_motif("paralog_B", "ACGTAC")
    m3 = _make_motif("paralog_C", "ACGTAC")
    N = 20
    dec3 = ViterbiDecoder([m1, m2, m3], np.array([0.02, 0.02, 0.02]), background_model="single")
    scores = np.full((4, N), -np.inf, dtype=np.float64)
    scores[3, :] = 0.0  # bg
    alphas = np.ones((3, N), dtype=np.float64)

    # Set each paralog's raw + log_trans just BELOW 6*log_stay by -0.25 nats:
    # exp(-0.25) = 0.779 each; 3 * 0.779 = 2.336 vs bg = 1.0
    # -> MAP picks bg (1.0 > 0.779), while P(any) = 2.336 / 3.336 = 0.700!
    stay_6 = 6.0 * dec3.params.log_stay
    for m_i in range(3):
        scores[m_i, 6] = stay_6 - dec3.params.log_trans[m_i] - 0.25

    vit_hits = dec3.decode(scores, alphas, compute_posteriors=True)
    assert len(vit_hits) == 0, "MAP Viterbi should pick background when mass is split 3 ways"

    occ_hits = dec3.decode_posterior(scores, alphas, mode="occupancy", threshold=0.40)
    assert len(occ_hits) == 1
    assert occ_hits[0].start == 6 and occ_hits[0].end == 12
    assert occ_hits[0].motif_occupancy is not None and occ_hits[0].motif_occupancy > 0.65
    assert occ_hits[0].posterior_prob is not None and 0.20 < occ_hits[0].posterior_prob < 0.30

    # Segment MEA at tau=0.40 should stay empty (each individual P(m) ~ 0.23 < 0.40)
    seg_hits_hi = dec3.decode_posterior(scores, alphas, mode="segment", threshold=0.40)
    assert len(seg_hits_hi) == 0

    # Segment MEA at tau=0.20 should call exactly one non-overlapping paralog
    seg_hits_lo = dec3.decode_posterior(scores, alphas, mode="segment", threshold=0.20)
    assert len(seg_hits_lo) == 1
    assert seg_hits_lo[0].start == 6 and seg_hits_lo[0].end == 12


@pytest.mark.parametrize("posterior_mode", ["occupancy", "segment"])
@pytest.mark.parametrize("bg_model", ["single", "two_state"])
@pytest.mark.parametrize(
    "attr_mode,scalar",
    [("projected", True), ("projected", False), ("hybrid", False), ("hypothetical", False)],
)
def test_fused_gb_posterior_matches_reference_exact(
    posterior_mode: str,
    bg_model: str,
    attr_mode: str,
    scalar: bool,
) -> None:
    """Fused gaussian_bayes sparse MEA must match dense reference hit-for-hit."""
    base_motifs = [
        _make_motif("M1", "GATAAG", scale=1.0),
        _make_motif("M2", "CACGTGAT", scale=0.9),
        _make_motif("M3", "TATAWA".replace("W", "A"), scale=0.8),
    ]
    motifs = expand_revcomp_motifs(base_motifs)
    batch, maps = _make_planted_batch(
        motifs, n_seqs=8, seq_len=110, seed=7, projected_scalar=scalar
    )
    tm = make_trans_motif(motifs, expected_gap=20.0, prior_mode="uniform")
    dec = ViterbiDecoder(
        motifs,
        tm,
        background_model=bg_model,
        length_neutral_transitions=True,
        pwm_pseudocount=0.5,
    )

    s2 = 0.08
    s2_q = 0.02
    kw = dict(
        sigma2=s2,
        sigma2_bg=s2,
        sigma2_bg_proj=s2,
        sigma2_bg_quiet=s2_q if bg_model == "two_state" else None,
        sigma2_bg_quiet_proj=s2_q if bg_model == "two_state" else None,
        seq_weight=0.25,
        pwm_pseudocount=0.5,
        emission_model="gaussian_bayes",
        attr_mode=attr_mode,
        alpha_mu=0.9,
        alpha_sigma=0.5,
        decode_mode="posterior",
        posterior_mode=posterior_mode,
        posterior_threshold=0.35,
    )

    fused = dec.annotate_batch(batch, n_workers=2, chunk_size=3, **kw)
    for idx, (sid, fused_anns) in enumerate(fused):
        assert sid == str(idx)
        ref_anns = dec.annotate(maps[idx], **kw)
        assert len(fused_anns) == len(ref_anns), f"seq {idx}: {fused_anns} vs {ref_anns}"
        prev_end = -1
        for fa, ra in zip(fused_anns, ref_anns):
            assert fa.start >= prev_end, "MEA hits must be strictly non-overlapping"
            prev_end = fa.end
            assert fa.motif_name == ra.motif_name
            assert fa.start == ra.start
            assert fa.end == ra.end
            assert fa.strand == ra.strand
            assert fa.alpha == pytest.approx(ra.alpha, rel=1e-4, abs=1e-5)
            assert fa.log_score == pytest.approx(ra.log_score, rel=1e-4, abs=1e-4)
            assert fa.posterior_prob is not None and ra.posterior_prob is not None
            assert fa.motif_occupancy is not None and ra.motif_occupancy is not None
            assert fa.posterior_prob == pytest.approx(ra.posterior_prob, abs=1e-4)
            assert fa.motif_occupancy == pytest.approx(ra.motif_occupancy, abs=1e-4)
            assert fa.motif_occupancy >= fa.posterior_prob - 1e-12


@pytest.mark.parametrize("posterior_mode", ["occupancy", "segment"])
def test_posterior_decoding_zero_attr_invariance(posterior_mode: str) -> None:
    """Zero-attribution maps must produce zero hits under MEA posterior decoding."""
    motifs = expand_revcomp_motifs([_make_motif("GATA", "GATAAG"), _make_motif("SP1", "GGGCGG")])
    rng = np.random.default_rng(0)
    base_idx = rng.integers(0, 4, size=(10, 200), dtype=np.uint8)
    zeros = np.zeros((10, 200), dtype=np.float32)
    batch = AttributionBatch(attributions=zeros, base_indices=base_idx)
    tm = make_trans_motif(motifs, expected_gap=20.0)
    dec = ViterbiDecoder(motifs, tm, background_model="two_state", length_neutral_transitions=True)

    res = dec.annotate_batch(
        batch,
        sigma2=0.05,
        sigma2_bg=0.05,
        sigma2_bg_proj=0.05,
        sigma2_bg_quiet=0.01,
        sigma2_bg_quiet_proj=0.01,
        seq_weight=0.25,
        emission_model="gaussian_bayes",
        attr_mode="projected",
        decode_mode="posterior",
        posterior_mode=posterior_mode,
        posterior_threshold=0.3,
    )
    assert sum(len(a) for _, a in res) == 0


def test_posterior_threshold_monotonicity_and_top_level_api() -> None:
    """Higher posterior threshold yields equal/fewer hits; works via top-level annotate()."""
    motifs = expand_revcomp_motifs([_make_motif("M1", "ACGTACGT"), _make_motif("M2", "GATAAG")])
    batch, maps = _make_planted_batch(motifs, n_seqs=6, seq_len=120, seed=99)
    tm = make_trans_motif(motifs, expected_gap=20.0)
    dec = ViterbiDecoder(motifs, tm, background_model="two_state")

    counts = []
    for tau in (0.20, 0.50, 0.85):
        out = dec.annotate_batch(
            batch,
            sigma2=0.1,
            sigma2_bg=0.1,
            sigma2_bg_proj=0.1,
            sigma2_bg_quiet=0.02,
            sigma2_bg_quiet_proj=0.02,
            seq_weight=0.25,
            emission_model="gaussian_bayes",
            attr_mode="projected",
            decode_mode="posterior",
            posterior_mode="segment",
            posterior_threshold=tau,
        )
        counts.append(sum(len(a) for _, a in out))
    assert counts[0] >= counts[1] >= counts[2]
    assert counts[0] > 0

    # Top-level convenience annotate() also supports posterior mode with student_t
    st_hits = annotate(
        maps[0],
        motifs,
        tm,
        sigma2=0.1,
        sigma2_bg=0.1,
        sigma2_bg_proj=0.1,
        sigma2_bg_quiet=0.02,
        sigma2_bg_quiet_proj=0.02,
        seq_weight=0.25,
        emission_model="student_t",
        attr_mode="projected",
        background_model="two_state",
        decode_mode="posterior",
        posterior_mode="occupancy",
        posterior_threshold=0.4,
    )
    assert all(h.posterior_prob is not None and h.motif_occupancy is not None for h in st_hits)


def test_posterior_validation_errors() -> None:
    motifs = [_make_motif("M1", "ACGTAC")]
    dec = ViterbiDecoder(motifs, 0.05)
    am = AttributionMap(sequence="A" * 20, attributions=np.zeros((4, 20)))
    sc, al = score_matrix(am, motifs, 1.0, 1.0)

    with pytest.raises(ValueError, match="posterior_mode"):
        dec.decode_posterior(sc, al, mode="bad")
    with pytest.raises(ValueError, match="posterior_threshold"):
        dec.decode_posterior(sc, al, threshold=1.0)
    with pytest.raises(ValueError, match="min_segment_prob"):
        dec.decode_posterior(sc, al, min_segment_prob=-0.1)
    with pytest.raises(ValueError, match="decode_mode"):
        dec.annotate(am, decode_mode="invalid")


@pytest.mark.parametrize(
    "posterior_mode,threshold,min_seg_prob,filter_neg",
    [
        ("segment", 0.85, 0.05, True),
        ("occupancy", 0.40, 0.0, True),
        ("occupancy", 0.40, 0.05, False),
    ],
)
def test_fused_gb_posterior_active_halo_edge_cases(
    posterior_mode: str,
    threshold: float,
    min_seg_prob: float,
    filter_neg: bool,
) -> None:
    """Active-halo fused MEA matches dense reference on high-tau, min_seg_prob=0, and neg-alpha."""
    motifs = expand_revcomp_motifs([_make_motif("M1", "GATAAG"), _make_motif("M2", "CACGTGAT")])
    batch, maps = _make_planted_batch(motifs, n_seqs=4, seq_len=100, seed=31, projected_scalar=True)
    tm = make_trans_motif(motifs, expected_gap=20.0)
    dec = ViterbiDecoder(motifs, tm, background_model="two_state", length_neutral_transitions=True)

    kw = dict(
        sigma2=0.08,
        sigma2_bg=0.08,
        sigma2_bg_proj=0.08,
        sigma2_bg_quiet=0.02,
        sigma2_bg_quiet_proj=0.02,
        seq_weight=0.4,
        filter_negative_alpha=filter_neg,
        emission_model="gaussian_bayes",
        attr_mode="projected",
        decode_mode="posterior",
        posterior_mode=posterior_mode,
        posterior_threshold=threshold,
        posterior_min_segment_prob=min_seg_prob,
    )
    fused = dec.annotate_batch(batch, n_workers=2, chunk_size=2, **kw)
    for idx, (_, fused_anns) in enumerate(fused):
        ref_anns = dec.annotate(maps[idx], **kw)
        assert len(fused_anns) == len(ref_anns)
        for fa, ra in zip(fused_anns, ref_anns):
            assert (fa.motif_name, fa.start, fa.end, fa.strand) == (
                ra.motif_name,
                ra.start,
                ra.end,
                ra.strand,
            )
            assert fa.posterior_prob == pytest.approx(ra.posterior_prob, abs=1e-4)
            assert fa.motif_occupancy == pytest.approx(ra.motif_occupancy, abs=1e-4)
