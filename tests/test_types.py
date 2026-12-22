import numpy as np
import pytest

from hmmmph.types import (
    BASE_INDEX,
    Annotation,
    AttributionMap,
    Motif,
    expand_revcomp_motifs,
    reverse_complement_motif,
)


def make_motif(L: int = 6) -> Motif:
    rng = np.random.default_rng(0)
    pwm = rng.dirichlet(np.ones(4), size=L).T  # (4, L)
    mhc = rng.standard_normal((4, L))
    return Motif(name="test_motif", pwm=pwm, mean_hyp_contrib=mhc)


def make_attr_map(seq: str = "ACGTAC") -> AttributionMap:
    rng = np.random.default_rng(1)
    attr = rng.standard_normal((4, len(seq)))
    return AttributionMap(sequence=seq, attributions=attr)


class TestMotif:
    def test_length(self):
        m = make_motif(L=8)
        assert m.length == 8

    def test_shape_mismatch_raises(self):
        pwm = np.ones((4, 6)) / 4
        bad_mhc = np.ones((4, 5))
        with pytest.raises(ValueError, match="mean_hyp_contrib shape"):
            Motif(name="x", pwm=pwm, mean_hyp_contrib=bad_mhc)

    def test_bad_pwm_ndim_raises(self):
        with pytest.raises(ValueError, match="pwm must have shape"):
            Motif(name="x", pwm=np.ones((6,)), mean_hyp_contrib=np.ones((4, 6)))

    def test_bad_strand_raises(self):
        pwm = np.full((4, 4), 0.25)
        with pytest.raises(ValueError, match="strand"):
            Motif(name="x", pwm=pwm, mean_hyp_contrib=np.zeros((4, 4)), strand="*")

    def test_negative_n_seqlets_raises(self):
        pwm = np.full((4, 4), 0.25)
        with pytest.raises(ValueError, match="n_seqlets"):
            Motif(name="x", pwm=pwm, mean_hyp_contrib=np.zeros((4, 4)), n_seqlets=-1)

    def test_reverse_complement_flips_bases_columns_and_strand(self):
        # Position 0: A=1; position 1: C=1; position 2: G=1
        pwm = np.zeros((4, 3))
        pwm[0, 0] = 1.0  # A
        pwm[1, 1] = 1.0  # C
        pwm[2, 2] = 1.0  # G
        mhc = np.arange(12, dtype=float).reshape(4, 3)
        m = Motif(name="ACG", pwm=pwm, mean_hyp_contrib=mhc, n_seqlets=42)

        rc = reverse_complement_motif(m)
        assert rc.name == "ACG"
        assert rc.strand == "-"
        assert rc.n_seqlets == 42
        # Reverse complement of ACG is CGT: pos0=C(1), pos1=G(2), pos2=T(3)
        assert list(rc.pwm.argmax(axis=0)) == [1, 2, 3]
        np.testing.assert_array_equal(rc.mean_hyp_contrib, mhc[::-1, ::-1])
        # Double revcomp recovers original
        rc2 = rc.reverse_complement()
        assert rc2.strand == "+"
        np.testing.assert_array_equal(rc2.pwm, m.pwm)
        np.testing.assert_array_equal(rc2.mean_hyp_contrib, m.mean_hyp_contrib)

    def test_expand_revcomp_motifs_interleaves_pairs(self):
        m0 = make_motif(L=4)
        m1 = Motif(name="m1", pwm=np.full((4, 5), 0.25), mean_hyp_contrib=np.ones((4, 5)))
        expanded = expand_revcomp_motifs([m0, m1])
        assert len(expanded) == 4
        assert [(m.name, m.strand) for m in expanded] == [
            ("test_motif", "+"),
            ("test_motif", "-"),
            ("m1", "+"),
            ("m1", "-"),
        ]


class TestAttributionMap:
    def test_length(self):
        a = make_attr_map("ACGT")
        assert a.length == 4

    def test_base_indices(self):
        a = make_attr_map("ACGT")
        np.testing.assert_array_equal(a.base_indices(), [0, 1, 2, 3])

    def test_observed_attributions_selects_correct_channel(self):
        seq = "ACGT"
        attr = np.arange(16, dtype=float).reshape(4, 4)
        a = AttributionMap(sequence=seq, attributions=attr)
        # Expected: attr[BASE_INDEX[b], i] for each i
        expected = np.array([attr[0, 0], attr[1, 1], attr[2, 2], attr[3, 3]])
        np.testing.assert_array_equal(a.observed_attributions(), expected)

    def test_sequence_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="does not match sequence length"):
            AttributionMap(sequence="ACG", attributions=np.ones((4, 5)))

    def test_bad_attribution_shape_raises(self):
        with pytest.raises(ValueError, match="must have shape"):
            AttributionMap(sequence="ACG", attributions=np.ones((3, 3)))


class TestAnnotation:
    def test_basic(self):
        ann = Annotation(motif_name="m", start=2, end=8, alpha=1.5, log_score=-3.2)
        assert ann.end - ann.start == 6

    def test_invalid_interval_raises(self):
        with pytest.raises(ValueError, match="end.*must be greater than start"):
            Annotation(motif_name="m", start=5, end=5, alpha=1.0, log_score=0.0)

    def test_strand_default_and_validation(self):
        ann = Annotation(motif_name="m", start=2, end=8, alpha=1.5, log_score=-3.2)
        assert ann.strand == "+"
        ann_rc = Annotation(
            motif_name="m", start=2, end=8, alpha=1.5, log_score=-3.2, strand="-"
        )
        assert ann_rc.strand == "-"
        with pytest.raises(ValueError, match="strand"):
            Annotation(motif_name="m", start=2, end=8, alpha=1.5, log_score=-3.2, strand="?")


def test_base_index_completeness():
    assert set(BASE_INDEX.keys()) == {"A", "C", "G", "T"}
    assert set(BASE_INDEX.values()) == {0, 1, 2, 3}


def test_pack_unpack_and_count_bases_2bit():
    from hmmmph.types import (
        count_bases_2bit,
        pack_bases_2bit,
        unpack_bases_2bit,
        unpack_bases_2bit_1d,
    )

    rng = np.random.default_rng(42)
    for seq_len in (1, 2, 3, 4, 5, 7, 13, 100):
        raw = rng.integers(0, 4, size=(6, seq_len), dtype=np.uint8)
        packed = pack_bases_2bit(raw)
        assert packed.dtype == np.uint8
        assert packed.shape == (6, (seq_len + 3) // 4)
        np.testing.assert_array_equal(unpack_bases_2bit(packed, seq_len), raw)

        row_out = np.empty(seq_len, dtype=np.uint8)
        unpack_bases_2bit_1d(packed[3], seq_len, row_out)
        np.testing.assert_array_equal(row_out, raw[3])

        expected_counts = np.bincount(raw.ravel(), minlength=4).astype(np.float64)
        np.testing.assert_array_equal(count_bases_2bit(packed, seq_len), expected_counts)
