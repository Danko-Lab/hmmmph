import numpy as np
import pytest

from hmmmph.types import BASE_INDEX, Annotation, AttributionMap, Motif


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


def test_base_index_completeness():
    assert set(BASE_INDEX.keys()) == {"A", "C", "G", "T"}
    assert set(BASE_INDEX.values()) == {0, 1, 2, 3}
