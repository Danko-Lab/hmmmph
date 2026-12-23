"""Tests for hmmmph.io — uses synthetic HDF5 and npz fixtures built in memory."""

from __future__ import annotations

import gzip
from pathlib import Path

import h5py
import numpy as np
import pytest

from hmmmph.io import (
    contribution_support_span,
    deduplicate_genomic_hits,
    is_projected_attribution_array,
    load_annotations,
    load_attribution_batch,
    load_attribution_batch_from_bigwig,
    load_attribution_maps,
    load_fasta_index,
    load_motifs,
    load_region_peak_names,
    load_seqlet_windows,
    project_annotations_to_genome,
    resolve_bigwig_region_layout,
    trim_motifs_by_contrib_scores,
    write_annotations,
    write_genomic_hits_bed,
    write_genomic_hits_tsv,
)
from hmmmph.types import Annotation, GenomicHit, Motif

# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _make_h5(path: Path, patterns: dict) -> None:
    """Write a minimal TFModisco-style HDF5 file.

    patterns: {"pos_patterns": [(pwm_LX4, mhc_LX4, seqlets_nXLX4), ...], ...}
    """
    with h5py.File(path, "w") as f:
        for group_name, pattern_list in patterns.items():
            grp = f.create_group(group_name)
            for i, (pwm, mhc, seqlets) in enumerate(pattern_list):
                pg = grp.create_group(f"pattern_{i}")
                pg.create_dataset("sequence", data=pwm)  # (L, 4)
                pg.create_dataset("hypothetical_contribs", data=mhc)  # (L, 4)
                sq = pg.create_group("seqlets")
                sq.create_dataset("hypothetical_contribs", data=seqlets)  # (n, L, 4)


def _make_npz(path: Path, arr: np.ndarray) -> None:
    np.savez(path, arr)  # saves under 'arr_0'


# ---------------------------------------------------------------------------
# Pattern key ordering (via load_motifs)
# ---------------------------------------------------------------------------


class TestSortedPatternKeys:
    def test_numeric_order(self, tmp_path):
        p = tmp_path / "t.h5"
        with h5py.File(p, "w") as f:
            g = f.create_group("pos_patterns")
            for k in ["pattern_10", "pattern_2", "pattern_0", "pattern_1"]:
                pg = g.create_group(k)
                pg.create_dataset("sequence", data=np.full((4, 4), 0.25))
                pg.create_dataset("hypothetical_contribs", data=np.zeros((4, 4)))
        names = [m.name for m in load_motifs(p)]
        assert names == ["pos_pattern_0", "pos_pattern_1", "pos_pattern_2", "pos_pattern_10"]


# ---------------------------------------------------------------------------
# load_motifs
# ---------------------------------------------------------------------------


class TestLoadMotifs:
    def _write_simple(self, path: Path, n_pos: int = 2, n_neg: int = 1, L: int = 8):
        rng = np.random.default_rng(0)
        pos = []
        for i in range(n_pos):
            pwm = rng.dirichlet(np.ones(4), size=L)  # (L, 4)
            mhc = rng.standard_normal((L, 4))
            seqlets = rng.standard_normal((5, L, 4))
            pos.append((pwm, mhc, seqlets))
        neg = []
        for i in range(n_neg):
            pwm = rng.dirichlet(np.ones(4), size=L)
            mhc = rng.standard_normal((L, 4))
            seqlets = rng.standard_normal((3, L, 4))
            neg.append((pwm, mhc, seqlets))
        _make_h5(path, {"pos_patterns": pos, "neg_patterns": neg})
        return pos, neg

    def test_count_and_names(self, tmp_path):
        p = tmp_path / "m.h5"
        self._write_simple(p, n_pos=2, n_neg=1)
        motifs = load_motifs(p)
        assert len(motifs) == 3
        assert motifs[0].name == "pos_pattern_0"
        assert motifs[0].n_seqlets == 5
        assert motifs[1].name == "pos_pattern_1"
        assert motifs[2].name == "neg_pattern_0"
        assert motifs[2].n_seqlets == 3

    def test_shapes_transposed(self, tmp_path):
        p = tmp_path / "m.h5"
        L = 10
        self._write_simple(p, n_pos=1, n_neg=0, L=L)
        motifs = load_motifs(p)
        assert motifs[0].pwm.shape == (4, L)
        assert motifs[0].mean_hyp_contrib.shape == (4, L)

    def test_values_match_stored(self, tmp_path):
        p = tmp_path / "m.h5"
        rng = np.random.default_rng(7)
        L = 6
        pwm = rng.dirichlet(np.ones(4), size=L)  # (L, 4)
        mhc = rng.standard_normal((L, 4))
        seqlets = rng.standard_normal((2, L, 4))
        _make_h5(p, {"pos_patterns": [(pwm, mhc, seqlets)]})
        motifs = load_motifs(p)
        np.testing.assert_array_equal(motifs[0].pwm, pwm.T)
        np.testing.assert_array_equal(motifs[0].mean_hyp_contrib, mhc.T)

    def test_only_pos_patterns(self, tmp_path):
        p = tmp_path / "m.h5"
        self._write_simple(p, n_pos=3, n_neg=2)
        motifs = load_motifs(p, pattern_groups=("pos_patterns",))
        assert len(motifs) == 3
        assert all(m.name.startswith("pos_") for m in motifs)

    def test_missing_group_skipped(self, tmp_path):
        p = tmp_path / "m.h5"
        rng = np.random.default_rng(0)
        L = 5
        pwm = rng.dirichlet(np.ones(4), size=L)
        mhc = rng.standard_normal((L, 4))
        seqlets = rng.standard_normal((2, L, 4))
        _make_h5(p, {"pos_patterns": [(pwm, mhc, seqlets)]})
        # File has no neg_patterns — should not raise
        motifs = load_motifs(p)
        assert len(motifs) == 1

    def test_numeric_sort_order(self, tmp_path):
        p = tmp_path / "m.h5"
        rng = np.random.default_rng(1)
        L = 4
        pos = [
            (
                rng.dirichlet(np.ones(4), size=L),
                rng.standard_normal((L, 4)),
                rng.standard_normal((2, L, 4)),
            )
            for _ in range(11)
        ]
        _make_h5(p, {"pos_patterns": pos})
        motifs = load_motifs(p)
        names = [m.name for m in motifs]
        assert names[9] == "pos_pattern_9"
        assert names[10] == "pos_pattern_10"

    def test_empty_file_returns_empty(self, tmp_path):
        p = tmp_path / "empty.h5"
        with h5py.File(p, "w"):
            pass
        assert load_motifs(p) == []

    def test_missing_sequence_dataset_raises(self, tmp_path):
        p = tmp_path / "m.h5"
        with h5py.File(p, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("hypothetical_contribs", data=np.zeros((6, 4)))
            # "sequence" intentionally omitted
        with pytest.raises(ValueError, match="sequence"):
            load_motifs(p)

    def test_missing_hypothetical_contribs_dataset_raises(self, tmp_path):
        p = tmp_path / "m.h5"
        with h5py.File(p, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=np.zeros((6, 4)))
            # "hypothetical_contribs" intentionally omitted
        with pytest.raises(ValueError, match="hypothetical_contribs"):
            load_motifs(p)

    def test_wrong_shape_sequence_raises(self, tmp_path):
        """sequence stored as (L, 5) instead of (L, 4) should raise."""
        p = tmp_path / "m.h5"
        with h5py.File(p, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=np.zeros((6, 5)))
            pg.create_dataset("hypothetical_contribs", data=np.zeros((6, 4)))
        with pytest.raises(ValueError, match="shape"):
            load_motifs(p)

    def test_wrong_shape_hyp_contribs_raises(self, tmp_path):
        """hypothetical_contribs stored with wrong number of channels should raise."""
        p = tmp_path / "m.h5"
        with h5py.File(p, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=np.zeros((6, 4)))
            pg.create_dataset("hypothetical_contribs", data=np.zeros((6, 3)))
        with pytest.raises(ValueError, match="shape"):
            load_motifs(p)

    def test_1d_sequence_dataset_raises(self, tmp_path):
        """sequence stored as 1-D (not a matrix) should raise."""
        p = tmp_path / "m.h5"
        with h5py.File(p, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=np.zeros(6))
            pg.create_dataset("hypothetical_contribs", data=np.zeros((6, 4)))
        with pytest.raises(ValueError, match="shape"):
            load_motifs(p)

    def test_contribution_support_span_trims_weak_flanks(self):
        track = np.zeros((4, 10))
        track[:, 3:7] = 1.0
        track[:, 2] = 0.05
        track[:, 7] = 0.05
        assert contribution_support_span(track, threshold=0.3) == (3, 7)

    def test_contribution_support_span_threshold_zero_keeps_full_width(self):
        track = np.zeros((4, 10))
        track[:, 3:7] = 1.0
        assert contribution_support_span(track, threshold=0.0) == (0, 10)

    def test_trim_motifs_prefers_contrib_scores(self, tmp_path):
        p = tmp_path / "m.h5"
        L = 10
        pwm = np.arange(L * 4, dtype=float).reshape(L, 4)
        mhc = np.arange(100, 100 + L * 4, dtype=float).reshape(L, 4)
        seqlets = np.zeros((2, L, 4))
        _make_h5(p, {"pos_patterns": [(pwm, mhc, seqlets)]})
        with h5py.File(p, "a") as f:
            contrib = np.zeros((L, 4))
            contrib[3:7] = 1.0
            contrib[2] = 0.05
            contrib[7] = 0.05
            f["pos_patterns/pattern_0"].create_dataset("contrib_scores", data=contrib)

        motifs = load_motifs(p)
        trimmed, spans, sources = trim_motifs_by_contrib_scores(p, motifs, threshold=0.3)

        assert spans["pos_pattern_0"] == (3, 7)
        assert sources["pos_pattern_0"] == "contrib_scores"
        assert trimmed[0].length == 4
        np.testing.assert_array_equal(trimmed[0].pwm, pwm.T[:, 3:7])
        np.testing.assert_array_equal(trimmed[0].mean_hyp_contrib, mhc.T[:, 3:7])

    def test_trim_motifs_falls_back_to_hypothetical_contribs(self, tmp_path):
        p = tmp_path / "m.h5"
        L = 8
        rng = np.random.default_rng(5)
        pwm = rng.dirichlet(np.ones(4), size=L)
        mhc = np.zeros((L, 4))
        mhc[2:5] = 2.0
        seqlets = np.zeros((2, L, 4))
        _make_h5(p, {"pos_patterns": [(pwm, mhc, seqlets)]})

        motifs = load_motifs(p)
        trimmed, spans, sources = trim_motifs_by_contrib_scores(p, motifs, threshold=0.3)

        assert spans["pos_pattern_0"] == (2, 5)
        assert sources["pos_pattern_0"] == "hypothetical_contribs"
        assert trimmed[0].length == 3


# ---------------------------------------------------------------------------
# load_seqlet_windows
# ---------------------------------------------------------------------------


class TestLoadSeqletWindows:
    def _write_h5(self, path: Path, L: int = 6, n_seqlets: int = 5):
        rng = np.random.default_rng(42)
        pwm = rng.dirichlet(np.ones(4), size=L)
        mhc = rng.standard_normal((L, 4))
        seqlets = rng.standard_normal((n_seqlets, L, 4))
        _make_h5(path, {"pos_patterns": [(pwm, mhc, seqlets)]})
        return pwm, mhc, seqlets

    def test_count_and_shape(self, tmp_path):
        p = tmp_path / "s.h5"
        L, n = 6, 5
        self._write_h5(p, L=L, n_seqlets=n)
        windows = load_seqlet_windows(p)
        assert len(windows) == n
        for _, w in windows:
            assert w.shape == (4, L)

    def test_values_transposed_correctly(self, tmp_path):
        p = tmp_path / "s.h5"
        L, n = 4, 3
        _, _, seqlets = self._write_h5(p, L=L, n_seqlets=n)
        windows = load_seqlet_windows(p)
        for i, (_, w) in enumerate(windows):
            np.testing.assert_array_equal(w, seqlets[i].T)

    def test_motif_object_returned(self, tmp_path):
        p = tmp_path / "s.h5"
        self._write_h5(p)
        windows = load_seqlet_windows(p)
        assert all(isinstance(m, Motif) for m, _ in windows)
        assert all(m.name == "pos_pattern_0" for m, _ in windows)

    def test_filter_by_motif_list(self, tmp_path):
        p = tmp_path / "s.h5"
        rng = np.random.default_rng(0)
        L = 5
        # Two patterns: pos_pattern_0 and pos_pattern_1
        pos = [
            (
                rng.dirichlet(np.ones(4), size=L),
                rng.standard_normal((L, 4)),
                rng.standard_normal((4, L, 4)),
            ),
            (
                rng.dirichlet(np.ones(4), size=L),
                rng.standard_normal((L, 4)),
                rng.standard_normal((3, L, 4)),
            ),
        ]
        _make_h5(p, {"pos_patterns": pos})
        # Load only pattern_0
        motifs = load_motifs(p, pattern_groups=("pos_patterns",))
        motifs_filter = [m for m in motifs if m.name == "pos_pattern_0"]
        windows = load_seqlet_windows(p, motifs=motifs_filter)
        assert len(windows) == 4  # only pattern_0's 4 seqlets
        assert all(m.name == "pos_pattern_0" for m, _ in windows)

    def test_filter_uses_provided_motif_object(self, tmp_path):
        """Motif object in output should be the one from the provided list."""
        p = tmp_path / "s.h5"
        self._write_h5(p, L=6, n_seqlets=2)
        motifs = load_motifs(p)
        windows = load_seqlet_windows(p, motifs=motifs)
        for m, _ in windows:
            assert m is motifs[0]

    def test_unmatched_motif_name_excluded(self, tmp_path):
        p = tmp_path / "s.h5"
        self._write_h5(p, L=6, n_seqlets=3)
        fake_motif = Motif(
            name="nonexistent",
            pwm=np.full((4, 6), 0.25),
            mean_hyp_contrib=np.zeros((4, 6)),
        )
        windows = load_seqlet_windows(p, motifs=[fake_motif])
        assert windows == []

    def test_multiple_patterns_aggregate(self, tmp_path):
        p = tmp_path / "s.h5"
        rng = np.random.default_rng(0)
        L = 5
        pos = [
            (
                rng.dirichlet(np.ones(4), size=L),
                rng.standard_normal((L, 4)),
                rng.standard_normal((4, L, 4)),
            ),
            (
                rng.dirichlet(np.ones(4), size=L),
                rng.standard_normal((L, 4)),
                rng.standard_normal((7, L, 4)),
            ),
        ]
        _make_h5(p, {"pos_patterns": pos})
        windows = load_seqlet_windows(p)
        assert len(windows) == 4 + 7

    def test_missing_seqlets_group_raises(self, tmp_path):
        p = tmp_path / "s.h5"
        rng = np.random.default_rng(0)
        L = 5
        with h5py.File(p, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=rng.dirichlet(np.ones(4), size=L))
            pg.create_dataset("hypothetical_contribs", data=rng.standard_normal((L, 4)))
            # "seqlets" group intentionally omitted
        with pytest.raises(ValueError, match="seqlets"):
            load_seqlet_windows(p)

    def test_missing_seqlets_hyp_contribs_raises(self, tmp_path):
        p = tmp_path / "s.h5"
        rng = np.random.default_rng(0)
        L = 5
        with h5py.File(p, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=rng.dirichlet(np.ones(4), size=L))
            pg.create_dataset("hypothetical_contribs", data=rng.standard_normal((L, 4)))
            pg.create_group("seqlets")  # exists but "hypothetical_contribs" missing
        with pytest.raises(ValueError, match="seqlets"):
            load_seqlet_windows(p)

    def test_seqlets_wrong_ndim_raises(self, tmp_path):
        """Seqlet array stored as (n, L) instead of (n, L, 4) should raise."""
        p = tmp_path / "s.h5"
        rng = np.random.default_rng(0)
        L = 5
        with h5py.File(p, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=rng.dirichlet(np.ones(4), size=L))
            pg.create_dataset("hypothetical_contribs", data=rng.standard_normal((L, 4)))
            pg.create_dataset("seqlets/hypothetical_contribs", data=rng.standard_normal((3, L)))
        with pytest.raises(ValueError, match="shape"):
            load_seqlet_windows(p)

    def test_seqlets_wrong_last_axis_raises(self, tmp_path):
        """Seqlet array stored as (n, L, 5) should raise."""
        p = tmp_path / "s.h5"
        rng = np.random.default_rng(0)
        L = 5
        with h5py.File(p, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=rng.dirichlet(np.ones(4), size=L))
            pg.create_dataset("hypothetical_contribs", data=rng.standard_normal((L, 4)))
            pg.create_dataset("seqlets/hypothetical_contribs", data=rng.standard_normal((3, L, 5)))
        with pytest.raises(ValueError, match="shape"):
            load_seqlet_windows(p)

    def test_seqlet_L_mismatch_raises(self, tmp_path):
        """Seqlet L (dim 1) differs from pattern L (sequence dim 0)."""
        p = tmp_path / "s.h5"
        rng = np.random.default_rng(0)
        L = 6
        with h5py.File(p, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=rng.dirichlet(np.ones(4), size=L))
            pg.create_dataset("hypothetical_contribs", data=rng.standard_normal((L, 4)))
            # seqlet L=4 but pattern L=6
            pg.create_dataset("seqlets/hypothetical_contribs", data=rng.standard_normal((3, 4, 4)))
        with pytest.raises(ValueError, match="[Ll]"):
            load_seqlet_windows(p)


# ---------------------------------------------------------------------------
# load_attribution_maps
# ---------------------------------------------------------------------------


class TestLoadAttributionMaps:
    def _make_pair(self, tmp_path, n=4, N=20, seed=0):
        rng = np.random.default_rng(seed)
        # OHE: one-hot encoded — argmax gives base index
        bases = rng.integers(0, 4, size=(n, N))
        ohe = np.zeros((n, 4, N), dtype=np.int8)
        for ex in range(n):
            for pos in range(N):
                ohe[ex, bases[ex, pos], pos] = 1
        attr = rng.standard_normal((n, 4, N)).astype(np.float32)
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        _make_npz(attr_path, attr)
        _make_npz(ohe_path, ohe)
        return attr, ohe, bases

    def test_count_and_length(self, tmp_path):
        n, N = 5, 30
        self._make_pair(tmp_path, n=n, N=N)
        maps = load_attribution_maps(tmp_path / "attr.npz", tmp_path / "ohe.npz")
        assert len(maps) == n
        for m in maps:
            assert len(m.sequence) == N
            assert m.attributions.shape == (4, N)

    def test_sequence_correct(self, tmp_path):
        n, N = 3, 10
        attr, ohe, bases = self._make_pair(tmp_path, n=n, N=N)
        maps = load_attribution_maps(tmp_path / "attr.npz", tmp_path / "ohe.npz")
        base_chars = "ACGT"
        for ex in range(n):
            expected_seq = "".join(base_chars[bases[ex, pos]] for pos in range(N))
            assert maps[ex].sequence == expected_seq

    def test_attributions_float64(self, tmp_path):
        self._make_pair(tmp_path, n=2, N=10)
        maps = load_attribution_maps(tmp_path / "attr.npz", tmp_path / "ohe.npz")
        for m in maps:
            assert m.attributions.dtype == np.float64

    def test_attributions_values_match(self, tmp_path):
        n, N = 2, 8
        attr, _, _ = self._make_pair(tmp_path, n=n, N=N)
        maps = load_attribution_maps(tmp_path / "attr.npz", tmp_path / "ohe.npz")
        for ex in range(n):
            np.testing.assert_array_almost_equal(maps[ex].attributions, attr[ex].astype(np.float64))

    def test_indices_subset(self, tmp_path):
        n, N = 10, 15
        attr, ohe, bases = self._make_pair(tmp_path, n=n, N=N)
        indices = np.array([0, 3, 7])
        maps = load_attribution_maps(tmp_path / "attr.npz", tmp_path / "ohe.npz", indices=indices)
        assert len(maps) == 3
        base_chars = "ACGT"
        for k, ex in enumerate(indices):
            expected_seq = "".join(base_chars[bases[ex, pos]] for pos in range(N))
            assert maps[k].sequence == expected_seq

    def test_indices_none_loads_all(self, tmp_path):
        n, N = 6, 12
        self._make_pair(tmp_path, n=n, N=N)
        maps = load_attribution_maps(tmp_path / "attr.npz", tmp_path / "ohe.npz", indices=None)
        assert len(maps) == n

    def test_fallback_to_first_key_attr(self, tmp_path, capsys):
        """attr saved with a non-arr_0 key loads via fallback with a warning."""
        rng = np.random.default_rng(0)
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path, attributions=rng.standard_normal((3, 4, 10)))
        np.savez(ohe_path, np.zeros((3, 4, 10), dtype=np.int8))
        maps = load_attribution_maps(attr_path, ohe_path)
        assert len(maps) == 3
        assert "Warning" in capsys.readouterr().err

    def test_fallback_to_first_key_ohe(self, tmp_path, capsys):
        """ohe saved with a non-arr_0 key loads via fallback with a warning."""
        rng = np.random.default_rng(0)
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path, rng.standard_normal((3, 4, 10)))
        np.savez(ohe_path, sequences=np.zeros((3, 4, 10), dtype=np.int8))
        maps = load_attribution_maps(attr_path, ohe_path)
        assert len(maps) == 3
        assert "Warning" in capsys.readouterr().err

    def test_empty_npz_raises(self, tmp_path):
        """npz file containing no arrays raises ValueError."""
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path)  # no arrays
        np.savez(ohe_path, np.zeros((3, 4, 10), dtype=np.int8))
        with pytest.raises(ValueError, match="contains no arrays"):
            load_attribution_maps(attr_path, ohe_path)

    def test_attr_not_3d_raises(self, tmp_path):
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path, np.zeros((4, 10)))  # 2-D, not 3-D
        np.savez(ohe_path, np.zeros((3, 4, 10)))
        with pytest.raises(ValueError, match="3-D"):
            load_attribution_maps(attr_path, ohe_path)

    def test_ohe_not_3d_raises(self, tmp_path):
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path, np.zeros((3, 4, 10)))
        np.savez(ohe_path, np.zeros((4, 10)))  # 2-D, not 3-D
        with pytest.raises(ValueError, match="3-D"):
            load_attribution_maps(attr_path, ohe_path)

    def test_attr_wrong_channels_raises(self, tmp_path):
        """attr with 5 channels instead of 4 should raise."""
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path, np.zeros((3, 5, 10)))
        np.savez(ohe_path, np.zeros((3, 4, 10)))
        with pytest.raises(ValueError, match="4 channels"):
            load_attribution_maps(attr_path, ohe_path)

    def test_ohe_wrong_channels_raises(self, tmp_path):
        """ohe with 3 channels instead of 4 should raise."""
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path, np.zeros((3, 4, 10)))
        np.savez(ohe_path, np.zeros((3, 3, 10)))
        with pytest.raises(ValueError, match="4 channels"):
            load_attribution_maps(attr_path, ohe_path)

    def test_shape_mismatch_raises(self, tmp_path):
        """attr and ohe with different n should raise."""
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path, np.zeros((5, 4, 20)))
        np.savez(ohe_path, np.zeros((6, 4, 20)))
        with pytest.raises(ValueError, match="same shape"):
            load_attribution_maps(attr_path, ohe_path)

    def test_seq_len_mismatch_raises(self, tmp_path):
        """attr and ohe with same n but different N should raise."""
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path, np.zeros((3, 4, 20)))
        np.savez(ohe_path, np.zeros((3, 4, 15)))
        with pytest.raises(ValueError, match="same shape"):
            load_attribution_maps(attr_path, ohe_path)

    def test_warns_on_projected_attr_array(self, tmp_path, capsys):
        """OHE-masked projected attribution arrays trigger a stderr warning."""
        attr, ohe, _ = self._make_pair(tmp_path, n=3, N=20, seed=11)
        projected = attr * ohe
        assert is_projected_attribution_array(projected, ohe)
        assert not is_projected_attribution_array(attr, ohe)

        proj_path = tmp_path / "proj.npz"
        _make_npz(proj_path, projected)
        load_attribution_maps(proj_path, tmp_path / "ohe.npz")
        assert "projected contribution scores" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# write_annotations
# ---------------------------------------------------------------------------


class TestWriteAnnotations:
    def _make_ann(self, name, start, end, alpha=1.0, log_score=-5.0, strand="+"):
        return Annotation(
            motif_name=name,
            start=start,
            end=end,
            alpha=alpha,
            log_score=log_score,
            strand=strand,
        )

    def test_header_present(self, tmp_path):
        p = tmp_path / "out.tsv"
        write_annotations(p, [])
        lines = p.read_text().splitlines()
        assert lines[0] == "sequence_id\tmotif_name\tstrand\tstart\tend\talpha\tlog_score"

    def test_basic_round_trip(self, tmp_path):
        p = tmp_path / "out.tsv"
        ann = self._make_ann("motif_0", 10, 16, alpha=2.5, log_score=-3.14, strand="-")
        write_annotations(p, [("seq1", [ann])])
        lines = p.read_text().splitlines()
        assert len(lines) == 2
        parts = lines[1].split("\t")
        assert parts[0] == "seq1"
        assert parts[1] == "motif_0"
        assert parts[2] == "-"
        assert int(parts[3]) == 10
        assert int(parts[4]) == 16
        assert abs(float(parts[5]) - 2.5) < 1e-5
        assert abs(float(parts[6]) - (-3.14)) < 1e-4

    def test_empty_annotation_list_omitted(self, tmp_path):
        p = tmp_path / "out.tsv"
        write_annotations(p, [("seq1", []), ("seq2", [self._make_ann("m", 0, 5)])])
        lines = p.read_text().splitlines()
        assert len(lines) == 2  # header + seq2 only
        assert lines[1].startswith("seq2")

    def test_multiple_annotations_per_sequence(self, tmp_path):
        p = tmp_path / "out.tsv"
        anns = [self._make_ann("m", 0, 5), self._make_ann("m", 20, 25)]
        write_annotations(p, [("s1", anns)])
        lines = p.read_text().splitlines()
        assert len(lines) == 3

    def test_multiple_sequences(self, tmp_path):
        p = tmp_path / "out.tsv"
        results = [
            ("s1", [self._make_ann("ma", 0, 4)]),
            ("s2", [self._make_ann("mb", 5, 9), self._make_ann("mb", 15, 19)]),
        ]
        write_annotations(p, results)
        lines = p.read_text().splitlines()
        assert len(lines) == 4  # header + 3 annotations

    def test_overwrites_existing_file(self, tmp_path):
        p = tmp_path / "out.tsv"
        p.write_text("old content\n")
        write_annotations(p, [("s1", [self._make_ann("m", 0, 5)])])
        assert "old content" not in p.read_text()

    def test_output_is_tab_separated(self, tmp_path):
        p = tmp_path / "out.tsv"
        write_annotations(p, [("s1", [self._make_ann("m", 1, 7)])])
        lines = p.read_text().splitlines()
        assert len(lines[1].split("\t")) == 7

    def test_write_and_load_gzip_annotations(self, tmp_path):
        p = tmp_path / "nested" / "out.tsv.gz"
        write_annotations(p, [("s1", [self._make_ann("m", 2, 9)])])
        loaded = load_annotations(p)
        assert list(loaded.keys()) == ["s1"]
        assert loaded["s1"][0].start == 2 and loaded["s1"][0].end == 9


class TestGenomicExportAndDedup:
    def _gh(
        self,
        chrom: str,
        start: int,
        end: int,
        motif: str = "pos_pattern_0",
        strand: str = "+",
        alpha: float = 1.0,
        log_score: float = 10.0,
        seq_id: str = "0",
        peak_name: str = "pk0",
    ) -> GenomicHit:
        return GenomicHit(
            chrom=chrom,
            start=start,
            end=end,
            motif_name=motif,
            strand=strand,
            alpha=alpha,
            log_score=log_score,
            sequence_id=seq_id,
            rel_start=10,
            rel_end=10 + (end - start),
            peak_name=peak_name,
        )

    def test_genomic_hit_validation(self):
        with pytest.raises(ValueError, match="end"):
            self._gh("chr1", 100, 100)
        with pytest.raises(ValueError, match="strand"):
            self._gh("chr1", 100, 110, strand="*")
        with pytest.raises(ValueError, match="rel_end"):
            GenomicHit("chr1", 100, 110, "m", "+", 1.0, 5.0, "0", 10, 10)

    def test_project_annotations_to_genome_with_crop_offset(self):
        results = [
            ("0", [Annotation("m0", 10, 18, 1.5, 12.0, "+")]),
            ("1", [Annotation("m0", 5, 13, 2.0, 15.0, "-")]),
            ("missing", [Annotation("m0", 0, 5, 1.0, 5.0, "+")]),
        ]
        intervals = {"0": ("chr2", 1000), "1": ("chr1", 5000)}
        names = {"0": "peakA", "1": "peakB"}
        hits = project_annotations_to_genome(results, intervals, crop_offset=50, peak_names=names)
        assert len(hits) == 2
        # Sorted by chrom, so chr1 comes before chr2
        assert hits[0].chrom == "chr1"
        assert (hits[0].start, hits[0].end) == (5055, 5063)
        assert (hits[0].rel_start, hits[0].rel_end) == (5, 13)
        assert hits[0].peak_name == "peakB"
        assert hits[1].chrom == "chr2"
        assert (hits[1].start, hits[1].end) == (1060, 1068)
        assert hits[1].peak_name == "peakA"

    def test_deduplicate_exact_keeps_highest_score(self):
        h_low = self._gh("chr1", 1000, 1008, log_score=8.0, alpha=1.2, seq_id="0")
        h_high = self._gh("chr1", 1000, 1008, log_score=14.0, alpha=1.8, seq_id="1")
        h_other_strand = self._gh("chr1", 1000, 1008, strand="-", log_score=9.0, seq_id="2")
        h_shifted = self._gh("chr1", 1002, 1010, log_score=7.0, seq_id="3")

        all_hits = [h_low, h_high, h_other_strand, h_shifted]
        none_hits = deduplicate_genomic_hits(all_hits, mode="none")
        assert len(none_hits) == 4

        exact = deduplicate_genomic_hits(all_hits, mode="exact")
        assert len(exact) == 3
        assert h_high in exact and h_low not in exact
        assert h_other_strand in exact and h_shifted in exact

    def test_deduplicate_same_motif_preserves_nonoverlapping_chain_ends(self):
        # 3-hit chain: [100,110) score 20, [108,118) score 5 (bridge), [116,126) score 15
        # Greedy non-overlap keeps BOTH outer hits and drops the lower-scoring bridge.
        h_left = self._gh("chr1", 100, 110, motif="m0", log_score=20.0, seq_id="0")
        h_mid = self._gh("chr1", 108, 118, motif="m0", log_score=5.0, seq_id="1")
        h_right = self._gh("chr1", 116, 126, motif="m0", log_score=15.0, seq_id="2")
        h_other_motif = self._gh("chr1", 102, 112, motif="m1", log_score=12.0, seq_id="3")

        same = deduplicate_genomic_hits([h_left, h_mid, h_right, h_other_motif], mode="same_motif")
        assert same == [h_left, h_other_motif, h_right]

        any_ov = deduplicate_genomic_hits(
            [h_left, h_mid, h_right, h_other_motif], mode="any_overlap"
        )
        assert any_ov == [h_left, h_right]

    def test_deduplicate_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="deduplicate mode"):
            deduplicate_genomic_hits([], mode="bogus")

    def test_write_genomic_tsv_and_bed_plain_and_gzip(self, tmp_path):
        hits = [
            self._gh("chr1", 100, 108, motif="m0", strand="+", alpha=2.5, log_score=12.3),
            self._gh("chr2", 200, 206, motif="m1", strand="-", alpha=15.0, log_score=9.5),
        ]
        tsv_gz = tmp_path / "hits.tsv.gz"
        bed_gz = tmp_path / "hits.bed.gz"
        write_genomic_hits_tsv(tsv_gz, hits)
        write_genomic_hits_bed(bed_gz, hits)

        with gzip.open(tsv_gz, "rt") as fh:
            tsv_lines = fh.read().splitlines()
        assert tsv_lines[0].startswith("chr\tstart\tend\tmotif_name\tstrand\talpha\tlog_score")
        assert len(tsv_lines) == 3

        # load_annotations recovers peak-local rel_start/rel_end from genomic TSV
        reloaded = load_annotations(tsv_gz)
        assert reloaded["0"][0].start == 10 and reloaded["0"][0].end == 18

        with gzip.open(bed_gz, "rt") as fh:
            bed_lines = fh.read().splitlines()
        assert len(bed_lines) == 2
        cols0 = bed_lines[0].split("\t")
        cols1 = bed_lines[1].split("\t")
        assert cols0 == ["chr1", "100", "108", "m0", "250", "+"]
        assert cols1 == ["chr2", "200", "206", "m1", "1000", "-"]  # clamped to 1000

    def test_load_region_peak_names_npz_and_bed(self, tmp_path):
        npz_path = tmp_path / "regions.npz"
        np.savez(
            npz_path,
            chr=np.array(["chr1", "chr2"]),
            start=np.array([100, 200]),
            peak_id=np.array([10, 20]),
            peak_name=np.array(["pkA", "pkB"]),
        )
        assert load_region_peak_names(npz_path) == {"10": "pkA", "20": "pkB"}

        npz_no_name = tmp_path / "regions_noname.npz"
        np.savez(npz_no_name, chr=np.array(["chr1"]), start=np.array([100]))
        assert load_region_peak_names(npz_no_name) == {}

        bed_path = tmp_path / "peaks.narrowPeak.gz"
        with gzip.open(bed_path, "wt") as fh:
            fh.write("# comment\nchr1\t100\t200\tpk1\t0\t.\nchr2\t300\t400\t.\t0\t.\n")
        assert load_region_peak_names(bed_path) == {"0": "pk1"}


class TestBigWigAndFastaIO:
    def test_load_fasta_index_with_and_without_fai(self, tmp_path):
        fa = tmp_path / "genome.fa"
        seq1 = "ACGTACGTAC" + "TTGGCCAATT" + "ACG"
        seq2 = "ggggcccc"
        fa.write_bytes(
            b">chr1 extra description\n"
            + seq1[:10].encode()
            + b"\n"
            + seq1[10:20].encode()
            + b"\n"
            + seq1[20:].encode()
            + b"\n>chr2\n"
            + seq2.encode()
            + b"\n"
        )
        idx_scan = load_fasta_index(fa)
        assert idx_scan["chr1"][0] == len(seq1)
        assert idx_scan["chr1"][2:] == (10, 11)
        assert idx_scan["chr2"][0] == len(seq2)

        # Write matching .fai and confirm identical index
        fai = tmp_path / "genome.fa.fai"
        fai.write_text(
            "".join(
                f"{chrom}\t{ln}\t{off}\t{lb}\t{lw}\n"
                for chrom, (ln, off, lb, lw) in idx_scan.items()
            )
        )
        idx_file = load_fasta_index(fa)
        assert idx_file == idx_scan

        gz = tmp_path / "genome.fa.gz"
        gz.write_bytes(b"")
        with pytest.raises(ValueError, match="Compressed FASTA"):
            load_fasta_index(gz)

    def test_resolve_bigwig_region_layout_modes(self, tmp_path):
        # 1) Summit-centered narrowPeak + region_width + crop_width
        npk = tmp_path / "peaks.narrowPeak"
        npk.write_text(
            "chr1\t10000\t10200\tp0\t0\t.\t0\t-1\t-1\t100\n"
            "chr1\t20000\t20300\tp1\t0\t.\t0\t-1\t-1\t150\n"
        )
        reg, wlen, coff = resolve_bigwig_region_layout(
            regions_bed=npk, region_width=2114, crop_width=1000
        )
        assert wlen == 1000
        assert coff == 557
        assert reg["0"] == ("chr1", 10100 - 1057)

        # Variable-width BED without region_width or crop_offset raises
        with pytest.raises(ValueError, match="region-width"):
            resolve_bigwig_region_layout(regions_bed=npk, crop_width=1000)
        with pytest.raises(ValueError, match="region-width"):
            resolve_bigwig_region_layout(regions_bed=npk)

        # 2) Uniform-width BED without region_width
        bed = tmp_path / "uniform.bed"
        bed.write_text("chr1\t100\t300\nchr1\t500\t700\n")
        reg_u, wlen_u, coff_u = resolve_bigwig_region_layout(regions_bed=bed)
        assert (wlen_u, coff_u) == (200, 0)
        assert reg_u == {"0": ("chr1", 100), "1": ("chr1", 500)}
        _, wlen_uc, coff_uc = resolve_bigwig_region_layout(regions_bed=bed, crop_width=100)
        assert (wlen_uc, coff_uc) == (100, 50)

        # 3) Fi-NeMo regions.npz infers width from sequences.npy header
        rnpz = tmp_path / "regions.npz"
        np.savez(
            rnpz,
            chr=np.array(["chr1", "chr1"]),
            start=np.array([1000, 5000]),
            sequences=np.zeros((2, 4, 200), dtype=np.int8),
        )
        reg_n, wlen_n, coff_n = resolve_bigwig_region_layout(regions_npz=rnpz, crop_width=100)
        assert (wlen_n, coff_n) == (100, 50)
        assert reg_n["0"] == ("chr1", 1000)

        with pytest.raises(ValueError, match="exceeds region width"):
            resolve_bigwig_region_layout(regions_bed=bed, crop_width=300)

    def test_load_attribution_batch_from_bigwig_matches_npz_and_handles_edge_cases(self, tmp_path):
        from figwig import write_bigwig

        rng = np.random.default_rng(7)
        chrom_len = 300
        bases_str = "".join("ACGT"[int(i)] for i in rng.integers(0, 4, size=chrom_len))
        # Put an N at pos 65 and lowercase bases at pos 70..75
        bases_str = (
            bases_str[:65] + "N" + bases_str[66:70] + bases_str[70:75].lower() + bases_str[75:]
        )
        fa = tmp_path / "ref.fa"
        wrapped = "\n".join(bases_str[i : i + 60] for i in range(0, chrom_len, 60))
        fa.write_text(f">chr1\n{wrapped}\n")

        track = rng.normal(0.0, 0.2, size=chrom_len).astype(np.float32)
        bw_path = tmp_path / "contrib.bigWig"
        write_bigwig(bw_path, {"chr1": chrom_len}, ["chr1"], [0], track[None, :], n_jobs=1)

        # Build matching NPZ for two windows [50, 110) and [150, 210)
        base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
        ohe = np.zeros((2, 4, 60), dtype=np.int8)
        attr = np.zeros((2, 4, 60), dtype=np.float32)
        for ex, start in enumerate((50, 150)):
            for j in range(60):
                ch = bases_str[start + j].upper()
                if ch in base_map:
                    b = base_map[ch]
                    ohe[ex, b, j] = 1
                    attr[ex, b, j] = track[start + j]
        attr_npz = tmp_path / "attr.npz"
        ohe_npz = tmp_path / "ohe.npz"
        np.savez(attr_npz, attr)
        np.savez(ohe_npz, ohe)

        npz_batch = load_attribution_batch(attr_npz, ohe_npz, crop_width=40, warn_projected=False)
        regions = {"0": ("chr1", 50), "1": ("chr1", 150)}
        bw_batch = load_attribution_batch_from_bigwig(
            bw_path, fa, regions, window_len=40, crop_offset=10, n_jobs=1
        )
        assert bw_batch.sequence_ids == ["0", "1"]
        np.testing.assert_array_equal(bw_batch.packed_bases, npz_batch.packed_bases)
        np.testing.assert_allclose(bw_batch.attributions, npz_batch.attributions, atol=1e-6)
        # Position 65 -> offset 5 in [60, 100) is 'N', so all 4 channels must be zero
        assert np.all(bw_batch.attributions[0, :, 5] == 0.0)

        # Subset via indices + max_examples
        sub_int = load_attribution_batch_from_bigwig(
            bw_path, fa, regions, window_len=40, crop_offset=10, indices=np.array([1]), n_jobs=1
        )
        assert sub_int.sequence_ids == ["1"]
        np.testing.assert_allclose(sub_int.attributions[0], npz_batch.attributions[1], atol=1e-6)

        sub_bool = load_attribution_batch_from_bigwig(
            bw_path,
            fa,
            regions,
            window_len=40,
            crop_offset=10,
            indices=np.array([True, False]),
            n_jobs=1,
        )
        assert sub_bool.sequence_ids == ["0"]

        # Boundary-clipped region (negative start / past end) zero-pads cleanly
        clip_batch = load_attribution_batch_from_bigwig(
            bw_path, fa, {"edge": ("chr1", -5)}, window_len=20, crop_offset=0, n_jobs=1
        )
        assert np.all(clip_batch.attributions[0, :, :5] == 0.0)
        assert np.any(clip_batch.attributions[0, :, 5:] != 0.0)

        # Missing chromosome in FASTA raises clear error
        with pytest.raises(ValueError, match="not found in FASTA"):
            load_attribution_batch_from_bigwig(
                bw_path, fa, {"bad": ("chrMissing", 0)}, window_len=20, n_jobs=1
            )

        # Compact projected_only=True on both NPZ (streaming & indices & float16) and BigWig
        bw_2d = load_attribution_batch_from_bigwig(
            bw_path, fa, regions, window_len=40, crop_offset=10, n_jobs=1, projected_only=True
        )
        assert bw_2d.is_projected_scalar
        assert bw_2d.attributions.shape == (2, 40)

        attr_f16 = tmp_path / "attr_f16.npz"
        np.savez(attr_f16, attr.astype(np.float16))
        npz_2d_stream = load_attribution_batch(
            attr_f16, ohe_npz, crop_width=40, warn_projected=False, projected_only=True
        )
        npz_2d_idx = load_attribution_batch(
            attr_f16,
            ohe_npz,
            indices=np.array([0, 1]),
            crop_width=40,
            warn_projected=False,
            projected_only=True,
        )
        assert npz_2d_stream.is_projected_scalar and npz_2d_idx.is_projected_scalar
        np.testing.assert_array_equal(npz_2d_stream.packed_bases, bw_2d.packed_bases)
        np.testing.assert_allclose(npz_2d_stream.attributions, bw_2d.attributions, atol=1e-3)
        np.testing.assert_allclose(npz_2d_stream.attributions, npz_2d_idx.attributions, atol=1e-6)
