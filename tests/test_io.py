"""Tests for hmmmph.io — uses synthetic HDF5 and npz fixtures built in memory."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from hmmmph.io import (
    _sorted_pattern_keys,
    contribution_support_span,
    load_attribution_maps,
    load_motifs,
    load_seqlet_windows,
    trim_motifs_by_contrib_scores,
    write_annotations,
    write_hits,
    write_motif_data,
    write_parameters,
    write_run_outputs,
    write_summary,
)
from hmmmph.types import Annotation, Motif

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
                pg.create_dataset("sequence", data=pwm)              # (L, 4)
                pg.create_dataset("hypothetical_contribs", data=mhc) # (L, 4)
                sq = pg.create_group("seqlets")
                sq.create_dataset("hypothetical_contribs", data=seqlets)  # (n, L, 4)


def _make_npz(path: Path, arr: np.ndarray) -> None:
    np.savez(path, arr)  # saves under 'arr_0'


# ---------------------------------------------------------------------------
# _sorted_pattern_keys
# ---------------------------------------------------------------------------


class TestSortedPatternKeys:
    def test_numeric_order(self, tmp_path):
        p = tmp_path / "t.h5"
        with h5py.File(p, "w") as f:
            g = f.create_group("g")
            for k in ["pattern_10", "pattern_2", "pattern_0", "pattern_1"]:
                g.create_group(k)
        with h5py.File(p, "r") as f:
            keys = _sorted_pattern_keys(f["g"])
        assert keys == ["pattern_0", "pattern_1", "pattern_2", "pattern_10"]

    def test_single_key(self, tmp_path):
        p = tmp_path / "t.h5"
        with h5py.File(p, "w") as f:
            g = f.create_group("g")
            g.create_group("pattern_0")
        with h5py.File(p, "r") as f:
            assert _sorted_pattern_keys(f["g"]) == ["pattern_0"]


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
        assert motifs[1].name == "pos_pattern_1"
        assert motifs[2].name == "neg_pattern_0"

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
            np.testing.assert_array_almost_equal(
                maps[ex].attributions, attr[ex].astype(np.float64)
            )

    def test_indices_subset(self, tmp_path):
        n, N = 10, 15
        attr, ohe, bases = self._make_pair(tmp_path, n=n, N=N)
        indices = np.array([0, 3, 7])
        maps = load_attribution_maps(
            tmp_path / "attr.npz", tmp_path / "ohe.npz", indices=indices
        )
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
        np.savez(attr_path)   # no arrays
        np.savez(ohe_path, np.zeros((3, 4, 10), dtype=np.int8))
        with pytest.raises(ValueError, match="contains no arrays"):
            load_attribution_maps(attr_path, ohe_path)

    def test_attr_not_3d_raises(self, tmp_path):
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path, np.zeros((4, 10)))        # 2-D, not 3-D
        np.savez(ohe_path, np.zeros((3, 4, 10)))
        with pytest.raises(ValueError, match="3-D"):
            load_attribution_maps(attr_path, ohe_path)

    def test_ohe_not_3d_raises(self, tmp_path):
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path, np.zeros((3, 4, 10)))
        np.savez(ohe_path, np.zeros((4, 10)))          # 2-D, not 3-D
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


# ---------------------------------------------------------------------------
# write_annotations
# ---------------------------------------------------------------------------


class TestWriteAnnotations:
    def _make_ann(self, name, start, end, alpha=1.0, log_score=-5.0):
        return Annotation(motif_name=name, start=start, end=end, alpha=alpha, log_score=log_score)

    def test_header_present(self, tmp_path):
        p = tmp_path / "out.tsv"
        write_annotations(p, [])
        lines = p.read_text().splitlines()
        assert lines[0] == "sequence_id\tmotif_name\tstart\tend\talpha\tlog_score"

    def test_basic_round_trip(self, tmp_path):
        p = tmp_path / "out.tsv"
        ann = self._make_ann("motif_0", 10, 16, alpha=2.5, log_score=-3.14)
        write_annotations(p, [("seq1", [ann])])
        lines = p.read_text().splitlines()
        assert len(lines) == 2
        parts = lines[1].split("\t")
        assert parts[0] == "seq1"
        assert parts[1] == "motif_0"
        assert int(parts[2]) == 10
        assert int(parts[3]) == 16
        assert abs(float(parts[4]) - 2.5) < 1e-5
        assert abs(float(parts[5]) - (-3.14)) < 1e-4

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
        assert len(lines[1].split("\t")) == 6


class TestRichOutputs:
    def _ann(self, name="m", start=1, end=5, alpha=2.0, log_score=-1.0):
        return Annotation(name, start, end, alpha, log_score)

    def test_write_hits_schema_and_rank(self, tmp_path):
        p = tmp_path / "hits.tsv"
        results = [("s1", [self._ann(start=10, end=14), self._ann(start=2, end=6)])]
        write_hits(p, results, {"m": 4})
        lines = p.read_text().splitlines()
        assert lines[0] == (
            "sequence_id\tstart\tend\tmotif_name\talpha\tlog_score"
            "\tmotif_length\trank_in_sequence"
        )
        assert lines[1].split("\t")[1:3] == ["2", "6"]
        assert lines[1].endswith("\t1")
        assert lines[2].endswith("\t2")

    def test_write_motif_data(self, tmp_path):
        p = tmp_path / "motif_data.tsv"
        write_motif_data(
            p,
            [
                {
                    "motif_name": "m",
                    "length": 4,
                    "snr": 1.25,
                    "mean_ic": 0.75,
                    "informative_cols": 3,
                    "decode_trim_start": 1,
                    "decode_trim_end": 5,
                    "decode_trim_source": "contrib_scores",
                }
            ],
        )
        lines = p.read_text().splitlines()
        assert lines[0].startswith("motif_name\tlength\tsnr")
        assert lines[1].split("\t")[0] == "m"

    def test_write_summary_empty_annotations_includes_motif(self, tmp_path):
        p = tmp_path / "summary.tsv"
        write_summary(p, [("s1", [])], ["m"])
        lines = p.read_text().splitlines()
        assert lines[1].split("\t")[:3] == ["m", "0", "0"]

    def test_write_parameters_json(self, tmp_path):
        p = tmp_path / "parameters.json"
        write_parameters(p, {"arr": np.array([1.0, 2.0]), "nested": {"x": np.int64(3)}})
        text = p.read_text()
        assert '"arr": [' in text
        assert '"x": 3' in text

    def test_write_run_outputs_creates_all_files(self, tmp_path):
        out_dir = tmp_path / "run"
        rows = [
            {
                "motif_name": "m",
                "length": 4,
                "snr": 1.0,
                "mean_ic": 0.5,
                "informative_cols": 2,
                "decode_trim_start": 0,
                "decode_trim_end": 4,
                "decode_trim_source": "hypothetical_contribs",
            }
        ]
        write_run_outputs(out_dir, [("s1", [self._ann()])], rows, {"inputs": {"motifs": "m.h5"}})
        assert sorted(p.name for p in out_dir.iterdir()) == [
            "annotations.tsv",
            "hits.tsv",
            "motif_data.tsv",
            "parameters.json",
            "summary.tsv",
        ]
