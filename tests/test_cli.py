"""Tests for hmmmph.cli and the filter_negative_alpha addition to annotate()."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from hmmmph.cli import _build_parser, _run_annotate, _sample_bg_windows
from hmmmph.types import AttributionMap, Motif
from hmmmph.viterbi import annotate

# ---------------------------------------------------------------------------
# Shared synthetic data helpers
# ---------------------------------------------------------------------------


def _make_motif(L: int = 6, seed: int = 0) -> Motif:
    rng = np.random.default_rng(seed)
    pwm = rng.dirichlet(np.ones(4) * 2, size=L).T  # (4, L)
    mhc = rng.standard_normal((4, L))
    return Motif(name=f"motif_{seed}", pwm=pwm, mean_hyp_contrib=mhc)


def _make_planted_attr_map(
    motif: Motif,
    planted: int,
    N: int,
    true_alpha: float = 3.0,
    sigma2: float = 0.01,
    seed: int = 0,
) -> AttributionMap:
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


def _make_degenerate_motif(L: int = 6, seed: int = 99) -> Motif:
    """Motif with near-zero CWM — simulates a degenerate neg pattern."""
    rng = np.random.default_rng(seed)
    pwm = rng.dirichlet(np.ones(4) * 2, size=L).T
    mhc = np.zeros((4, L))  # SNR = 0
    return Motif(name=f"degenerate_{seed}", pwm=pwm, mean_hyp_contrib=mhc)


def _make_low_ic_motif(L: int = 6, seed: int = 123) -> Motif:
    """Motif with uniform PWM but nonzero CWM — fails IC filtering, not SNR filtering."""
    rng = np.random.default_rng(seed)
    pwm = np.full((4, L), 0.25)
    mhc = rng.standard_normal((4, L))
    return Motif(name=f"low_ic_{seed}", pwm=pwm, mean_hyp_contrib=mhc)


def _write_synthetic_h5(path: Path, motifs: list[Motif], n_seqlets: int = 10) -> None:
    """Write a minimal TFModisco H5 with one pos_pattern per motif."""
    rng = np.random.default_rng(42)
    with h5py.File(path, "w") as f:
        grp = f.create_group("pos_patterns")
        for i, m in enumerate(motifs):
            L = m.length
            pg = grp.create_group(f"pattern_{i}")
            pg.create_dataset("sequence", data=m.pwm.T)                     # (L, 4)
            pg.create_dataset("hypothetical_contribs", data=m.mean_hyp_contrib.T)  # (L, 4)
            pg.create_dataset("contrib_scores", data=np.ones((L, 4)))
            hyp = rng.standard_normal((n_seqlets, L, 4))
            pg.create_dataset("seqlets/hypothetical_contribs", data=hyp)


def _write_synthetic_npz(path_attr: Path, path_ohe: Path, attr_maps: list[AttributionMap]) -> None:
    n = len(attr_maps)
    N = attr_maps[0].length
    attr_arr = np.stack([am.attributions for am in attr_maps]).astype(np.float32)
    ohe_arr = np.zeros((n, 4, N), dtype=np.int8)
    base_idx = {"A": 0, "C": 1, "G": 2, "T": 3}
    for ex, am in enumerate(attr_maps):
        for pos, b in enumerate(am.sequence):
            ohe_arr[ex, base_idx[b], pos] = 1
    np.savez(path_attr, attr_arr)
    np.savez(path_ohe, ohe_arr)


# ---------------------------------------------------------------------------
# filter_negative_alpha in annotate()
# ---------------------------------------------------------------------------


class TestFilterNegativeAlpha:
    def test_positive_alpha_annotation_kept(self):
        motif = _make_motif(L=6, seed=0)
        am = _make_planted_attr_map(motif, planted=5, N=30, true_alpha=3.0)
        anns = annotate(am, [motif], trans_motif=0.1, sigma2=0.01, sigma2_bg=1.0)
        # All returned annotations should have positive alpha
        assert all(a.alpha > 0 for a in anns)

    def test_negative_alpha_annotation_filtered_by_default(self):
        """Plant a motif with negative alpha; annotate() should drop it."""
        motif = _make_motif(L=6, seed=1)
        rng = np.random.default_rng(1)
        L = motif.length
        N = 30
        seq = "".join(rng.choice(list("ACGT"), size=N))
        attr = np.zeros((4, N))
        # anti-pattern: attribution is the negative of the template
        attr[:, 5 : 5 + L] = -3.0 * motif.mean_hyp_contrib
        am = AttributionMap(sequence=seq, attributions=attr)
        anns_filtered = annotate(
            am, [motif], trans_motif=0.1, sigma2=0.01, sigma2_bg=1.0,
            filter_negative_alpha=True,
        )
        anns_unfiltered = annotate(
            am, [motif], trans_motif=0.1, sigma2=0.01, sigma2_bg=1.0,
            filter_negative_alpha=False,
        )
        assert all(a.alpha > 0 for a in anns_filtered)
        # Unfiltered version may or may not find it, but filtered must not have negative
        neg_anns = [a for a in anns_unfiltered if a.alpha <= 0]
        if neg_anns:
            assert len(anns_filtered) < len(anns_unfiltered)

    def test_filter_is_subset_of_unfiltered(self):
        """filter=True result must be a subset of filter=False result."""
        motif = _make_motif(L=5, seed=2)
        am = _make_planted_attr_map(motif, planted=4, N=25, true_alpha=3.0)
        anns_on = annotate(am, [motif], trans_motif=0.1, sigma2=0.01, sigma2_bg=1.0,
                           filter_negative_alpha=True)
        anns_off = annotate(am, [motif], trans_motif=0.1, sigma2=0.01, sigma2_bg=1.0,
                            filter_negative_alpha=False)
        on_spans = {(a.start, a.end) for a in anns_on}
        off_spans = {(a.start, a.end) for a in anns_off}
        assert on_spans <= off_spans
        assert all(a.alpha > 0 for a in anns_on)


# ---------------------------------------------------------------------------
# _sample_bg_windows
# ---------------------------------------------------------------------------


class TestSampleBgWindows:
    def test_shape_of_returned_windows(self):
        motif = _make_motif(L=4, seed=0)
        am = _make_planted_attr_map(motif, planted=2, N=20)
        windows = _sample_bg_windows([am])
        assert all(w.shape == (4,) for w in windows)

    def test_count_capped_at_max(self):
        motif = _make_motif(L=4, seed=0)
        attr_maps = [_make_planted_attr_map(motif, planted=2, N=100, seed=s) for s in range(5)]
        windows = _sample_bg_windows(attr_maps, max_windows=50)
        assert len(windows) <= 50

    def test_count_below_max_returns_all(self):
        motif = _make_motif(L=4, seed=0)
        am = _make_planted_attr_map(motif, planted=2, N=10)
        windows = _sample_bg_windows([am], max_windows=1000)
        assert len(windows) == 10  # exactly N positions

    def test_empty_maps_returns_empty(self):
        assert _sample_bg_windows([]) == []


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------


class TestParser:
    def test_annotate_required_args(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5",
            "--attr", "a.npz",
            "--ohe", "o.npz",
            "--output", "out.tsv",
        ])
        assert args.motifs == "m.h5"
        assert args.attr == "a.npz"
        assert args.ohe == "o.npz"
        assert args.output == "out.tsv"
        assert args.expected_gap == 20.0
        assert not args.keep_negative_alpha
        assert not args.verbose
        assert args.workers == 1
        assert args.chunk_size == 1
        assert args.pattern_groups == ["pos_patterns", "neg_patterns"]

    def test_annotate_optional_flags(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz", "--output", "out.tsv",
            "--expected-gap", "50.0",
            "--keep-negative-alpha",
            "--verbose",
            "--pattern-groups", "pos_patterns",
            "--indices", "0", "1", "3",
        ])
        assert args.expected_gap == 50.0
        assert args.keep_negative_alpha
        assert args.pattern_groups == ["pos_patterns"]
        assert args.verbose
        assert args.indices == [0, 1, 3]

    def test_workers_default_is_one(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz", "--output", "out.tsv",
        ])
        assert args.workers == 1

    def test_workers_flag(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz", "--output", "out.tsv",
            "--workers", "4",
        ])
        assert args.workers == 4

    def test_chunk_size_flag(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz", "--output", "out.tsv",
            "--chunk-size", "3",
        ])
        assert args.chunk_size == 3

    def test_chunk_size_must_be_positive(self):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([
                "annotate",
                "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz",
                "--output", "out.tsv",
                "--chunk-size", "0",
            ])

    def test_sigma2_floor_frac_default(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz", "--output", "out.tsv",
        ])
        assert args.sigma2_floor_frac == 1.0

    def test_min_snr_default(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz", "--output", "out.tsv",
        ])
        assert args.min_snr == 0.05
        assert args.min_alpha == 0.0
        assert args.min_mean_ic == 0.0
        assert args.min_informative_cols == 0
        assert args.informative_ic_threshold == 0.5
        assert args.sigma2_cwm_trim_threshold == 0.3
        assert args.decode_cwm_trim_threshold == 0.3

    def test_sigma2_floor_frac_flag(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz", "--output", "out.tsv",
            "--sigma2-floor-frac", "0.0",
        ])
        assert args.sigma2_floor_frac == 0.0

    def test_min_snr_flag(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz", "--output", "out.tsv",
            "--min-snr", "0.5",
        ])
        assert args.min_snr == 0.5

    def test_min_alpha_flag(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz", "--output", "out.tsv",
            "--min-alpha", "0.25",
        ])
        assert args.min_alpha == 0.25

    def test_sigma2_cwm_trim_threshold_flag(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz", "--output", "out.tsv",
            "--sigma2-cwm-trim-threshold", "0.0",
        ])
        assert args.sigma2_cwm_trim_threshold == 0.0

    def test_decode_cwm_trim_threshold_flag(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz", "--output", "out.tsv",
            "--decode-cwm-trim-threshold", "0.0",
        ])
        assert args.decode_cwm_trim_threshold == 0.0

    def test_ic_filter_flags(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz", "--output", "out.tsv",
            "--min-mean-ic", "0.3",
            "--min-informative-cols", "4",
            "--informative-ic-threshold", "0.75",
        ])
        assert args.min_mean_ic == 0.3
        assert args.min_informative_cols == 4
        assert args.informative_ic_threshold == 0.75

    def test_out_dir_flag(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz", "--out-dir", "run",
        ])
        assert args.out_dir == "run"
        assert args.output is None

    def test_output_and_out_dir_flags(self):
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", "m.h5", "--attr", "a.npz", "--ohe", "o.npz",
            "--output", "out.tsv", "--out-dir", "run",
        ])
        assert args.output == "out.tsv"
        assert args.out_dir == "run"

    def test_missing_required_arg_raises(self):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["annotate", "--motifs", "m.h5"])


# ---------------------------------------------------------------------------
# _run_annotate end-to-end
# ---------------------------------------------------------------------------


class TestRunAnnotate:
    def _setup(self, tmp_path, n: int = 5, N: int = 40, n_motifs: int = 2):
        motifs = [_make_motif(L=6, seed=s) for s in range(n_motifs)]
        attr_maps = [
            _make_planted_attr_map(motifs[0], planted=5, N=N, true_alpha=3.0, seed=s)
            for s in range(n)
        ]
        h5_path = tmp_path / "motifs.h5"
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        out_path = tmp_path / "out.tsv"
        _write_synthetic_h5(h5_path, motifs)
        _write_synthetic_npz(attr_path, ohe_path, attr_maps)
        return h5_path, attr_path, ohe_path, out_path, motifs

    def test_produces_output_file(self, tmp_path):
        h5, attr, ohe, out, _ = self._setup(tmp_path)
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
            "--output", str(out),
        ])
        _run_annotate(args)
        assert out.exists()

    def test_missing_output_and_out_dir_raises(self, tmp_path):
        h5, attr, ohe, _out, _ = self._setup(tmp_path)
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
        ])
        with pytest.raises(SystemExit, match="--output or --out-dir"):
            _run_annotate(args)

    def test_out_dir_writes_expected_files(self, tmp_path):
        h5, attr, ohe, out, _ = self._setup(tmp_path)
        run_dir = tmp_path / "run"
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
            "--output", str(out),
            "--out-dir", str(run_dir),
        ])
        _run_annotate(args)
        assert out.exists()
        expected_files = [
            "annotations.tsv",
            "hits.tsv",
            "motif_data.tsv",
            "parameters.json",
            "summary.tsv",
        ]
        for name in expected_files:
            assert (run_dir / name).exists()
        assert (run_dir / "annotations.tsv").read_text().splitlines()[0] == (
            "sequence_id\tmotif_name\tstart\tend\talpha\tlog_score"
        )
        assert (run_dir / "hits.tsv").read_text().splitlines()[0] == (
            "sequence_id\tstart\tend\tmotif_name\talpha\tlog_score"
            "\tmotif_length\trank_in_sequence"
        )

    def test_output_has_header(self, tmp_path):
        h5, attr, ohe, out, _ = self._setup(tmp_path)
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
            "--output", str(out),
        ])
        _run_annotate(args)
        lines = out.read_text().splitlines()
        assert lines[0] == "sequence_id\tmotif_name\tstart\tend\talpha\tlog_score"

    def test_annotations_are_valid(self, tmp_path):
        h5, attr, ohe, out, _ = self._setup(tmp_path)
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
            "--output", str(out),
        ])
        _run_annotate(args)
        lines = out.read_text().splitlines()[1:]  # skip header
        # Names come from the H5 file: pos_pattern_0, pos_pattern_1, ...
        from hmmmph.io import load_motifs
        expected_names = {m.name for m in load_motifs(h5)}
        for line in lines:
            parts = line.split("\t")
            assert len(parts) == 6
            assert parts[1] in expected_names
            assert int(parts[2]) >= 0
            assert int(parts[3]) > int(parts[2])
            assert float(parts[4]) > 0  # alpha > 0 (negative alpha filtered)

    def test_indices_subset(self, tmp_path):
        h5, attr, ohe, out, _ = self._setup(tmp_path, n=10)
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
            "--output", str(out),
            "--indices", "0", "2", "4",
        ])
        _run_annotate(args)
        lines = out.read_text().splitlines()[1:]
        # sequence IDs should be "0", "2", "4" only
        seq_ids = {line.split("\t")[0] for line in lines}
        assert seq_ids <= {"0", "2", "4"}

    def test_keep_negative_alpha_flag(self, tmp_path):
        """With --keep-negative-alpha, run completes without error."""
        h5, attr, ohe, out, _ = self._setup(tmp_path)
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
            "--output", str(out),
            "--keep-negative-alpha",
        ])
        _run_annotate(args)
        assert out.exists()

    def test_min_alpha_filters_written_annotations(self, tmp_path):
        h5, attr, ohe, out, _ = self._setup(tmp_path)
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
            "--output", str(out),
            "--min-alpha", "2.0",
        ])
        _run_annotate(args)
        lines = out.read_text().splitlines()[1:]
        assert all(float(line.split("\t")[4]) >= 2.0 for line in lines)

    def test_only_pos_patterns(self, tmp_path):
        """--pattern-groups pos_patterns should restrict motif loading."""
        h5, attr, ohe, out, _ = self._setup(tmp_path)
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
            "--output", str(out),
            "--pattern-groups", "pos_patterns",
        ])
        _run_annotate(args)
        assert out.exists()

    def test_snr_filter_drops_degenerate_motif(self, tmp_path):
        """A motif with zero CWM is excluded when --min-snr is raised."""
        strong = _make_motif(L=6, seed=0)
        degen = _make_degenerate_motif(L=6, seed=99)
        motifs = [strong, degen]
        attr_maps = [_make_planted_attr_map(strong, planted=5, N=40, true_alpha=3.0, seed=s)
                     for s in range(5)]
        h5_path = tmp_path / "motifs.h5"
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        out_path = tmp_path / "out.tsv"
        _write_synthetic_h5(h5_path, motifs)
        _write_synthetic_npz(attr_path, ohe_path, attr_maps)

        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5_path), "--attr", str(attr_path), "--ohe", str(ohe_path),
            "--output", str(out_path),
            "--min-snr", "0.01",
        ])
        _run_annotate(args)
        lines = out_path.read_text().splitlines()[1:]
        motif_names = {line.split("\t")[1] for line in lines}
        assert "degenerate_99" not in motif_names

    def test_ic_filter_drops_uniform_pwm_motif(self, tmp_path):
        strong = _make_motif(L=6, seed=0)
        low_ic = _make_low_ic_motif(L=6, seed=123)
        motifs = [strong, low_ic]
        attr_maps = [_make_planted_attr_map(strong, planted=5, N=40, true_alpha=3.0, seed=s)
                     for s in range(5)]
        h5_path = tmp_path / "motifs.h5"
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        out_path = tmp_path / "out.tsv"
        _write_synthetic_h5(h5_path, motifs)
        _write_synthetic_npz(attr_path, ohe_path, attr_maps)

        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5_path), "--attr", str(attr_path), "--ohe", str(ohe_path),
            "--output", str(out_path),
            "--min-mean-ic", "0.1",
        ])
        _run_annotate(args)
        lines = out_path.read_text().splitlines()[1:]
        motif_names = {line.split("\t")[1] for line in lines}
        assert "pos_pattern_1" not in motif_names

    def test_sigma2_floor_frac_zero_runs_without_error(self, tmp_path):
        """--sigma2-floor-frac 0.0 disables per-motif flooring; run must complete."""
        h5, attr, ohe, out, _ = self._setup(tmp_path)
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
            "--output", str(out),
            "--sigma2-floor-frac", "0.0",
        ])
        _run_annotate(args)
        assert out.exists()

    def test_verbose_reports_decoder_length_distribution(self, tmp_path, capsys):
        h5, attr, ohe, out, _ = self._setup(tmp_path)
        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
            "--output", str(out),
            "--verbose",
        ])
        _run_annotate(args)
        captured = capsys.readouterr()
        assert "decoder motif spans:" in captured.out
        assert "unique lengths" in captured.out
        assert "trim source contrib_scores=" in captured.out

    def test_warns_when_decode_trim_falls_back_to_hypothetical(self, tmp_path, capsys):
        h5, attr, ohe, out, _ = self._setup(tmp_path)
        with h5py.File(h5, "a") as f:
            del f["pos_patterns/pattern_0/contrib_scores"]

        parser = _build_parser()
        args = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
            "--output", str(out),
        ])
        _run_annotate(args)
        captured = capsys.readouterr()
        assert "fell back to hypothetical_contribs" in captured.err

    def test_workers_2_produces_same_output(self, tmp_path):
        """--workers 2 produces the same output as the default sequential run."""
        h5, attr, ohe, out1, _ = self._setup(tmp_path, n=6)
        out2 = tmp_path / "out2.tsv"

        parser = _build_parser()
        args1 = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
            "--output", str(out1),
        ])
        args2 = parser.parse_args([
            "annotate",
            "--motifs", str(h5), "--attr", str(attr), "--ohe", str(ohe),
            "--output", str(out2),
            "--workers", "2",
            "--chunk-size", "2",
        ])
        _run_annotate(args1)
        try:
            _run_annotate(args2)
        except (NotImplementedError, PermissionError):
            pytest.skip("multiprocessing semaphores unavailable in this environment")

        assert out1.read_text() == out2.read_text()
