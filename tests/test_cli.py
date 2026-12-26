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


def _make_motif(L: int = 6, seed: int = 0, name: str | None = None) -> Motif:
    rng = np.random.default_rng(seed)
    pwm = rng.dirichlet(np.ones(4) * 0.25, size=L).T  # (4, L), realistic ~1.3-bit IC
    mhc = rng.standard_normal((4, L))
    return Motif(name=name or f"motif_{seed}", pwm=pwm, mean_hyp_contrib=mhc)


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
            pg.create_dataset("sequence", data=m.pwm.T)  # (L, 4)
            pg.create_dataset("hypothetical_contribs", data=m.mean_hyp_contrib.T)  # (L, 4)
            pg.create_dataset("contrib_scores", data=m.cwm_contrib.T)
            hyp = m.mean_hyp_contrib.T[None, :, :] + rng.standard_normal((n_seqlets, L, 4)) * 0.25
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
            am,
            [motif],
            trans_motif=0.1,
            sigma2=0.01,
            sigma2_bg=1.0,
            filter_negative_alpha=True,
        )
        anns_unfiltered = annotate(
            am,
            [motif],
            trans_motif=0.1,
            sigma2=0.01,
            sigma2_bg=1.0,
            filter_negative_alpha=False,
        )
        assert all(a.alpha > 0 for a in anns_filtered)
        # Unfiltered version may or may not find it, but filtered must not have negative
        neg_anns = [a for a in anns_unfiltered if a.alpha <= 0]
        if neg_anns:
            assert len(anns_filtered) < len(anns_unfiltered)

    def test_filter_enforced_inside_dp_recovers_positive_hits(self):
        """filter_negative_alpha=True prevents negative hits from shadowing positive ones."""
        motif = _make_motif(L=5, seed=2)
        am = _make_planted_attr_map(motif, planted=4, N=25, true_alpha=3.0)
        anns_on = annotate(
            am, [motif], trans_motif=0.1, sigma2=0.01, sigma2_bg=1.0, filter_negative_alpha=True
        )
        anns_off = annotate(
            am, [motif], trans_motif=0.1, sigma2=0.01, sigma2_bg=1.0, filter_negative_alpha=False
        )
        assert all(a.alpha > 0 for a in anns_on)
        assert any(a.start == 4 and a.end == 9 for a in anns_on)
        # Unfiltered may include negative-alpha calls that were disallowed inside DP
        assert len(anns_off) >= 1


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
            ]
        )
        assert args.motifs == "m.h5"
        assert args.attr == "a.npz"
        assert args.ohe == "o.npz"
        assert args.output == "out.tsv"
        assert args.expected_gap == 20.0
        assert not args.keep_negative_alpha
        assert not args.verbose
        assert args.workers == 1
        assert args.chunk_size is None
        assert args.pattern_groups == ["pos_patterns", "neg_patterns"]

    def test_annotate_optional_flags(self):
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
                "--expected-gap",
                "50.0",
                "--keep-negative-alpha",
                "--verbose",
                "--pattern-groups",
                "pos_patterns",
                "--indices",
                "0",
                "1",
                "3",
            ]
        )
        assert args.expected_gap == 50.0
        assert args.keep_negative_alpha
        assert args.pattern_groups == ["pos_patterns"]
        assert args.verbose
        assert args.indices == [0, 1, 3]

    def test_workers_default_is_one(self):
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
            ]
        )
        assert args.workers == 1

    def test_workers_flag(self):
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
                "--workers",
                "4",
            ]
        )
        assert args.workers == 4

    def test_chunk_size_flag(self):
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
                "--chunk-size",
                "3",
            ]
        )
        assert args.chunk_size == 3

    def test_chunk_size_must_be_positive(self):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(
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
                    "--chunk-size",
                    "0",
                ]
            )

    def test_sigma2_floor_frac_default(self):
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
            ]
        )
        assert args.sigma2_floor_frac == 1.0

    def test_min_snr_default(self):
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
            ]
        )
        assert args.revcomp is True
        assert args.emission_model == "gaussian_bayes"
        assert args.attr_mode == "projected"
        assert args.background_model == "two_state"
        assert args.prior_mode == "seqlet"
        assert args.seqlet_exponent == 1.0
        assert args.alpha_prior == "seqlet"
        assert args.decode_mode == "posterior"
        assert args.posterior_mode == "segment"
        assert args.posterior_threshold == 0.5
        assert args.active_bg_quantile == 85.0
        assert args.active_bg_floor_frac == 0.25
        assert args.seq_weight == 0.4
        assert args.seq_weight_cap_len == 10.0
        assert args.length_neutral_transitions is True
        assert args.pwm_pseudocount == 1.0
        assert args.uniform_bg_freqs is False
        assert args.min_snr == 0.05
        assert args.min_alpha == 0.0
        assert args.min_mean_ic == 0.4
        assert args.min_seqlet_cosine == 0.4
        assert args.min_informative_cols == 0
        assert args.informative_ic_threshold == 0.5
        assert args.sigma2_cwm_trim_threshold is None
        assert args.decode_cwm_trim_threshold == 0.3

    def test_phase1_cli_flags(self):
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
                "--no-revcomp",
                "--seq-weight",
                "0.25",
                "--pwm-pseudocount",
                "2.5",
                "--uniform-bg-freqs",
            ]
        )
        assert args.revcomp is False
        assert args.seq_weight == 0.25
        assert args.pwm_pseudocount == 2.5
        assert args.uniform_bg_freqs is True

    def test_v02_cli_flags(self):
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
                "--seqlet-exponent",
                "0.5",
                "--alpha-prior",
                "half_normal",
                "--decode-mode",
                "viterbi",
                "--posterior-mode",
                "occupancy",
                "--posterior-threshold",
                "0.4",
            ]
        )
        assert args.seqlet_exponent == 0.5
        assert args.alpha_prior == "half_normal"
        assert args.decode_mode == "viterbi"
        assert args.posterior_mode == "occupancy"
        assert args.posterior_threshold == 0.4

    def test_sigma2_floor_frac_flag(self):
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
                "--sigma2-floor-frac",
                "0.0",
            ]
        )
        assert args.sigma2_floor_frac == 0.0

    def test_min_snr_flag(self):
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
                "--min-snr",
                "0.5",
            ]
        )
        assert args.min_snr == 0.5

    def test_min_alpha_flag(self):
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
                "--min-alpha",
                "0.25",
            ]
        )
        assert args.min_alpha == 0.25

    def test_sigma2_cwm_trim_threshold_flag(self):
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
                "--sigma2-cwm-trim-threshold",
                "0.0",
            ]
        )
        assert args.sigma2_cwm_trim_threshold == 0.0

    def test_decode_cwm_trim_threshold_flag(self):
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
                "--decode-cwm-trim-threshold",
                "0.0",
            ]
        )
        assert args.decode_cwm_trim_threshold == 0.0

    def test_ic_filter_flags(self):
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
                "--min-mean-ic",
                "0.3",
                "--min-informative-cols",
                "4",
                "--informative-ic-threshold",
                "0.75",
            ]
        )
        assert args.min_mean_ic == 0.3
        assert args.min_informative_cols == 4
        assert args.informative_ic_threshold == 0.75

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
            ]
        )
        _run_annotate(args)
        assert out.exists()

    def test_output_has_header(self, tmp_path):
        h5, attr, ohe, out, _ = self._setup(tmp_path)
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
            ]
        )
        _run_annotate(args)
        lines = out.read_text().splitlines()
        assert (
            lines[0] == "sequence_id\tmotif_name\tstrand\tstart\tend\talpha\tlog_score"
            "\tposterior_prob\tmotif_occupancy"
        )

        out_vit = tmp_path / "out_vit.tsv"
        args_vit = parser.parse_args(
            [
                "annotate",
                "--motifs",
                str(h5),
                "--attr",
                str(attr),
                "--ohe",
                str(ohe),
                "--output",
                str(out_vit),
                "--decode-mode",
                "viterbi",
            ]
        )
        _run_annotate(args_vit)
        assert (
            out_vit.read_text().splitlines()[0]
            == "sequence_id\tmotif_name\tstrand\tstart\tend\talpha\tlog_score"
        )

    def test_annotations_are_valid(self, tmp_path):
        h5, attr, ohe, out, _ = self._setup(tmp_path)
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
            ]
        )
        _run_annotate(args)
        lines = out.read_text().splitlines()[1:]  # skip header
        # Names come from the H5 file: pos_pattern_0, pos_pattern_1, ...
        from hmmmph.io import load_motifs

        expected_names = {m.name for m in load_motifs(h5)}
        for line in lines:
            parts = line.split("\t")
            assert len(parts) == 9
            assert parts[1] in expected_names
            assert parts[2] in ("+", "-")
            assert int(parts[3]) >= 0
            assert int(parts[4]) > int(parts[3])
            assert float(parts[5]) > 0  # alpha > 0 (negative alpha filtered)
            p_hit = float(parts[7])
            p_occ = float(parts[8])
            assert 0.5 <= p_hit <= p_occ + 1e-6 <= 1.0 + 1e-6

    def test_indices_subset(self, tmp_path):
        h5, attr, ohe, out, _ = self._setup(tmp_path, n=10)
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
                "--indices",
                "0",
                "2",
                "4",
            ]
        )
        _run_annotate(args)
        lines = out.read_text().splitlines()[1:]
        # sequence IDs should be "0", "2", "4" only
        seq_ids = {line.split("\t")[0] for line in lines}
        assert seq_ids <= {"0", "2", "4"}

    def test_keep_negative_alpha_flag(self, tmp_path):
        """With --keep-negative-alpha, run completes without error."""
        h5, attr, ohe, out, _ = self._setup(tmp_path)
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
                "--keep-negative-alpha",
            ]
        )
        _run_annotate(args)
        assert out.exists()

    def test_min_alpha_filters_written_annotations(self, tmp_path):
        h5, attr, ohe, out, _ = self._setup(tmp_path)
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
                "--min-alpha",
                "2.0",
            ]
        )
        _run_annotate(args)
        lines = out.read_text().splitlines()[1:]
        assert all(float(line.split("\t")[5]) >= 2.0 for line in lines)

    def test_only_pos_patterns(self, tmp_path):
        """--pattern-groups pos_patterns should restrict motif loading."""
        h5, attr, ohe, out, _ = self._setup(tmp_path)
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
                "--pattern-groups",
                "pos_patterns",
            ]
        )
        _run_annotate(args)
        assert out.exists()

    def test_snr_filter_drops_degenerate_motif(self, tmp_path):
        """A motif with zero CWM is excluded when --min-snr is raised."""
        strong = _make_motif(L=6, seed=0)
        degen = _make_degenerate_motif(L=6, seed=99)
        motifs = [strong, degen]
        attr_maps = [
            _make_planted_attr_map(strong, planted=5, N=40, true_alpha=3.0, seed=s)
            for s in range(5)
        ]
        h5_path = tmp_path / "motifs.h5"
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        out_path = tmp_path / "out.tsv"
        _write_synthetic_h5(h5_path, motifs)
        _write_synthetic_npz(attr_path, ohe_path, attr_maps)

        parser = _build_parser()
        args = parser.parse_args(
            [
                "annotate",
                "--motifs",
                str(h5_path),
                "--attr",
                str(attr_path),
                "--ohe",
                str(ohe_path),
                "--output",
                str(out_path),
                "--min-snr",
                "0.01",
            ]
        )
        _run_annotate(args)
        lines = out_path.read_text().splitlines()[1:]
        motif_names = {line.split("\t")[1] for line in lines}
        assert "degenerate_99" not in motif_names

    def test_ic_filter_drops_uniform_pwm_motif(self, tmp_path):
        strong = _make_motif(L=6, seed=0)
        low_ic = _make_low_ic_motif(L=6, seed=123)
        motifs = [strong, low_ic]
        attr_maps = [
            _make_planted_attr_map(strong, planted=5, N=40, true_alpha=3.0, seed=s)
            for s in range(5)
        ]
        h5_path = tmp_path / "motifs.h5"
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        out_path = tmp_path / "out.tsv"
        _write_synthetic_h5(h5_path, motifs)
        _write_synthetic_npz(attr_path, ohe_path, attr_maps)

        parser = _build_parser()
        args = parser.parse_args(
            [
                "annotate",
                "--motifs",
                str(h5_path),
                "--attr",
                str(attr_path),
                "--ohe",
                str(ohe_path),
                "--output",
                str(out_path),
                "--min-mean-ic",
                "0.1",
            ]
        )
        _run_annotate(args)
        lines = out_path.read_text().splitlines()[1:]
        motif_names = {line.split("\t")[1] for line in lines}
        assert "pos_pattern_1" not in motif_names

    def test_sigma2_floor_frac_zero_runs_without_error(self, tmp_path):
        """--sigma2-floor-frac 0.0 disables per-motif flooring; run must complete."""
        h5, attr, ohe, out, _ = self._setup(tmp_path)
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
                "--sigma2-floor-frac",
                "0.0",
            ]
        )
        _run_annotate(args)
        assert out.exists()

    def test_verbose_reports_decoder_length_distribution(self, tmp_path, capsys):
        h5, attr, ohe, out, _ = self._setup(tmp_path)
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
                "--verbose",
            ]
        )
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
            ]
        )
        _run_annotate(args)
        captured = capsys.readouterr()
        assert "fell back to hypothetical_contribs" in captured.err

    def test_workers_2_produces_same_output(self, tmp_path):
        """--workers 2 produces the same output as the default sequential run."""
        h5, attr, ohe, out1, _ = self._setup(tmp_path, n=6)
        out2 = tmp_path / "out2.tsv"

        parser = _build_parser()
        args1 = parser.parse_args(
            [
                "annotate",
                "--motifs",
                str(h5),
                "--attr",
                str(attr),
                "--ohe",
                str(ohe),
                "--output",
                str(out1),
            ]
        )
        args2 = parser.parse_args(
            [
                "annotate",
                "--motifs",
                str(h5),
                "--attr",
                str(attr),
                "--ohe",
                str(ohe),
                "--output",
                str(out2),
                "--workers",
                "2",
                "--chunk-size",
                "2",
            ]
        )
        _run_annotate(args1)
        try:
            _run_annotate(args2)
        except (NotImplementedError, PermissionError):
            pytest.skip("multiprocessing semaphores unavailable in this environment")

        assert out1.read_text() == out2.read_text()

    def test_revcomp_cli_recovers_minus_strand_motif(self, tmp_path):
        """Default --revcomp recovers a reverse-complement planted motif on '-' strand."""
        motif = _make_motif(L=6, seed=17)
        rc_motif = motif.reverse_complement()
        planted = 12
        attr_maps = [
            _make_planted_attr_map(rc_motif, planted=planted, N=40, true_alpha=4.0, seed=s)
            for s in range(3)
        ]
        h5_path = tmp_path / "motifs.h5"
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        out_rc = tmp_path / "out_rc.tsv"
        out_fwd = tmp_path / "out_fwd.tsv"
        _write_synthetic_h5(h5_path, [motif])
        _write_synthetic_npz(attr_path, ohe_path, attr_maps)

        parser = _build_parser()
        _run_annotate(
            parser.parse_args(
                [
                    "annotate",
                    "--motifs",
                    str(h5_path),
                    "--attr",
                    str(attr_path),
                    "--ohe",
                    str(ohe_path),
                    "--output",
                    str(out_rc),
                ]
            )
        )
        _run_annotate(
            parser.parse_args(
                [
                    "annotate",
                    "--motifs",
                    str(h5_path),
                    "--attr",
                    str(attr_path),
                    "--ohe",
                    str(ohe_path),
                    "--output",
                    str(out_fwd),
                    "--no-revcomp",
                ]
            )
        )
        rc_rows = [line.split("\t") for line in out_rc.read_text().splitlines()[1:]]
        fwd_rows = [line.split("\t") for line in out_fwd.read_text().splitlines()[1:]]
        assert any(r[2] == "-" and int(r[3]) == planted for r in rc_rows)
        assert not any(r[2] == "-" for r in fwd_rows)

    def test_trim_before_filter_preserves_short_padded_motif(self, tmp_path):
        """A short 3 bp core motif padded to 30 bp must survive IC/SNR filters after trimming."""
        L_pad = 30
        core_start, core_end = 13, 16
        pwm = np.full((4, L_pad), 0.25)
        pwm[:, core_start:core_end] = 0.01
        pwm[0, 13] = 0.97  # A
        pwm[1, 14] = 0.97  # C
        pwm[2, 15] = 0.97  # G
        mhc = np.zeros((4, L_pad))
        mhc[0, 13] = 2.0
        mhc[1, 14] = 2.0
        mhc[2, 15] = 2.0
        contrib = np.zeros((L_pad, 4))
        contrib[core_start:core_end, :] = np.abs(mhc[:, core_start:core_end]).T

        rng = np.random.default_rng(7)
        h5_path = tmp_path / "short.h5"
        with h5py.File(h5_path, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=pwm.T)
            pg.create_dataset("hypothetical_contribs", data=mhc.T)
            pg.create_dataset("contrib_scores", data=contrib)
            # Tight noise on core, noisy flanks
            hyp = rng.standard_normal((15, L_pad, 4)) * 0.2
            hyp[:, core_start:core_end, :] = mhc[:, core_start:core_end].T + (
                rng.standard_normal((15, 3, 4)) * 0.1
            )
            pg.create_dataset("seqlets/hypothetical_contribs", data=hyp)

        core_motif = Motif(
            name="core",
            pwm=pwm[:, core_start:core_end],
            mean_hyp_contrib=mhc[:, core_start:core_end],
        )
        attr_maps = [
            _make_planted_attr_map(core_motif, planted=10, N=30, true_alpha=2.0, seed=s)
            for s in range(3)
        ]
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        out_path = tmp_path / "out.tsv"
        _write_synthetic_npz(attr_path, ohe_path, attr_maps)

        # Untrimmed mean IC is ~0.18 bits, trimmed core mean IC is ~1.8 bits.
        # Requiring min-mean-ic=1.0 only passes when filtering runs AFTER trimming.
        parser = _build_parser()
        _run_annotate(
            parser.parse_args(
                [
                    "annotate",
                    "--motifs",
                    str(h5_path),
                    "--attr",
                    str(attr_path),
                    "--ohe",
                    str(ohe_path),
                    "--output",
                    str(out_path),
                    "--min-mean-ic",
                    "1.0",
                    "--min-snr",
                    "0.2",
                ]
            )
        )
        rows = [line.split("\t") for line in out_path.read_text().splitlines()[1:]]
        assert any(int(r[3]) == 10 and int(r[4]) == 13 for r in rows)

    def test_crop_width_and_max_sequences(self, tmp_path):
        """--crop-width and --max-sequences crop sequences and cap leading examples."""
        motif = _make_motif(L=6, seed=21)
        attr_maps = [
            _make_planted_attr_map(motif, planted=25, N=60, true_alpha=3.0, seed=s)
            for s in range(5)
        ]
        h5 = tmp_path / "motifs.h5"
        attr = tmp_path / "attr.npz"
        ohe = tmp_path / "ohe.npz"
        out = tmp_path / "out.tsv"
        _write_synthetic_h5(h5, [motif])
        _write_synthetic_npz(attr, ohe, attr_maps)

        parser = _build_parser()
        _run_annotate(
            parser.parse_args(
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
                    "--max-sequences",
                    "2",
                    "--crop-width",
                    "30",
                    "--decode-cwm-trim-threshold",
                    "0.0",
                ]
            )
        )
        rows = [line.split("\t") for line in out.read_text().splitlines()[1:]]
        assert rows
        # Crop of width 30 from N=60 has offset 15, so planted=25 maps to start=10
        assert all(int(r[0]) in (0, 1) for r in rows)
        assert any(int(r[3]) == 10 for r in rows)

    def test_diffuse_pattern_cli_flags_and_coherence_filter(self, tmp_path):
        """Diffuse-pattern flags parse cleanly and --min-seqlet-cosine drops incoherent motifs."""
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
                "--no-length-neutral-transitions",
                "--seq-weight-cap-len",
                "0",
                "--min-seqlet-cosine",
                "0.5",
            ]
        )
        assert args.length_neutral_transitions is False
        assert args.seq_weight_cap_len == 0.0
        assert args.min_seqlet_cosine == 0.5

        # Create one coherent motif and one incoherent motif (high IC, but random seqlet windows)
        coherent = _make_motif(L=6, seed=31, name="pos_pattern_0")
        incoherent = _make_motif(L=6, seed=32, name="pos_pattern_1")
        h5_path = tmp_path / "motifs.h5"
        rng = np.random.default_rng(123)
        with h5py.File(h5_path, "w") as f:
            grp = f.create_group("pos_patterns")
            for idx, m in enumerate((coherent, incoherent)):
                pg = grp.create_group(f"pattern_{idx}")
                pg.create_dataset("sequence", data=m.pwm.T)
                pg.create_dataset("hypothetical_contribs", data=m.mean_hyp_contrib.T)
                pg.create_dataset("contrib_scores", data=m.cwm_contrib.T)
                sg = pg.create_group("seqlets")
                if idx == 0:
                    wins = np.stack(
                        [m.mean_hyp_contrib.T + rng.normal(0, 0.05, (6, 4)) for _ in range(20)]
                    )
                else:
                    # Pure random noise windows -> median cosine ~0.0
                    wins = rng.normal(0, 1.0, (20, 6, 4))
                sg.create_dataset("hypothetical_contribs", data=wins)

        attr_maps = [
            _make_planted_attr_map(coherent, planted=8, N=40, true_alpha=3.0, seed=s)
            for s in range(5)
        ]
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        out_path = tmp_path / "out.tsv"
        _write_synthetic_npz(attr_path, ohe_path, attr_maps)

        _run_annotate(
            parser.parse_args(
                [
                    "annotate",
                    "--motifs",
                    str(h5_path),
                    "--attr",
                    str(attr_path),
                    "--ohe",
                    str(ohe_path),
                    "--output",
                    str(out_path),
                    "--min-seqlet-cosine",
                    "0.4",
                    "--min-snr",
                    "0.0",
                ]
            )
        )
        rows = [line.split("\t") for line in out_path.read_text().splitlines()[1:]]
        called = {r[1] for r in rows}
        assert "pos_pattern_0" in called
        assert "pos_pattern_1" not in called

    def test_genomic_export_and_deduplication_regions_npz(self, tmp_path):
        """Overlapping peaks containing the same planted locus deduplicate cleanly."""
        import gzip

        rng = np.random.default_rng(7)
        L, N_full, crop_w = 6, 120, 100  # crop_offset = 10
        pwm = np.full((4, L), 0.01)
        for j, b in enumerate([0, 2, 1, 3, 0, 2]):
            pwm[b, j] = 0.97
        cwm = pwm * 2.5
        motif = Motif(name="pos_pattern_0", pwm=pwm, mean_hyp_contrib=cwm, contrib_scores=cwm)

        h5_path = tmp_path / "m.h5"
        with h5py.File(h5_path, "w") as f:
            pg = f.create_group("pos_patterns").create_group("pattern_0")
            pg.create_dataset("sequence", data=motif.pwm.T)
            pg.create_dataset("hypothetical_contribs", data=motif.mean_hyp_contrib.T)
            pg.create_dataset("contrib_scores", data=cwm.T)
            wins = np.stack([cwm.T + rng.normal(0, 0.05, (L, 4)) for _ in range(20)])
            pg.create_group("seqlets").create_dataset("hypothetical_contribs", data=wins)

        # Build two overlapping 60 bp windows shifted by 5 bp so the same genomic
        # motif at chr1:1025-1031 falls at full pos 25 (crop pos 15) in peak 0
        # and full pos 20 (crop pos 10) in peak 1.
        m0 = _make_planted_attr_map(motif, planted=25, N=N_full, true_alpha=3.0, seed=1)
        m1 = _make_planted_attr_map(motif, planted=20, N=N_full, true_alpha=3.0, seed=2)
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        _write_synthetic_npz(attr_path, ohe_path, [m0, m1])

        regions_npz = tmp_path / "regions.npz"
        np.savez(
            regions_npz,
            chr=np.array(["chr1", "chr1"]),
            start=np.array([1000, 1005]),
            peak_id=np.array([0, 1]),
            peak_name=np.array(["pk0", "pk1"]),
        )

        out_tsv = tmp_path / "ann.tsv"
        out_gen = tmp_path / "hits_unique.tsv.gz"
        out_bed = tmp_path / "hits_unique.bed.gz"
        out_raw = tmp_path / "hits_all.tsv"

        parser = _build_parser()
        common = [
            "annotate",
            "--motifs",
            str(h5_path),
            "--attr",
            str(attr_path),
            "--ohe",
            str(ohe_path),
            "--crop-width",
            str(crop_w),
            "--regions-npz",
            str(regions_npz),
            "--output",
            str(out_tsv),
        ]
        _run_annotate(
            parser.parse_args(
                common + ["--output-genomic", str(out_gen), "--output-bed", str(out_bed)]
            )
        )
        _run_annotate(
            parser.parse_args(common + ["--output-genomic", str(out_raw), "--deduplicate", "none"])
        )

        with gzip.open(out_gen, "rt") as fh:
            dedup_rows = [line.split("\t") for line in fh.read().splitlines()[1:]]
        raw_rows = [line.split("\t") for line in out_raw.read_text().splitlines()[1:]]
        with gzip.open(out_bed, "rt") as fh:
            bed_rows = [line.split("\t") for line in fh.read().splitlines()]

        assert len(raw_rows) == 2
        assert len(dedup_rows) == 1
        assert len(bed_rows) == 1
        assert (dedup_rows[0][0], int(dedup_rows[0][1]), int(dedup_rows[0][2])) == (
            "chr1",
            1025,
            1031,
        )
        assert bed_rows[0][:4] == ["chr1", "1025", "1031", "pos_pattern_0"]

    def test_genomic_export_requires_regions(self, tmp_path):
        h5, attr, ohe, out, _ = self._setup(tmp_path)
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
                "--output-bed",
                str(tmp_path / "hits.bed"),
            ]
        )
        with pytest.raises(ValueError, match="--regions-npz or --regions-bed"):
            _run_annotate(args)

    def test_annotate_from_contrib_bigwig_matches_npz_projected(self, tmp_path):
        from figwig import write_bigwig

        rng = np.random.default_rng(11)
        L = 6
        pwm = np.full((4, L), 0.01)
        for j, b in enumerate([0, 2, 1, 3, 0, 2]):
            pwm[b, j] = 0.97
        cwm = pwm * 2.5
        motif = Motif(name="pos_pattern_0", pwm=pwm, mean_hyp_contrib=cwm, contrib_scores=cwm)
        h5_path = tmp_path / "motifs.h5"
        with h5py.File(h5_path, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=motif.pwm.T)
            pg.create_dataset("hypothetical_contribs", data=cwm.T)
            pg.create_dataset("contrib_scores", data=cwm.T)
            wins = np.stack([cwm.T + rng.normal(0, 0.05, (L, 4)) for _ in range(20)])
            pg.create_group("seqlets").create_dataset("hypothetical_contribs", data=wins)

        # Build 2 non-overlapping 80 bp regions on a 300 bp synthetic chromosome
        N_full = 80
        crop_w = 60
        m0 = _make_planted_attr_map(motif, planted=30, N=N_full, true_alpha=3.0, seed=101)
        m1 = _make_planted_attr_map(motif, planted=40, N=N_full, true_alpha=2.5, seed=102)

        chrom_len = 300
        chrom_chars = list("A" * chrom_len)
        track = np.zeros(chrom_len, dtype=np.float32)
        base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
        starts = [20, 160]
        for st, amap in zip(starts, (m0, m1)):
            for j, ch in enumerate(amap.sequence):
                chrom_chars[st + j] = ch
                track[st + j] = float(amap.attributions[base_map[ch], j])

        fa_path = tmp_path / "genome.fa"
        fa_path.write_text(f">chr1\n{''.join(chrom_chars)}\n")
        bw_path = tmp_path / "contrib.bigWig"
        write_bigwig(bw_path, {"chr1": chrom_len}, ["chr1"], [0], track[None, :], n_jobs=1)

        bed_path = tmp_path / "regions.bed"
        bed_path.write_text(f"chr1\t20\t{20 + N_full}\tpk0\nchr1\t160\t{160 + N_full}\tpk1\n")

        attr_npz = tmp_path / "attr.npz"
        ohe_npz = tmp_path / "ohe.npz"
        _write_synthetic_npz(attr_npz, ohe_npz, [m0, m1])

        out_npz = tmp_path / "hits_npz.tsv"
        out_bw = tmp_path / "hits_bw.tsv"
        out_gen = tmp_path / "hits_bw_genomic.tsv"
        out_bed = tmp_path / "hits_bw.bed"

        parser = _build_parser()
        _run_annotate(
            parser.parse_args(
                [
                    "annotate",
                    "--motifs",
                    str(h5_path),
                    "--attr",
                    str(attr_npz),
                    "--ohe",
                    str(ohe_npz),
                    "--crop-width",
                    str(crop_w),
                    "--attr-mode",
                    "projected",
                    "--output",
                    str(out_npz),
                ]
            )
        )
        _run_annotate(
            parser.parse_args(
                [
                    "annotate",
                    "--motifs",
                    str(h5_path),
                    "--attr-bw",
                    str(bw_path),
                    "--fasta",
                    str(fa_path),
                    "--regions-bed",
                    str(bed_path),
                    "--crop-width",
                    str(crop_w),
                    "--output",
                    str(out_bw),
                    "--output-genomic",
                    str(out_gen),
                    "--output-bed",
                    str(out_bed),
                ]
            )
        )

        # Peak-local annotations must match identically between NPZ projected and BigWig
        npz_lines = out_npz.read_text().splitlines()
        bw_lines = out_bw.read_text().splitlines()
        assert len(bw_lines) >= 3  # header + >=2 planted hits
        assert bw_lines == npz_lines

        # Genomic output uses inferred crop_offset = (80 - 60) // 2 = 10
        gen_rows = [line.split("\t") for line in out_gen.read_text().splitlines()[1:]]
        assert any(r[0] == "chr1" and int(r[1]) == 50 and int(r[2]) == 56 for r in gen_rows)
        assert out_bed.exists() and len(out_bed.read_text().splitlines()) == len(gen_rows)

    def test_annotate_bigwig_validation_errors(self, tmp_path):
        h5, attr, ohe, out, _ = self._setup(tmp_path)
        parser = _build_parser()

        # Missing both NPZ and BigWig
        with pytest.raises(ValueError, match="Provide attribution inputs"):
            _run_annotate(
                parser.parse_args(["annotate", "--motifs", str(h5), "--output", str(out)])
            )

        # Mixing NPZ and BigWig
        with pytest.raises(ValueError, match="not both"):
            _run_annotate(
                parser.parse_args(
                    [
                        "annotate",
                        "--motifs",
                        str(h5),
                        "--attr",
                        str(attr),
                        "--ohe",
                        str(ohe),
                        "--attr-bw",
                        "x.bw",
                        "--fasta",
                        "g.fa",
                        "--output",
                        str(out),
                    ]
                )
            )

        # BigWig without --fasta
        with pytest.raises(ValueError, match="--attr-bw and --fasta"):
            _run_annotate(
                parser.parse_args(
                    [
                        "annotate",
                        "--motifs",
                        str(h5),
                        "--attr-bw",
                        "x.bw",
                        "--output",
                        str(out),
                    ]
                )
            )

        # BigWig with hybrid mode
        with pytest.raises(ValueError, match="only supports --attr-mode projected"):
            _run_annotate(
                parser.parse_args(
                    [
                        "annotate",
                        "--motifs",
                        str(h5),
                        "--attr-bw",
                        "x.bw",
                        "--fasta",
                        "g.fa",
                        "--regions-bed",
                        "r.bed",
                        "--attr-mode",
                        "hybrid",
                        "--output",
                        str(out),
                    ]
                )
            )

        # BigWig with legacy gaussian emission model
        with pytest.raises(ValueError, match="gaussian_bayes or student_t"):
            _run_annotate(
                parser.parse_args(
                    [
                        "annotate",
                        "--motifs",
                        str(h5),
                        "--attr-bw",
                        "x.bw",
                        "--fasta",
                        "g.fa",
                        "--regions-bed",
                        "r.bed",
                        "--emission-model",
                        "gaussian",
                        "--output",
                        str(out),
                    ]
                )
            )
