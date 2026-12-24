"""Tests for hmmmph.report."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from hmmmph.cli import _build_parser, _run_report
from hmmmph.io import load_contrib_scores, load_region_intervals_bed, load_seqlet_counts
from hmmmph.metaplot import (
    compute_metaplots_from_array,
    compute_metaplots_from_bigwigs,
    load_signal_npz,
)
from hmmmph.report import (
    _abbrev,
    _alpha_hist_b64,
    _cooccurrence_b64,
    _hit_density_hist_b64,
    _hit_vs_seqlet_scatter_b64,
    _hits_per_seq_hist_b64,
    _logo_b64,
    _metaplot_b64,
    _trim_cwm,
    write_report,
)
from hmmmph.types import Annotation

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_motif_h5(path: Path, n_motifs: int = 2, L: int = 8, n_seqlets: int = 5) -> None:
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        grp = f.create_group("pos_patterns")
        for i in range(n_motifs):
            pg = grp.create_group(f"pattern_{i}")
            pwm = rng.dirichlet(np.ones(4), size=L)  # (L, 4)
            mhc = rng.standard_normal((L, 4))
            hyp = rng.standard_normal((n_seqlets, L, 4))
            pg.create_dataset("sequence", data=pwm)
            pg.create_dataset("hypothetical_contribs", data=mhc)
            pg.create_dataset("seqlets/hypothetical_contribs", data=hyp)
            pg.create_dataset("seqlets/example_idx", data=np.arange(n_seqlets))
            pg.create_dataset("seqlets/start", data=np.zeros(n_seqlets, dtype=int))
            pg.create_dataset("seqlets/end", data=np.full(n_seqlets, L, dtype=int))
            pg.create_dataset("contrib_scores", data=rng.standard_normal((L, 4)))


def _make_tsv(path: Path, rows: list[tuple]) -> None:
    """Write a minimal annotations TSV."""
    with open(path, "w") as fh:
        fh.write("sequence_id\tmotif_name\tstart\tend\talpha\tlog_score\n")
        for seq_id, name, start, end, alpha in rows:
            fh.write(f"{seq_id}\t{name}\t{start}\t{end}\t{alpha}\t0.0\n")


# ---------------------------------------------------------------------------
# _trim_cwm
# ---------------------------------------------------------------------------


class TestTrimCwm:
    def test_no_trim_when_all_strong(self):
        cwm = np.ones((4, 6))
        result = _trim_cwm(cwm, trim_frac=0.0)
        assert result.shape == (4, 6)

    def test_trims_zero_flanks(self):
        cwm = np.zeros((4, 10))
        cwm[:, 3:7] = 1.0
        result = _trim_cwm(cwm, trim_frac=0.0)
        assert result.shape[1] == 4

    def test_all_zero_returns_unchanged(self):
        cwm = np.zeros((4, 5))
        result = _trim_cwm(cwm)
        assert result.shape == (4, 5)

    def test_trim_frac_removes_weak_edges(self):
        rng = np.random.default_rng(1)
        cwm = np.zeros((4, 12))
        cwm[:, 4:8] = rng.standard_normal((4, 4)) * 2
        cwm[:, 0] = 0.001
        cwm[:, 11] = 0.001
        result = _trim_cwm(cwm, trim_frac=0.08)
        assert result.shape[1] < 12

    def test_output_is_view_or_copy(self):
        cwm = np.ones((4, 4))
        result = _trim_cwm(cwm)
        assert result.shape == (4, 4)


# ---------------------------------------------------------------------------
# _abbrev
# ---------------------------------------------------------------------------


class TestAbbrev:
    def test_pos_pattern(self):
        assert _abbrev("pos_pattern_0") == "+/0"

    def test_neg_pattern(self):
        assert _abbrev("neg_pattern_3") == "-/3"

    def test_fallback_on_unknown_format(self):
        # Should not crash; returns something reasonable
        result = _abbrev("myMotif")
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Plot builders (just check they return non-empty base64 strings)
# ---------------------------------------------------------------------------


class TestPlotBuilders:
    def test_logo_b64_returns_nonempty(self):
        import base64

        rng = np.random.default_rng(0)
        cwm = rng.standard_normal((4, 8))
        result = _logo_b64(cwm)
        assert isinstance(result, str) and len(result) > 100
        svg = base64.b64decode(result).decode("utf-8")
        assert svg.startswith("<svg ") and "<use " in svg

    def test_alpha_hist_b64_with_data(self):
        alphas = np.array([1.0, 2.0, 3.0, 1.5, 2.5])
        result = _alpha_hist_b64(alphas)
        assert isinstance(result, str) and len(result) > 100

    def test_alpha_hist_b64_empty(self):
        result = _alpha_hist_b64(np.array([]))
        assert isinstance(result, str) and len(result) > 100

    def test_cooccurrence_b64(self):
        matrix = np.array([[3, 1], [1, 4]])
        result = _cooccurrence_b64(matrix, ["pos_pattern_0", "pos_pattern_1"])
        assert isinstance(result, str) and len(result) > 100

    def test_cooccurrence_zero_diagonal(self):
        matrix = np.zeros((2, 2), dtype=int)
        result = _cooccurrence_b64(matrix, ["a", "b"])
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# write_report end-to-end
# ---------------------------------------------------------------------------


class TestWriteReport:
    def _setup(self, tmp_path, n_motifs: int = 2, n_seqs: int = 4):
        h5_path = tmp_path / "motifs.h5"
        tsv_path = tmp_path / "annotations.tsv"
        out_path = tmp_path / "report.html"

        _make_motif_h5(h5_path, n_motifs=n_motifs)

        rows = []
        for s in range(n_seqs):
            rows.append((str(s), "pos_pattern_0", 5, 13, 2.5))
        if n_motifs > 1:
            rows.append(("0", "pos_pattern_1", 20, 28, 1.8))
            rows.append(("1", "pos_pattern_1", 15, 23, 2.1))
        _make_tsv(tsv_path, rows)

        return h5_path, tsv_path, out_path

    def test_produces_html_file(self, tmp_path):
        h5, tsv, out = self._setup(tmp_path)
        write_report(tsv, h5, out)
        assert out.exists()

    def test_html_is_nonempty(self, tmp_path):
        h5, tsv, out = self._setup(tmp_path)
        write_report(tsv, h5, out)
        content = out.read_text()
        assert len(content) > 5000

    def test_html_contains_doctype(self, tmp_path):
        h5, tsv, out = self._setup(tmp_path)
        write_report(tsv, h5, out)
        assert out.read_text().startswith("<!DOCTYPE html>")

    def test_html_contains_motif_names(self, tmp_path):
        h5, tsv, out = self._setup(tmp_path)
        write_report(tsv, h5, out)
        content = out.read_text()
        assert "pos_pattern_0" in content
        assert "pos_pattern_1" in content

    def test_html_contains_embedded_images(self, tmp_path):
        h5, tsv, out = self._setup(tmp_path)
        write_report(tsv, h5, out)
        content = out.read_text()
        assert "data:image/png;base64," in content

    def test_html_contains_cooccurrence_section(self, tmp_path):
        h5, tsv, out = self._setup(tmp_path)
        write_report(tsv, h5, out)
        content = out.read_text()
        assert "Co-occurrence" in content

    def test_empty_annotations_completes(self, tmp_path):
        h5_path = tmp_path / "motifs.h5"
        tsv_path = tmp_path / "annotations.tsv"
        out_path = tmp_path / "report.html"
        _make_motif_h5(h5_path)
        _make_tsv(tsv_path, [])
        write_report(tsv_path, h5_path, out_path)
        assert out_path.exists()

    def test_single_motif_no_cooccurrence(self, tmp_path):
        h5_path = tmp_path / "motifs.h5"
        tsv_path = tmp_path / "annotations.tsv"
        out_path = tmp_path / "report.html"
        _make_motif_h5(h5_path, n_motifs=1)
        _make_tsv(tsv_path, [("0", "pos_pattern_0", 4, 12, 2.0)])
        write_report(tsv_path, h5_path, out_path, pattern_groups=("pos_patterns",))
        content = out_path.read_text()
        assert out_path.exists()
        # With only 1 motif, co-occurrence section should be absent
        assert "Co-occurrence" not in content

    def test_pattern_groups_param(self, tmp_path):
        h5, tsv, out = self._setup(tmp_path)
        write_report(tsv, h5, out, pattern_groups=("pos_patterns",))
        assert out.exists()

    def test_html_contains_seqlet_columns(self, tmp_path):
        h5, tsv, out = self._setup(tmp_path)
        write_report(tsv, h5, out)
        content = out.read_text()
        assert "Seqlets" in content
        assert "Hits/seqlets" in content

    def test_html_contains_scatter_section(self, tmp_path):
        h5, tsv, out = self._setup(tmp_path)
        write_report(tsv, h5, out)
        content = out.read_text()
        assert "Hit vs. Seqlet" in content

    def test_html_sorted_by_hit_count(self, tmp_path):
        # pos_pattern_0 has 4 hits, pos_pattern_1 has 2 hits; check 0 appears before 1
        h5, tsv, out = self._setup(tmp_path)
        write_report(tsv, h5, out)
        content = out.read_text()
        idx0 = content.index("pos_pattern_0")
        idx1 = content.index("pos_pattern_1")
        assert idx0 < idx1

    def test_html_contains_hits_per_seq(self, tmp_path):
        h5, tsv, out = self._setup(tmp_path)
        write_report(tsv, h5, out)
        content = out.read_text()
        assert "Hits per sequence" in content


# ---------------------------------------------------------------------------
# load_seqlet_counts
# ---------------------------------------------------------------------------


class TestLoadSeqletCounts:
    def test_returns_correct_counts(self, tmp_path):
        h5_path = tmp_path / "motifs.h5"
        _make_motif_h5(h5_path, n_motifs=2, n_seqlets=7)
        counts = load_seqlet_counts(h5_path, pattern_groups=("pos_patterns",))
        assert counts == {"pos_pattern_0": 7, "pos_pattern_1": 7}

    def test_fallback_to_hyp_contribs_shape(self, tmp_path):
        h5_path = tmp_path / "motifs.h5"
        rng = np.random.default_rng(0)
        with h5py.File(h5_path, "w") as f:
            pg = f.create_group("pos_patterns").create_group("pattern_0")
            pg.create_dataset("sequence", data=rng.dirichlet(np.ones(4), size=6))
            pg.create_dataset("hypothetical_contribs", data=rng.standard_normal((6, 4)))
            # Only hypothetical_contribs in seqlets, no example_idx
            pg.create_dataset("seqlets/hypothetical_contribs", data=rng.standard_normal((3, 6, 4)))
        counts = load_seqlet_counts(h5_path, pattern_groups=("pos_patterns",))
        assert counts["pos_pattern_0"] == 3

    def test_missing_seqlets_returns_zero(self, tmp_path):
        h5_path = tmp_path / "motifs.h5"
        rng = np.random.default_rng(0)
        with h5py.File(h5_path, "w") as f:
            pg = f.create_group("pos_patterns").create_group("pattern_0")
            pg.create_dataset("sequence", data=rng.dirichlet(np.ones(4), size=6))
            pg.create_dataset("hypothetical_contribs", data=rng.standard_normal((6, 4)))
            # No seqlets group at all
        counts = load_seqlet_counts(h5_path, pattern_groups=("pos_patterns",))
        assert counts["pos_pattern_0"] == 0

    def test_empty_pattern_group_returns_empty(self, tmp_path):
        h5_path = tmp_path / "motifs.h5"
        with h5py.File(h5_path, "w") as f:
            f.create_group("pos_patterns")
        counts = load_seqlet_counts(h5_path, pattern_groups=("pos_patterns",))
        assert counts == {}

    def test_missing_group_ignored(self, tmp_path):
        h5_path = tmp_path / "motifs.h5"
        _make_motif_h5(h5_path, n_motifs=1)
        # neg_patterns group does not exist in fixture; should not raise
        counts = load_seqlet_counts(h5_path, pattern_groups=("pos_patterns", "neg_patterns"))
        assert "pos_pattern_0" in counts


# ---------------------------------------------------------------------------
# New plot builders
# ---------------------------------------------------------------------------


class TestNewPlotBuilders:
    def test_hits_per_seq_hist_with_data(self):
        result = _hits_per_seq_hist_b64([1, 2, 3, 1, 5])
        assert isinstance(result, str) and len(result) > 100

    def test_hits_per_seq_hist_empty(self):
        result = _hits_per_seq_hist_b64([])
        assert isinstance(result, str) and len(result) > 100

    def test_hit_vs_seqlet_scatter(self):
        result = _hit_vs_seqlet_scatter_b64(
            ["pos_pattern_0", "neg_pattern_0"],
            [100, 5000],
            [200, 50],
        )
        assert isinstance(result, str) and len(result) > 100

    def test_hit_vs_seqlet_scatter_zeros(self):
        result = _hit_vs_seqlet_scatter_b64(["pos_pattern_0"], [0], [0])
        assert isinstance(result, str) and len(result) > 100


# ---------------------------------------------------------------------------
# load_contrib_scores
# ---------------------------------------------------------------------------


class TestLoadContribScores:
    def test_returns_transposed_arrays(self, tmp_path):
        h5_path = tmp_path / "motifs.h5"
        _make_motif_h5(h5_path, n_motifs=2, L=8)
        scores = load_contrib_scores(h5_path, pattern_groups=("pos_patterns",))
        assert set(scores.keys()) == {"pos_pattern_0", "pos_pattern_1"}
        for arr in scores.values():
            assert arr.shape == (4, 8)

    def test_missing_contrib_scores_omitted(self, tmp_path):
        h5_path = tmp_path / "motifs.h5"
        rng = np.random.default_rng(0)
        with h5py.File(h5_path, "w") as f:
            pg = f.create_group("pos_patterns").create_group("pattern_0")
            pg.create_dataset("sequence", data=rng.dirichlet(np.ones(4), size=6))
            pg.create_dataset("hypothetical_contribs", data=rng.standard_normal((6, 4)))
            # No contrib_scores dataset
        scores = load_contrib_scores(h5_path, pattern_groups=("pos_patterns",))
        assert scores == {}

    def test_report_uses_contrib_scores(self, tmp_path):
        # Confirm write_report runs without error when contrib_scores present
        h5, tsv, out = TestWriteReport()._setup(tmp_path)
        write_report(tsv, h5, out)
        assert out.exists()

    def test_report_supports_7col_strand_tsv_and_n_seqs_total(self, tmp_path):
        h5_path = tmp_path / "motifs.h5"
        tsv_path = tmp_path / "annotations_7col.tsv"
        out_path = tmp_path / "report.html"
        _make_motif_h5(h5_path, n_motifs=1, L=10)
        with open(tsv_path, "w") as fh:
            fh.write("sequence_id\tmotif_name\tstrand\tstart\tend\talpha\tlog_score\n")
            fh.write("0\tpos_pattern_0\t+\t4\t9\t1.5\t-2.0\n")
            fh.write("1\tpos_pattern_0\t-\t10\t15\t2.0\t-1.0\n")

        write_report(tsv_path, h5_path, out_path, n_seqs_total=10)
        html = out_path.read_text()
        assert "10 sequences" in html
        # 2 hits / 10 sequences = 0.20 annotations/seq
        assert "0.20" in html
        # Decoded span length is 5 (trimmed from 10)
        assert '<td class="num">5</td>' in html


# ---------------------------------------------------------------------------
# Metaplots (stranded + unstranded, array + BigWig) & Fi-NeMo-style report
# ---------------------------------------------------------------------------


class TestMetaplotAndFinemoReport:
    def test_unstranded_metaplot_flips_minus_strand_exactly(self):
        # Test odd-length motif (L=5) on + and - strands with asymmetric peak +10 bp downstream
        flank = 30
        N = 120
        sig = np.zeros((2, N), dtype=np.float64)
        # Seq 0: + hit at [50, 55), center=52 -> downstream +10 is pos 62
        sig[0, 62] = 10.0
        # Seq 1: - hit at [50, 55), 5'->3' downstream +10 is upstream in genomic coords
        # center_rc = (50 + 55 + 1)//2 = 53; [23, 83)[::-1] puts offset +10 at 82 - 40 = 42
        sig[1, 42] = 10.0

        hits = {
            "0": [Annotation("pos_pattern_0", 50, 55, 1.0, 0.0, "+")],
            "1": [Annotation("pos_pattern_0", 50, 55, 1.0, 0.0, "-")],
        }
        mps = compute_metaplots_from_array(hits, sig, flank=flank)
        mp = mps["pos_pattern_0"]
        assert mp.stranded is False
        assert mp.antisense is None
        assert mp.n_hits_used == 2
        # Offset +10 is index flank + 10 = 40
        assert mp.sense[flank + 10] == 10.0
        assert mp.sense_sem[flank + 10] == 0.0
        assert mp.sense.sum() == 10.0

    def test_stranded_metaplot_swaps_and_flips_with_negative_minus_track(self):
        # Stranded PRO-cap-like test: even-length motif (L=6)
        # + hit: sense peak at +12 on ch 0 (+), antisense peak at -8 on ch 1 (stored negative!)
        # - hit: sense peak at -12 on ch 1 (stored negative!), antisense peak at +8 on ch 0 (+)
        flank = 30
        N = 140
        sig = np.zeros((2, 2, N), dtype=np.float64)
        # Seq 0: + hit [60, 66), center=63 -> +12 is 75, -8 is 55
        sig[0, 0, 75] = 8.0
        sig[0, 1, 55] = -4.0  # negative convention on minus track
        # Seq 1: - hit [60, 66), center=63 -> reversed [33, 93): idx k maps to 92 - k
        # idx flank+12=42 -> 92-42=50 (sense on ch 1); idx flank-8=22 -> 92-22=70 (anti on ch 0)
        sig[1, 1, 50] = -8.0
        sig[1, 0, 70] = 4.0

        hits = {
            "0": [Annotation("pos_pattern_0", 60, 66, 1.0, 0.0, "+")],
            "1": [Annotation("pos_pattern_0", 60, 66, 1.0, 0.0, "-")],
        }
        mps = compute_metaplots_from_array(hits, sig, flank=flank)
        mp = mps["pos_pattern_0"]
        assert mp.stranded is True
        assert mp.antisense is not None
        assert mp.n_hits_used == 2
        assert mp.sense[flank + 12] == 8.0
        assert mp.antisense[flank - 8] == 4.0
        assert mp.sense_sem[flank + 12] == 0.0
        assert len(_metaplot_b64(mp, thumbnail=False)) > 100
        assert len(_metaplot_b64(mp, thumbnail=True)) > 100

    def test_bigwig_metaplots_stranded_and_unstranded_via_figwig(self, tmp_path):
        from figwig import write_bigwig

        flank = 20
        pl_track = np.zeros((1, 500), dtype=np.float32)
        mn_track = np.zeros((1, 500), dtype=np.float32)
        # Region 0 starts at 100, crop_offset=50 -> + hit [50, 56) is genomic [200, 206), center=203
        # Sense peak +5 downstream (208) on plus, antisense -3 upstream (200) on minus (negative!)
        pl_track[0, 208] = 6.0
        mn_track[0, 200] = -3.0
        # Region 1 starts at 250, crop_offset=50 -> - hit [50, 56) is genomic [350, 356), center=353
        # Reversed [333, 373): offset +5 (idx 25) -> 372-25=347; offset -3 (idx 17) -> 372-17=355
        mn_track[0, 347] = -6.0
        pl_track[0, 355] = 3.0

        pl_bw = tmp_path / "pl.bw"
        mn_bw = tmp_path / "mn.bw"
        atac_bw = tmp_path / "atac.bw"
        chrom_sizes = {"chr1": 500}
        write_bigwig(pl_bw, chrom_sizes, ["chr1"], [0], pl_track, n_jobs=1)
        write_bigwig(mn_bw, chrom_sizes, ["chr1"], [0], mn_track, n_jobs=1)
        write_bigwig(atac_bw, chrom_sizes, ["chr1"], [0], pl_track, n_jobs=1)

        hits = {
            "0": [Annotation("pos_pattern_0", 50, 56, 1.0, 0.0, "+")],
            "1": [Annotation("pos_pattern_0", 50, 56, 1.0, 0.0, "-")],
        }
        reg = {"0": ("chr1", 100), "1": ("chr1", 250)}

        mps_s = compute_metaplots_from_bigwigs(
            hits,
            reg,
            signal_plus_bw=pl_bw,
            signal_minus_bw=mn_bw,
            crop_offset=50,
            flank=flank,
            n_jobs=2,
        )
        mp_s = mps_s["pos_pattern_0"]
        assert mp_s.stranded is True
        assert mp_s.n_hits_used == 2
        assert np.isclose(mp_s.sense[flank + 5], 6.0)
        assert mp_s.antisense is not None
        assert np.isclose(mp_s.antisense[flank - 3], 3.0)

        mps_u = compute_metaplots_from_bigwigs(
            {"0": hits["0"]},
            reg,
            signal_bw=atac_bw,
            crop_offset=50,
            flank=flank,
            n_jobs=1,
        )
        assert mps_u["pos_pattern_0"].stranded is False
        assert np.isclose(mps_u["pos_pattern_0"].sense[flank + 5], 6.0)

    def test_load_region_intervals_bed_summit_and_direct(self, tmp_path):
        npk = tmp_path / "peaks.narrowPeak"
        npk.write_text(
            "# comment\n"
            "chr1\t115729\t115730\tp0\t0\t.\t0\t-1\t-1\t0\n"
            "chr1\t203302\t203303\tp1\t0\t.\t0\t-1\t-1\t0\n"
        )
        anchored = load_region_intervals_bed(npk, region_width=2114)
        assert anchored["0"] == ("chr1", 115729 - 1057)
        assert anchored["1"] == ("chr1", 203302 - 1057)

        direct = load_region_intervals_bed(npk)
        assert direct["0"] == ("chr1", 115729)

    def test_load_signal_npz_shapes_and_crop(self, tmp_path):
        arr_u = np.arange(3 * 20, dtype=np.float32).reshape(3, 20)
        p_u = tmp_path / "atac.npz"
        np.savez_compressed(p_u, arr_u)
        loaded_u, stranded_u = load_signal_npz(p_u, max_examples=2, crop_width=10)
        assert stranded_u is False
        assert loaded_u.shape == (2, 10)
        np.testing.assert_allclose(loaded_u[0], arr_u[0, 5:15])

        arr_s = np.ones((3, 2, 20), dtype=np.float32)
        p_s = tmp_path / "procap.npz"
        np.savez_compressed(p_s, arr_s)
        loaded_s, stranded_s = load_signal_npz(p_s, crop_width=10)
        assert stranded_s is True
        assert loaded_s.shape == (3, 2, 10)

    def test_full_finemo_report_with_eval_metaplots_tsvs_and_cli(self, tmp_path):
        # Synthetic GATA motif, 3 sequences (len 80), planted hits, seqlets, stranded signal
        L = 4
        N = 80
        bases = [2, 0, 3, 0]  # GATA
        pwm = np.full((4, L), 0.01)
        mhc = np.full((4, L), -0.5)
        contrib = np.zeros((4, L))
        for j, b in enumerate(bases):
            pwm[b, j] = 0.97
            mhc[b, j] = 1.5
            contrib[b, j] = 1.5

        h5_path = tmp_path / "motifs.h5"
        with h5py.File(h5_path, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=pwm.T)
            pg.create_dataset("hypothetical_contribs", data=mhc.T)
            pg.create_dataset("contrib_scores", data=contrib.T)
            sq = pg.create_group("seqlets")
            sq.create_dataset("hypothetical_contribs", data=np.repeat(mhc.T[None, :, :], 2, axis=0))
            sq.create_dataset("example_idx", data=np.array([0, 1]))
            sq.create_dataset("start", data=np.array([35, 35]))
            sq.create_dataset("end", data=np.array([39, 39]))
            sq.create_dataset("is_revcomp", data=np.array([False, False]))

        ohe = np.zeros((3, 4, N), dtype=np.int8)
        ohe[:, 1, :] = 1  # C background
        attr = np.zeros((3, 4, N), dtype=np.float32)
        for ex in (0, 1):
            for j, b in enumerate(bases):
                ohe[ex, :, 35 + j] = 0
                ohe[ex, b, 35 + j] = 1
            attr[ex, :, 35:39] = mhc
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path, attr)
        np.savez(ohe_path, ohe)

        sig = np.zeros((3, 2, N), dtype=np.float32)
        sig[0, 0, 45] = 5.0
        sig[1, 0, 45] = 7.0
        sig[0, 1, 30] = -2.0
        sig_path = tmp_path / "signal.npz"
        np.savez(sig_path, sig)

        tsv_path = tmp_path / "anns.tsv"
        tsv_path.write_text(
            "sequence_id\tmotif_name\tstrand\tstart\tend\talpha\tlog_score\n"
            "0\tpos_pattern_0\t+\t35\t39\t1.0\t5.0\n"
            "1\tpos_pattern_0\t+\t35\t39\t1.0\t5.0\n"
        )

        out_html = tmp_path / "report.html"
        tsv_dir = tmp_path / "report_tsvs"
        parser = _build_parser()
        args = parser.parse_args(
            [
                "report",
                "--annotations",
                str(tsv_path),
                "--motifs",
                str(h5_path),
                "--output",
                str(out_html),
                "--attr",
                str(attr_path),
                "--ohe",
                str(ohe_path),
                "--signal-npz",
                str(sig_path),
                "--metaplot-flank",
                "20",
                "--tsv-dir",
                str(tsv_dir),
                "--signal-label",
                "PRO-cap signal",
            ]
        )
        _run_report(args)

        html = out_html.read_text()
        assert "Seqlet recall" in html
        assert "100.0%" in html
        assert "Projected R²" in html
        assert "Empirical Hit CWM (FC)" in html
        assert "TF-MoDISco CWM (FC)" in html
        assert "Stranded signal metaplots" in html
        assert "Hit-Centered Signal Metaplot" in html
        assert "Genome-Wide Hit Density" in html
        assert (tsv_dir / "motif_report.tsv").exists()
        assert (tsv_dir / "motif_occurrences.tsv").exists()
        occ_lines = (tsv_dir / "motif_occurrences.tsv").read_text().splitlines()
        assert len(occ_lines) == 4  # header + 3 sequences (incl. 0-hit seq 2)
        assert len(_hit_density_hist_b64([0, 1, 2, 1, 0])) > 100

    def test_report_with_contrib_bigwig_and_fasta_qc(self, tmp_path):
        from figwig import write_bigwig

        L = 4
        N = 60
        bases = [2, 0, 3, 0]  # GATA
        pwm = np.full((4, L), 0.01)
        mhc = np.full((4, L), -0.5)
        contrib = np.zeros((4, L))
        for j, b in enumerate(bases):
            pwm[b, j] = 0.97
            mhc[b, j] = 1.5
            contrib[b, j] = 1.5

        h5_path = tmp_path / "motifs.h5"
        with h5py.File(h5_path, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=pwm.T)
            pg.create_dataset("hypothetical_contribs", data=mhc.T)
            pg.create_dataset("contrib_scores", data=contrib.T)
            sq = pg.create_group("seqlets")
            sq.create_dataset("hypothetical_contribs", data=np.repeat(mhc.T[None, :, :], 2, axis=0))
            sq.create_dataset("example_idx", data=np.array([0, 1]))
            sq.create_dataset("start", data=np.array([25, 25]))
            sq.create_dataset("end", data=np.array([29, 29]))
            sq.create_dataset("is_revcomp", data=np.array([False, False]))

        chrom_len = 220
        seq_chars = list("C" * chrom_len)
        track = np.zeros(chrom_len, dtype=np.float32)
        for st in (10, 110):
            for j, ch in enumerate("GATA"):
                seq_chars[st + 25 + j] = ch
                track[st + 25 + j] = 1.5

        fa_path = tmp_path / "ref.fa"
        fa_path.write_text(f">chr1\n{''.join(seq_chars)}\n")
        bw_path = tmp_path / "contrib.bigWig"
        write_bigwig(bw_path, {"chr1": chrom_len}, ["chr1"], [0], track[None, :], n_jobs=1)
        bed_path = tmp_path / "regions.bed"
        bed_path.write_text(f"chr1\t10\t{10 + N}\nchr1\t110\t{110 + N}\n")

        tsv_path = tmp_path / "anns.tsv"
        tsv_path.write_text(
            "sequence_id\tmotif_name\tstrand\tstart\tend\talpha\tlog_score\n"
            "0\tpos_pattern_0\t+\t25\t29\t1.0\t5.0\n"
            "1\tpos_pattern_0\t+\t25\t29\t1.0\t5.0\n"
        )
        out_html = tmp_path / "report_bw.html"
        tsv_dir = tmp_path / "report_bw_tsvs"
        parser = _build_parser()
        args = parser.parse_args(
            [
                "report",
                "--annotations",
                str(tsv_path),
                "--motifs",
                str(h5_path),
                "--output",
                str(out_html),
                "--attr-bw",
                str(bw_path),
                "--fasta",
                str(fa_path),
                "--regions-bed",
                str(bed_path),
                "--tsv-dir",
                str(tsv_dir),
            ]
        )
        _run_report(args)

        html = out_html.read_text()
        assert "Seqlet recall" in html
        assert "100.0%" in html
        assert "Projected R²" in html
        assert (tsv_dir / "motif_report.tsv").exists()

        with pytest.raises(ValueError, match="not both"):
            write_report(
                tsv_path,
                h5_path,
                tmp_path / "err.html",
                attr_path=tmp_path / "a.npz",
                ohe_path=tmp_path / "o.npz",
                attr_bw=bw_path,
                fasta_path=fa_path,
            )

    def test_report_seqlet_offset_and_seqlet_window(self, tmp_path):
        import csv

        from hmmmph.cli import _build_parser, _run_report
        from hmmmph.io import load_seqlet_intervals

        # Simulate ENCODE GRAMMAR layout: 100 bp evaluated peaks with seqlets from
        # centered 40 bp MoDISco window -> expected offset = (100 - 40) // 2 = 30.
        L = 4
        N = 100
        h5_path = tmp_path / "motifs.h5"
        with h5py.File(h5_path, "w") as f:
            p0 = f.create_group("pos_patterns").create_group("pattern_0")
            pwm = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
            cwm = pwm * 1.0
            p0.create_dataset("sequence", data=pwm)
            p0.create_dataset("hypothetical_contribs", data=cwm)
            p0.create_dataset("contrib_scores", data=cwm)
            sq = p0.create_group("seqlets")
            # Seqlet at [10, 14) in 40 bp window -> [40, 44) in 100 bp peak window
            sq.create_dataset("example_idx", data=np.array([0, 1], dtype=np.int64))
            sq.create_dataset("start", data=np.array([10, 10], dtype=np.int64))
            sq.create_dataset("end", data=np.array([14, 14], dtype=np.int64))
            sq.create_dataset("is_revcomp", data=np.array([False, False], dtype=bool))

        shifted = load_seqlet_intervals(h5_path, seqlet_offset=30, max_len=N)
        assert [(s.start, s.end) for s in shifted] == [(40, 44), (40, 44)]
        clipped = load_seqlet_intervals(h5_path, seqlet_offset=95, max_len=N)
        assert clipped == []

        ohe = np.zeros((2, 4, N), dtype=np.float32)
        ohe[:, 0, :] = 1.0
        for s_i in range(2):
            for j in range(L):
                ohe[s_i, :, 40 + j] = 0.0
                ohe[s_i, j, 40 + j] = 1.0
        attr = np.zeros((2, 4, N), dtype=np.float32)
        attr[:, :, 40:44] = cwm.T.astype(np.float32)
        ohe_path = tmp_path / "ohe.npz"
        attr_path = tmp_path / "attr.npz"
        np.savez(ohe_path, arr_0=ohe)
        np.savez(attr_path, arr_0=attr)

        tsv_path = tmp_path / "hits.tsv"
        tsv_path.write_text(
            "sequence_id\tmotif_name\tstrand\tstart\tend\talpha\tlog_score\n"
            "0\tpos_pattern_0\t+\t40\t44\t1.0\t5.0\n"
            "1\tpos_pattern_0\t+\t40\t44\t1.0\t5.0\n"
        )

        # Without offset, seqlets at [10, 14) do not match hits at [40, 44) -> 0.0 recall
        tsv_no = tmp_path / "tsvs_no"
        write_report(
            tsv_path,
            h5_path,
            tmp_path / "rep_no.html",
            attr_path=attr_path,
            ohe_path=ohe_path,
            tsv_dir=tsv_no,
        )
        with (tsv_no / "motif_report.tsv").open() as fh:
            assert float(next(csv.DictReader(fh, delimiter="\t"))["seqlet_recall"]) == 0.0

        # With --seqlet-window 40 via CLI -> offset = (100 - 40)//2 = 30 -> 1.0 recall
        tsv_win = tmp_path / "tsvs_win"
        args = _build_parser().parse_args(
            [
                "report",
                "--annotations",
                str(tsv_path),
                "--motifs",
                str(h5_path),
                "--attr",
                str(attr_path),
                "--ohe",
                str(ohe_path),
                "--seqlet-window",
                "40",
                "--tsv-dir",
                str(tsv_win),
                "--output",
                str(tmp_path / "rep_win.html"),
            ]
        )
        assert args.seqlet_window == 40
        assert args.seqlet_offset is None
        _run_report(args)
        with (tsv_win / "motif_report.tsv").open() as fh:
            assert float(next(csv.DictReader(fh, delimiter="\t"))["seqlet_recall"]) == 1.0

        # Explicit seqlet_offset=30 matches identically
        tsv_off = tmp_path / "tsvs_off"
        write_report(
            tsv_path,
            h5_path,
            tmp_path / "rep_off.html",
            attr_path=attr_path,
            ohe_path=ohe_path,
            seqlet_offset=30,
            tsv_dir=tsv_off,
        )
        with (tsv_off / "motif_report.tsv").open() as fh:
            assert float(next(csv.DictReader(fh, delimiter="\t"))["seqlet_recall"]) == 1.0

        # Passing both seqlet_offset and seqlet_window raises ValueError
        with pytest.raises(ValueError, match="not both"):
            write_report(
                tsv_path,
                h5_path,
                tmp_path / "err2.html",
                attr_path=attr_path,
                ohe_path=ohe_path,
                seqlet_offset=30,
                seqlet_window=40,
            )
