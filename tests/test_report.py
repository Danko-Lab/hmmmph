"""Tests for hmmmph.report."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from hmmmph.report import (
    _abbrev,
    _alpha_hist_b64,
    _cooccurrence_b64,
    _fig_to_b64,
    _logo_b64,
    _trim_cwm,
    write_report,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_motif_h5(path: Path, n_motifs: int = 2, L: int = 8) -> None:
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        grp = f.create_group("pos_patterns")
        for i in range(n_motifs):
            pg = grp.create_group(f"pattern_{i}")
            pwm = rng.dirichlet(np.ones(4), size=L)          # (L, 4)
            mhc = rng.standard_normal((L, 4))
            seqlets = rng.standard_normal((5, L, 4))
            pg.create_dataset("sequence", data=pwm)
            pg.create_dataset("hypothetical_contribs", data=mhc)
            pg.create_dataset("seqlets/hypothetical_contribs", data=seqlets)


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
        rng = np.random.default_rng(0)
        cwm = rng.standard_normal((4, 8))
        result = _logo_b64(cwm)
        assert isinstance(result, str) and len(result) > 100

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
