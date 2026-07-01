"""Tests for hmmmph.postprocessing."""

from __future__ import annotations

from hmmmph.postprocessing import collapse_hit_rows, collapse_hits_file


def _row(seq, start, end, motif, alpha, log_score):
    return {
        "sequence_id": seq,
        "start": str(start),
        "end": str(end),
        "motif_name": motif,
        "alpha": str(alpha),
        "log_score": str(log_score),
        "motif_length": str(end - start),
        "rank_in_sequence": "1",
    }


def test_non_overlapping_hits_are_all_primary():
    rows = [_row("s1", 0, 5, "a", 1.0, 2.0), _row("s1", 5, 10, "b", 1.0, 1.0)]
    out = collapse_hit_rows(rows)
    assert [r["is_primary"] for r in out] == ["1", "1"]


def test_overlapping_hits_select_highest_log_score():
    rows = [_row("s1", 0, 6, "a", 1.0, 2.0), _row("s1", 3, 9, "b", 9.0, 3.0)]
    out = collapse_hit_rows(rows)
    assert [r["is_primary"] for r in out] == ["0", "1"]


def test_tie_breaks_by_alpha_then_start():
    rows = [
        _row("s1", 5, 10, "late", 2.0, 4.0),
        _row("s1", 0, 7, "early_low_alpha", 1.0, 4.0),
        _row("s1", 1, 8, "early_high_alpha", 2.0, 4.0),
    ]
    out = collapse_hit_rows(rows)
    assert [r["is_primary"] for r in out] == ["0", "0", "1"]


def test_collapses_independently_by_sequence():
    rows = [_row("s1", 0, 6, "a", 1.0, 1.0), _row("s2", 0, 6, "a", 1.0, 1.0)]
    out = collapse_hit_rows(rows)
    assert [r["is_primary"] for r in out] == ["1", "1"]


def test_collapse_hits_file_writes_added_column(tmp_path):
    hits = tmp_path / "hits.tsv"
    out = tmp_path / "collapsed.tsv"
    hits.write_text(
        "sequence_id\tstart\tend\tmotif_name\talpha\tlog_score\tmotif_length\trank_in_sequence\n"
        "s1\t0\t6\ta\t1.0\t2.0\t6\t1\n"
        "s1\t3\t9\tb\t1.0\t3.0\t6\t2\n"
    )
    collapse_hits_file(hits, out)
    lines = out.read_text().splitlines()
    assert lines[0].endswith("\tis_primary")
    assert lines[1].endswith("\t0")
    assert lines[2].endswith("\t1")
