"""Tests for Phase 3 evaluation harness (hmmmph.eval, I/O loaders, and benchmark script)."""

from __future__ import annotations

import gzip
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

from hmmmph.eval import (
    evaluate_annotations,
    evaluate_cwm_similarity,
    evaluate_fragmentation,
    evaluate_reconstruction,
    evaluate_seqlet_recall,
    make_null_attr_maps,
)
from hmmmph.io import (
    load_annotations,
    load_attribution_maps,
    load_finemo_hits,
    load_region_intervals,
    load_region_starts,
    load_seqlet_intervals,
    normalize_finemo_motif_name,
    write_annotations,
)
from hmmmph.types import Annotation, AttributionMap, Motif, SeqletInterval


def _gata_motif(scale: float = 1.5) -> Motif:
    bases = [2, 0, 3, 0]
    pwm = np.full((4, 4), 0.01)
    mhc = np.full((4, 4), -scale / 3.0)
    contrib = np.zeros((4, 4))
    for j, b in enumerate(bases):
        pwm[b, j] = 0.97
        mhc[b, j] = scale
        contrib[b, j] = scale
    return Motif(
        name="pos_pattern_0",
        pwm=pwm,
        mean_hyp_contrib=mhc,
        contrib_scores=contrib,
        n_seqlets=10,
    )


class TestEvalMetrics:
    def test_seqlet_recall_motif_strand_and_any_motif(self):
        seqlets = [
            SeqletInterval("0", "pos_pattern_0", 10, 14, "+"),
            SeqletInterval("0", "pos_pattern_0", 30, 34, "-"),
            SeqletInterval("1", "pos_pattern_1", 5, 13, "+"),
        ]
        hits = {
            "0": [
                # Exact match + strand
                Annotation("pos_pattern_0", 10, 14, alpha=1.2, log_score=5.0, strand="+"),
                # Right motif, wrong strand, shifted 1 bp
                Annotation("pos_pattern_0", 31, 35, alpha=1.1, log_score=4.0, strand="+"),
            ],
            "1": [
                # Wrong motif overlapping seqlet
                Annotation("pos_pattern_0", 6, 12, alpha=0.8, log_score=1.0, strand="+"),
            ],
        }
        res = evaluate_seqlet_recall(hits, seqlets, min_overlap_frac=0.5)
        assert res.total_seqlets == 3
        assert res.matched_motif == 2
        assert res.matched_strand == 1
        assert res.matched_any == 3
        assert np.isclose(res.recall, 2.0 / 3.0)
        assert np.isclose(res.strand_recall, 1.0 / 3.0)
        assert np.isclose(res.any_motif_recall, 1.0)
        assert np.isclose(res.median_center_offset, 0.5)

    def test_reconstruction_r2_exact_and_refit(self):
        gata = _gata_motif(scale=1.5)
        N = 30
        seq = "C" * 8 + "GATA" + "C" * 8 + "TATC" + "C" * 6
        attr = np.zeros((4, N))
        attr[:, 8:12] = 2.0 * gata.mean_hyp_contrib
        attr[:, 20:24] = 1.5 * gata.reverse_complement().mean_hyp_contrib
        am = AttributionMap(sequence=seq, attributions=attr)

        hits_exact = {
            "0": [
                Annotation("pos_pattern_0", 8, 12, alpha=2.0, log_score=0.0, strand="+"),
                Annotation("pos_pattern_0", 20, 24, alpha=1.5, log_score=0.0, strand="-"),
            ]
        }
        rec = evaluate_reconstruction(hits_exact, [am], [gata], refit_alpha=False)
        assert rec.global_r2_proj > 0.999
        assert rec.global_r2_hyp > 0.999
        assert rec.global_corr_proj > 0.999

        # With arbitrary Fi-NeMo-like coefficients (alpha=1.0), refit_alpha=True recovers R^2=1
        hits_unscaled = {
            "0": [
                Annotation("pos_pattern_0", 8, 12, alpha=1.0, log_score=0.0, strand="+"),
                Annotation("pos_pattern_0", 20, 24, alpha=1.0, log_score=0.0, strand="-"),
            ]
        }
        rec_refit = evaluate_reconstruction(hits_unscaled, [am], [gata], refit_alpha=True)
        assert rec_refit.global_r2_proj > 0.999
        assert rec_refit.global_r2_hyp > 0.999

    def test_cwm_similarity_distinguishes_clean_vs_polluted_hits(self):
        gata = _gata_motif(scale=1.5)
        N = 30
        seq = "C" * 8 + "GATA" + "C" * 18
        attr = np.zeros((4, N))
        attr[:, 8:12] = gata.mean_hyp_contrib
        attr[1, 18:22] = 2.0  # unrelated C-channel signal
        am = AttributionMap(sequence=seq, attributions=attr)

        clean = evaluate_cwm_similarity(
            {"0": [Annotation("pos_pattern_0", 8, 12, alpha=1.0, log_score=0.0, strand="+")]},
            [am],
            [gata],
        )
        polluted = evaluate_cwm_similarity(
            {
                "0": [
                    Annotation("pos_pattern_0", 8, 12, alpha=1.0, log_score=0.0, strand="+"),
                    Annotation("pos_pattern_0", 18, 22, alpha=1.0, log_score=0.0, strand="+"),
                ]
            },
            [am],
            [gata],
        )
        assert clean.weighted_cos_proj > 0.99
        assert clean.weighted_cos_hyp > 0.99
        assert polluted.weighted_cos_proj < clean.weighted_cos_proj

    def test_fragmentation_detects_overlaps_and_tight_clusters(self):
        hits = {
            "0": [
                Annotation("m", 10, 16, 1.0, 0.0, "+"),
                Annotation("m", 12, 18, 0.8, 0.0, "+"),  # overlaps same motif
                Annotation("m", 19, 25, 0.9, 0.0, "+"),  # tight 1 bp gap
                Annotation("other", 14, 20, 0.5, 0.0, "+"),  # cross-motif overlap
            ]
        }
        frag = evaluate_fragmentation(hits, tight_gap_bp=2)
        assert frag.total_hits == 4
        assert frag.overlapping_pairs_same_motif == 1
        assert frag.overlapping_pairs_total >= 3
        assert frag.tight_same_motif_pairs >= 2
        assert frag.frac_hits_overlapping == 1.0

    def test_make_null_attr_maps_zero_and_shuffled(self):
        rng = np.random.default_rng(0)
        maps = [AttributionMap("ACGT" * 5, rng.standard_normal((4, 20))) for _ in range(3)]
        z_maps = make_null_attr_maps(maps, mode="zero", noise_frac=1e-4, seed=0)
        assert len(z_maps) == 3
        assert all(z.sequence == m.sequence for z, m in zip(z_maps, maps))
        assert np.max(np.abs(z_maps[0].attributions)) < 1e-2

        s_maps = make_null_attr_maps(maps, mode="shuffled", seed=0)
        assert len(s_maps) == 3
        assert all(s.sequence == m.sequence for s, m in zip(s_maps, maps))
        assert not np.allclose(s_maps[0].attributions, maps[0].attributions)

    def test_evaluate_annotations_length_buckets(self):
        short_m = _gata_motif(scale=1.5)  # L=4 -> short
        seq = "C" * 8 + "GATA" + "C" * 18
        attr = np.zeros((4, 30))
        attr[:, 8:12] = short_m.mean_hyp_contrib
        am = AttributionMap(sequence=seq, attributions=attr)
        hits = {"0": [Annotation("pos_pattern_0", 8, 12, 1.0, 5.0, "+")]}
        seqlets = [SeqletInterval("0", "pos_pattern_0", 8, 12, "+")]
        rep = evaluate_annotations(hits, [am], [short_m], seqlets)
        assert rep.by_length_bucket["short"].n_motifs == 1
        assert rep.by_length_bucket["short"].seqlet_recall == 1.0
        assert rep.by_length_bucket["long"].n_motifs == 0


class TestPhase3IOAndBenchmarkScript:
    def test_load_annotations_and_finemo_hits(self, tmp_path):
        ann_tsv = tmp_path / "hmmmph.tsv"
        write_annotations(
            ann_tsv,
            [("0", [Annotation("pos_pattern_0", 10, 14, 1.25, -2.5, strand="-")])],
        )
        loaded = load_annotations(ann_tsv)
        assert len(loaded["0"]) == 1
        assert loaded["0"][0].strand == "-"
        assert loaded["0"][0].start == 10

        finemo_tsv = tmp_path / "hits.tsv"
        finemo_tsv.write_text(
            "peak_id\tstart\tend\tmotif_name\tstrand\thit_coefficient\thit_correlation\n"
            "0\t10\t14\tpos_patterns.pattern_0\t-\t0.9\t0.85\n"
        )
        assert normalize_finemo_motif_name("pos_patterns.pattern_0") == "pos_pattern_0"
        fn = load_finemo_hits(finemo_tsv)
        assert fn["0"][0].motif_name == "pos_pattern_0"
        assert fn["0"][0].strand == "-"
        assert fn["0"][0].alpha == 0.9

    def test_load_seqlet_intervals_adjusts_for_trim_and_revcomp(self, tmp_path):
        h5_path = tmp_path / "m.h5"
        with h5py.File(h5_path, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=np.full((10, 4), 0.25))
            pg.create_dataset("hypothetical_contribs", data=np.zeros((10, 4)))
            sq = pg.create_group("seqlets")
            sq.create_dataset("example_idx", data=np.array([0, 1]))
            sq.create_dataset("start", data=np.array([20, 50]))
            sq.create_dataset("end", data=np.array([30, 60]))
            sq.create_dataset("is_revcomp", data=np.array([False, True]))

        # Core span [2, 6) inside length-10 pattern:
        # Fwd [20, 30) -> [22, 26); RC [50, 60) -> [60 - 6, 60 - 2) = [54, 58)
        intervals = load_seqlet_intervals(h5_path, trim_spans={"pos_pattern_0": (2, 6)})
        assert len(intervals) == 2
        assert (intervals[0].start, intervals[0].end, intervals[0].strand) == (22, 26, "+")
        assert (intervals[1].start, intervals[1].end, intervals[1].strand) == (54, 58, "-")

    def test_benchmark_vs_finemo_script_end_to_end(self, tmp_path):
        gata = _gata_motif(scale=1.5)
        N = 40
        rng = np.random.default_rng(7)
        maps = []
        for s in range(3):
            seq = list("C" * N)
            seq[12:16] = list("GATA")
            attr = rng.standard_normal((4, N)) * 0.04
            attr -= attr.mean(axis=0, keepdims=True)
            attr[:, 12:16] = 1.2 * gata.mean_hyp_contrib
            maps.append(AttributionMap("".join(seq), attr))

        h5_path = tmp_path / "motifs.h5"
        with h5py.File(h5_path, "w") as f:
            pg = f.create_group("pos_patterns/pattern_0")
            pg.create_dataset("sequence", data=gata.pwm.T)
            pg.create_dataset("hypothetical_contribs", data=gata.mean_hyp_contrib.T)
            pg.create_dataset("contrib_scores", data=gata.cwm_contrib.T)
            sq = pg.create_group("seqlets")
            sq.create_dataset(
                "hypothetical_contribs",
                data=gata.mean_hyp_contrib.T[None, :, :] + rng.standard_normal((3, 4, 4)) * 0.1,
            )
            sq.create_dataset("example_idx", data=np.array([0, 1, 2]))
            sq.create_dataset("start", data=np.array([12, 12, 12]))
            sq.create_dataset("end", data=np.array([16, 16, 16]))
            sq.create_dataset("is_revcomp", data=np.array([False, False, False]))

        attr_arr = np.stack([m.attributions for m in maps]).astype(np.float32)
        ohe_arr = np.zeros((3, 4, N), dtype=np.int8)
        bmap = {"A": 0, "C": 1, "G": 2, "T": 3}
        for ex, m in enumerate(maps):
            for pos, ch in enumerate(m.sequence):
                ohe_arr[ex, bmap[ch], pos] = 1
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez(attr_path, attr_arr)
        np.savez(ohe_path, ohe_arr)

        finemo_tsv = tmp_path / "finemo_hits.tsv"
        finemo_tsv.write_text(
            "peak_id\tstart\tend\tmotif_name\tstrand\thit_coefficient\n"
            "0\t12\t16\tpos_patterns.pattern_0\t+\t1.0\n"
            "1\t12\t16\tpos_patterns.pattern_0\t+\t1.0\n"
        )

        out_dir = tmp_path / "bench_out"
        script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_vs_finemo.py"
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--motifs",
                str(h5_path),
                "--attr",
                str(attr_path),
                "--ohe",
                str(ohe_path),
                "--output-dir",
                str(out_dir),
                "--models",
                "student_t:hybrid:single",
                "gaussian_bayes:hybrid:two_state",
                "--finemo-hits",
                str(finemo_tsv),
                "--run-null-fpr",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "student_t:hybrid:single" in proc.stdout
        assert "finemo" in proc.stdout
        summary = (out_dir / "benchmark_summary.tsv").read_text().splitlines()
        assert len(summary) == 4  # header + 2 HMMMPH models + finemo
        assert (out_dir / "per_motif_eval.tsv").exists()

    def test_load_finemo_hits_gzip_and_genomic_crop_conversion(self, tmp_path):
        regions_npz = tmp_path / "regions.npz"
        np.savez(
            regions_npz,
            peak_id=np.array([0, 1], dtype=np.uint32),
            start=np.array([10000, 20000], dtype=np.int32),
        )
        reg_starts = load_region_starts(regions_npz)
        assert reg_starts == {"0": 10000, "1": 20000}

        gz_path = tmp_path / "hits.tsv.gz"
        with gzip.open(gz_path, "wt") as fh:
            fh.write(
                "peak_id\tstart\tend\tmotif_name\tstrand\thit_coefficient\n"
                "0\t10110\t10116\tpos_patterns.pattern_0\t+\t1.5\n"  # -> 60..66 after crop(50)
                "0\t10010\t10016\tpos_patterns.pattern_0\t+\t1.0\n"  # outside crop -> dropped
                "1\t20080\t20084\tneg_patterns.pattern_1\t-\t2.0\n"  # filtered by seq_id
            )
        hits = load_finemo_hits(
            gz_path,
            region_starts=reg_starts,
            crop_offset=50,
            window_width=100,
            allowed_seq_ids={"0"},
        )
        assert list(hits.keys()) == ["0"]
        assert len(hits["0"]) == 1
        assert (hits["0"][0].start, hits["0"][0].end) == (60, 66)
        assert hits["0"][0].motif_name == "pos_pattern_0"

    def test_load_finemo_hits_region_intervals_projects_overlapping_peaks(self, tmp_path):
        regions_npz = tmp_path / "regions.npz"
        np.savez(
            regions_npz,
            peak_id=np.array([0, 1], dtype=np.uint32),
            chr=np.array(["chr1", "chr1"]),
            start=np.array([10000, 10040], dtype=np.int32),
        )
        reg_intervals = load_region_intervals(regions_npz)
        assert reg_intervals == {"0": ("chr1", 10000), "1": ("chr1", 10040)}

        # Hit in hits_unique.tsv.gz is assigned only to peak_id=0,
        # but falls inside both peak 0 [10050, 10150) and peak 1 [10090, 10190).
        gz_path = tmp_path / "hits_unique.tsv.gz"
        with gzip.open(gz_path, "wt") as fh:
            fh.write(
                "chr\tstart\tend\tmotif_name\tstrand\thit_coefficient\tpeak_id\n"
                "chr1\t10100\t10108\tpos_patterns.pattern_1\t+\t2.5\t0\n"
            )
        hits = load_finemo_hits(
            gz_path,
            region_intervals=reg_intervals,
            crop_offset=50,
            window_width=100,
            allowed_seq_ids={"0", "1"},
        )
        assert (hits["0"][0].start, hits["0"][0].end) == (50, 58)
        assert (hits["1"][0].start, hits["1"][0].end) == (10, 18)

    def test_load_attribution_maps_streaming_max_examples_and_crop_width(self, tmp_path):
        attr = np.arange(5 * 4 * 20, dtype=np.float32).reshape(5, 4, 20)
        ohe = np.zeros((5, 4, 20), dtype=np.int8)
        ohe[:, 0, :] = 1
        ohe[:, 0, 5:15] = 0
        ohe[:, 2, 5:15] = 1  # central 10 bp are 'G'
        attr_path = tmp_path / "attr.npz"
        ohe_path = tmp_path / "ohe.npz"
        np.savez_compressed(attr_path, attr)
        np.savez_compressed(ohe_path, ohe)

        maps = load_attribution_maps(
            attr_path, ohe_path, max_examples=2, crop_width=10, warn_projected=False
        )
        assert len(maps) == 2
        assert maps[0].sequence == "G" * 10
        np.testing.assert_allclose(maps[1].attributions, attr[1, :, 5:15])

        from hmmmph.io import load_attribution_batch

        batch = load_attribution_batch(
            attr_path, ohe_path, max_examples=2, crop_width=10, warn_projected=False, chunk_rows=1
        )
        assert batch.attributions.shape == (2, 4, 10)
        assert batch.base_indices.shape == (2, 10)
        assert np.all(batch.base_indices == 2)
        np.testing.assert_allclose(batch.attributions[1], attr[1, :, 5:15])

        # Verify evaluate_annotations matches identically on AttributionBatch
        motif = _gata_motif()
        hits = {
            "0": [Annotation("pos_pattern_0", 2, 6, 1.0, 5.0, "+")],
            "1": [Annotation("pos_pattern_0", 4, 8, 1.0, 4.0, "-")],
        }
        rep_maps = evaluate_annotations(hits, maps, [motif], refit_alpha=True)
        rep_batch = evaluate_annotations(hits, batch, [motif], refit_alpha=True)
        assert np.isclose(
            rep_maps.reconstruction.global_r2_proj, rep_batch.reconstruction.global_r2_proj
        )
        assert np.isclose(
            rep_maps.reconstruction.global_r2_hyp, rep_batch.reconstruction.global_r2_hyp
        )
        assert np.isclose(
            rep_maps.cwm_similarity.weighted_cos_proj, rep_batch.cwm_similarity.weighted_cos_proj
        )
        assert rep_batch.cwm_similarity.empirical_hit_cwms_proj is not None
        assert "pos_pattern_0" in rep_batch.cwm_similarity.empirical_hit_cwms_proj
