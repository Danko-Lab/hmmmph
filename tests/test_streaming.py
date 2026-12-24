"""Tests for out-of-core streaming I/O, exact calibration, writers, and CLI streaming."""

from __future__ import annotations

import gzip
from pathlib import Path

import h5py
import numpy as np
import pytest

from hmmmph import (
    Annotation,
    AnnotationWriter,
    AttributionBatch,
    AttributionMap,
    Motif,
    ViterbiDecoder,
    deduplicate_genomic_hits,
    estimate_bg_freqs,
    iter_attribution_batches,
    iter_attribution_batches_from_bigwig,
    load_annotations,
    load_attribution_batch,
    load_attribution_batch_from_bigwig,
    load_fasta_index,
    project_annotations_to_genome,
    sample_bg_windows,
    sample_projected_bg_windows,
    write_annotations,
)
from hmmmph.cli import _build_parser, _run_annotate
from hmmmph.cli.annotate import _resolve_stream_batch_size
from hmmmph.io import (
    GenomicHitCollector,
    peek_npz_shape,
    sample_calibration_from_bigwig,
    sample_calibration_from_npz,
)


def _make_motif(L: int = 8, seed: int = 0, name: str | None = None) -> Motif:
    rng = np.random.default_rng(seed)
    pwm = rng.dirichlet(np.ones(4) * 0.2, size=L).T
    mhc = rng.standard_normal((4, L))
    return Motif(name=name or f"pos_pattern_{seed}", pwm=pwm, mean_hyp_contrib=mhc)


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


def _write_synthetic_h5(path: Path, motifs: list[Motif], n_seqlets: int = 12) -> None:
    rng = np.random.default_rng(42)
    with h5py.File(path, "w") as f:
        grp = f.create_group("pos_patterns")
        for i, m in enumerate(motifs):
            L = m.length
            pg = grp.create_group(f"pattern_{i}")
            pg.create_dataset("sequence", data=m.pwm.T)
            pg.create_dataset("hypothetical_contribs", data=m.mean_hyp_contrib.T)
            pg.create_dataset("contrib_scores", data=m.cwm_contrib.T)
            hyp = m.mean_hyp_contrib.T[None, :, :] + rng.standard_normal((n_seqlets, L, 4)) * 0.2
            pg.create_dataset("seqlets/hypothetical_contribs", data=hyp)


def _write_npz_pair(
    path_attr: Path,
    path_ohe: Path,
    attr_maps: list[AttributionMap],
    *,
    compressed: bool = False,
) -> None:
    n = len(attr_maps)
    N = attr_maps[0].length
    attr_arr = np.stack([am.attributions for am in attr_maps]).astype(np.float32)
    ohe_arr = np.zeros((n, 4, N), dtype=np.int8)
    base_idx = {"A": 0, "C": 1, "G": 2, "T": 3}
    for ex, am in enumerate(attr_maps):
        for pos, b in enumerate(am.sequence):
            ohe_arr[ex, base_idx[b], pos] = 1
    saver = np.savez_compressed if compressed else np.savez
    saver(path_attr, attr_arr)
    saver(path_ohe, ohe_arr)


def _concat_batches(batches: list[AttributionBatch]) -> AttributionBatch:
    return AttributionBatch(
        attributions=np.concatenate([b.attributions for b in batches], axis=0),
        packed_bases=np.concatenate([b.packed_bases for b in batches], axis=0),
        sequence_ids=[sid for b in batches for sid in (b.sequence_ids or [])],
    )


class TestNpzStreaming:
    @pytest.mark.parametrize("compressed", [False, True])
    @pytest.mark.parametrize("projected_only", [True, False])
    def test_iter_matches_load_attribution_batch(self, tmp_path, compressed, projected_only):
        rng = np.random.default_rng(11)
        n, N = 25, 64
        attr = rng.normal(0.0, 0.5, size=(n, 4, N)).astype(np.float32)
        bases = rng.integers(0, 4, size=(n, N))
        ohe = np.zeros((n, 4, N), dtype=np.int8)
        ohe[np.arange(n)[:, None], bases, np.arange(N)[None, :]] = 1

        p_attr = tmp_path / "attr.npz"
        p_ohe = tmp_path / "ohe.npz"
        saver = np.savez_compressed if compressed else np.savez
        saver(p_attr, attr)
        saver(p_ohe, ohe)

        assert peek_npz_shape(p_attr) == (n, 4, N)

        full = load_attribution_batch(
            p_attr,
            p_ohe,
            crop_width=40,
            warn_projected=False,
            projected_only=projected_only,
        )
        batches = list(
            iter_attribution_batches(
                p_attr,
                p_ohe,
                batch_size=7,
                chunk_rows=4,
                crop_width=40,
                warn_projected=False,
                projected_only=projected_only,
            )
        )
        assert [b.n_sequences for b in batches] == [7, 7, 7, 4]
        combined = _concat_batches(batches)
        assert combined.sequence_ids == full.sequence_ids
        np.testing.assert_array_equal(combined.packed_bases, full.packed_bases)
        np.testing.assert_array_equal(combined.attributions, full.attributions)

    def test_iter_with_indices_max_examples_and_empty(self, tmp_path):
        rng = np.random.default_rng(12)
        n, N = 15, 32
        attr = rng.normal(size=(n, 4, N)).astype(np.float32)
        ohe = np.zeros((n, 4, N), dtype=np.int8)
        ohe[np.arange(n)[:, None], rng.integers(0, 4, size=(n, N)), np.arange(N)[None, :]] = 1
        p_attr = tmp_path / "attr.npz"
        p_ohe = tmp_path / "ohe.npz"
        np.savez(p_attr, attr)
        np.savez(p_ohe, ohe)

        idx = np.array([1, 4, 7, 10, 12])
        full = load_attribution_batch(p_attr, p_ohe, indices=idx, projected_only=True)
        batches = list(
            iter_attribution_batches(p_attr, p_ohe, batch_size=2, indices=idx, projected_only=True)
        )
        assert [b.n_sequences for b in batches] == [2, 2, 1]
        combined = _concat_batches(batches)
        assert combined.sequence_ids == full.sequence_ids
        np.testing.assert_array_equal(combined.attributions, full.attributions)

        assert list(iter_attribution_batches(p_attr, p_ohe, batch_size=4, max_examples=0)) == []
        with pytest.raises(ValueError, match="batch_size"):
            list(iter_attribution_batches(p_attr, p_ohe, batch_size=0))

    @pytest.mark.parametrize("compressed", [False, True])
    @pytest.mark.parametrize("projected_only", [True, False])
    @pytest.mark.parametrize("compute_bg_freqs", [True, False])
    def test_sample_calibration_from_npz_bit_exact(
        self, tmp_path, compressed, projected_only, compute_bg_freqs
    ):
        rng = np.random.default_rng(13)
        n, N = 40, 48
        # Use float16 source to confirm float32-cast parity with load_attribution_batch
        attr = rng.normal(size=(n, 4, N)).astype(np.float16)
        ohe = np.zeros((n, 4, N), dtype=np.int8)
        ohe[np.arange(n)[:, None], rng.integers(0, 4, size=(n, N)), np.arange(N)[None, :]] = 1
        p_attr = tmp_path / "attr.npz"
        p_ohe = tmp_path / "ohe.npz"
        saver = np.savez_compressed if compressed else np.savez
        saver(p_attr, attr)
        saver(p_ohe, ohe)

        full = load_attribution_batch(
            p_attr, p_ohe, crop_width=32, warn_projected=False, projected_only=projected_only
        )
        exp_bg = sample_bg_windows(full, max_windows=200, seed=0)
        exp_proj = sample_projected_bg_windows(full, max_windows=200, seed=0)
        exp_freqs = (
            estimate_bg_freqs(full) if compute_bg_freqs else np.full(4, 0.25, dtype=np.float64)
        )

        got_bg, got_proj, got_freqs = sample_calibration_from_npz(
            p_attr,
            p_ohe,
            crop_width=32,
            max_windows=200,
            seed=0,
            chunk_rows=7,
            projected_only=projected_only,
            compute_bg_freqs=compute_bg_freqs,
        )
        np.testing.assert_array_equal(got_bg[0], exp_bg[0])
        np.testing.assert_array_equal(got_proj[0], exp_proj[0])
        np.testing.assert_array_equal(got_freqs, exp_freqs)


class TestBigWigStreaming:
    @pytest.mark.parametrize("projected_only", [True, False])
    def test_iter_bigwig_matches_load(self, tmp_path, projected_only):
        from figwig import write_bigwig

        rng = np.random.default_rng(17)
        chrom_len = 800
        seq = "".join("ACGT"[int(i)] for i in rng.integers(0, 4, size=chrom_len))
        fa = tmp_path / "genome.fa"
        fa.write_text(
            ">chr1\n" + "\n".join(seq[i : i + 50] for i in range(0, chrom_len, 50)) + "\n"
        )
        track = rng.normal(0.0, 0.4, size=chrom_len).astype(np.float32)
        bw = tmp_path / "contrib.bigWig"
        write_bigwig(bw, {"chr1": chrom_len}, ["chr1"], [0], track[None, :], n_jobs=1)

        regions = {str(i): ("chr1", 20 + i * 40) for i in range(15)}
        fai = load_fasta_index(fa)
        full = load_attribution_batch_from_bigwig(
            bw,
            fa,
            regions,
            window_len=36,
            crop_offset=4,
            n_jobs=1,
            projected_only=projected_only,
            fasta_index=fai,
        )
        batches = list(
            iter_attribution_batches_from_bigwig(
                bw,
                fa,
                regions,
                window_len=36,
                crop_offset=4,
                batch_size=4,
                n_jobs=1,
                projected_only=projected_only,
                fasta_index=fai,
            )
        )
        assert [b.n_sequences for b in batches] == [4, 4, 4, 3]
        combined = _concat_batches(batches)
        assert combined.sequence_ids == full.sequence_ids
        np.testing.assert_array_equal(combined.packed_bases, full.packed_bases)
        np.testing.assert_array_equal(combined.attributions, full.attributions)

        with pytest.raises(ValueError, match="batch_size"):
            list(iter_attribution_batches_from_bigwig(bw, fa, regions, window_len=36, batch_size=0))

    @pytest.mark.parametrize("compute_bg_freqs", [True, False])
    def test_sample_calibration_from_bigwig_bit_exact(self, tmp_path, compute_bg_freqs):
        from figwig import write_bigwig

        rng = np.random.default_rng(19)
        chrom_len = 600
        seq_list = ["ACGT"[int(i)] for i in rng.integers(0, 4, size=chrom_len)]
        # Mix in N bases and lowercase letters to verify identical handling
        seq_list[45] = "N"
        seq_list[120] = "N"
        seq_list[200] = "g"
        seq = "".join(seq_list)
        fa = tmp_path / "genome.fa"
        fa.write_text(
            ">chr1\n" + "\n".join(seq[i : i + 50] for i in range(0, chrom_len, 50)) + "\n"
        )
        track = rng.normal(0.0, 0.4, size=chrom_len).astype(np.float32)
        bw = tmp_path / "contrib.bigWig"
        write_bigwig(bw, {"chr1": chrom_len}, ["chr1"], [0], track[None, :], n_jobs=1)

        # Include a clipped region extending past chrom_len and one starting < 0
        regions = {"0": ("chr1", -10), "1": ("chr1", 30), "2": ("chr1", 100), "3": ("chr1", 575)}
        fai = load_fasta_index(fa)
        full = load_attribution_batch_from_bigwig(
            bw,
            fa,
            regions,
            window_len=40,
            crop_offset=4,
            n_jobs=1,
            projected_only=True,
            fasta_index=fai,
        )
        exp_bg = sample_bg_windows(full, max_windows=100, seed=0)
        exp_proj = sample_projected_bg_windows(full, max_windows=100, seed=0)
        exp_freqs = (
            estimate_bg_freqs(full) if compute_bg_freqs else np.full(4, 0.25, dtype=np.float64)
        )

        got_bg, got_proj, got_freqs = sample_calibration_from_bigwig(
            bw,
            fa,
            regions,
            window_len=40,
            crop_offset=4,
            max_windows=100,
            seed=0,
            n_jobs=1,
            compute_bg_freqs=compute_bg_freqs,
            fasta_index=fai,
        )
        np.testing.assert_array_equal(got_bg[0], exp_bg[0])
        np.testing.assert_array_equal(got_proj[0], exp_proj[0])
        np.testing.assert_array_equal(got_freqs, exp_freqs)


class TestIncrementalWritersAndDecoder:
    def test_annotation_writer_matches_write_annotations(self, tmp_path):
        results = [
            (
                "0",
                [
                    Annotation("m0", 10, 18, 2.5, 14.2, "+", 0.98, 0.99),
                    Annotation("m1", 30, 36, 1.8, 8.7, "-", 0.85, 0.91),
                ],
            ),
            ("1", []),
            ("2", [Annotation("m0", 5, 13, 3.1, 19.0, "+", 0.99, 0.995)]),
        ]
        for suffix in (".tsv", ".tsv.gz"):
            for inc_post in (False, True):
                p_bulk = tmp_path / f"bulk_{inc_post}{suffix}"
                p_stream = tmp_path / f"stream_{inc_post}{suffix}"
                write_annotations(p_bulk, results, include_posteriors=inc_post)
                with AnnotationWriter(p_stream, include_posteriors=inc_post) as w:
                    w.write_batch(results[:1])
                    w.write_batch(results[1:])
                    assert w.n_written == 3
                assert load_annotations(p_stream) == load_annotations(p_bulk)

    @pytest.mark.parametrize("mode", ["none", "exact", "same_motif", "any_overlap"])
    def test_genomic_hit_collector_matches_bulk_dedup(self, mode):
        regions = {"0": ("chr1", 100), "1": ("chr1", 100), "2": ("chr1", 104), "3": ("chr2", 500)}
        peaks = {"0": "pk0", "1": "pk1", "2": "pk2", "3": "pk3"}
        results = [
            (
                "0",
                [Annotation("m0", 10, 20, 2.0, 12.0, "+"), Annotation("m1", 12, 22, 1.5, 9.0, "+")],
            ),
            ("1", [Annotation("m0", 10, 20, 2.5, 18.0, "+")]),
            ("2", [Annotation("m0", 14, 24, 1.2, 6.0, "+")]),
            ("3", [Annotation("m0", 5, 15, 3.0, 20.0, "-")]),
        ]
        expected = deduplicate_genomic_hits(
            project_annotations_to_genome(results, regions, crop_offset=2, peak_names=peaks),
            mode=mode,
        )
        collector = GenomicHitCollector(regions, crop_offset=2, peak_names=peaks, mode=mode)
        collector.add_batch(results[:2])
        collector.add_batch(results[2:])
        assert collector.n_raw == 5
        assert collector.finalize() == expected

    @pytest.mark.parametrize("compute_posteriors", [False, True])
    @pytest.mark.parametrize("emission_model", ["gaussian_bayes", "student_t"])
    def test_decoder_annotate_batches_exact_match(
        self, tmp_path, compute_posteriors, emission_model
    ):
        motif = _make_motif(L=8, seed=3)
        maps = [_make_planted_attr_map(motif, planted=20 + i * 2, N=80, seed=i) for i in range(10)]
        p_attr = tmp_path / "attr.npz"
        p_ohe = tmp_path / "ohe.npz"
        _write_npz_pair(p_attr, p_ohe, maps)

        full = load_attribution_batch(p_attr, p_ohe, projected_only=True)
        decoder = ViterbiDecoder([motif], trans_motif=0.02, background_model="two_state")
        kw = dict(
            sigma2=np.array([0.05]),
            sigma2_bg=0.05,
            sigma2_bg_proj=0.05,
            sigma2_bg_quiet=0.01,
            sigma2_bg_quiet_proj=0.01,
            emission_model=emission_model,
            attr_mode="projected",
            alpha_mu=np.array([2.5]),
            alpha_sigma=np.array([1.0]),
            n_workers=2,
            chunk_size=3,
            compute_posteriors=compute_posteriors,
        )
        expected = decoder.annotate_batch(full, **kw)
        streamed = list(
            decoder.annotate_batches(
                iter_attribution_batches(p_attr, p_ohe, batch_size=3, projected_only=True),
                **kw,
            )
        )
        assert streamed == expected


class TestStreamingHelpers:
    def test_resolve_stream_batch_size(self):
        assert _resolve_stream_batch_size(0, 1000, True) is None
        assert _resolve_stream_batch_size(4096, 1000, True) == 4096
        assert _resolve_stream_batch_size(None, 1000, True, is_bigwig=False) == 65536
        assert _resolve_stream_batch_size(None, 1000, True, is_bigwig=True) == 32768
        assert _resolve_stream_batch_size(None, 1000, False, is_bigwig=False) == 16384
        assert _resolve_stream_batch_size(None, 2114, True, is_bigwig=False) < 65536
        assert _resolve_stream_batch_size(None, 2114, True, is_bigwig=True) < 32768
        assert _resolve_stream_batch_size(None, 10000, True) < 10000


class TestCliStreamingZeroDrift:
    @pytest.mark.parametrize("compressed", [False, True])
    @pytest.mark.parametrize("attr_mode", ["projected", "hybrid"])
    def test_cli_annotate_streaming_npz_zero_drift(self, tmp_path, compressed, attr_mode):
        motif = _make_motif(L=8, seed=5)
        h5 = tmp_path / "motifs.h5"
        _write_synthetic_h5(h5, [motif])
        maps = [
            _make_planted_attr_map(motif, planted=30 + (i % 4) * 5, N=100, true_alpha=3.0, seed=i)
            for i in range(18)
        ]
        p_attr = tmp_path / "attr.npz"
        p_ohe = tmp_path / "ohe.npz"
        _write_npz_pair(p_attr, p_ohe, maps, compressed=compressed)

        out_full = tmp_path / "full.tsv"
        out_stream = tmp_path / "stream.tsv"
        parser = _build_parser()

        common = [
            "annotate",
            "--motifs",
            str(h5),
            "--attr",
            str(p_attr),
            "--ohe",
            str(p_ohe),
            "--attr-mode",
            attr_mode,
            "--no-revcomp",
            "--workers",
            "2",
            "--posteriors",
            "--min-occupancy",
            "0.5",
        ]
        _run_annotate(
            parser.parse_args([*common, "--stream-batch-size", "0", "--output", str(out_full)])
        )
        _run_annotate(
            parser.parse_args([*common, "--stream-batch-size", "5", "--output", str(out_stream)])
        )

        # Zero output drift: byte-for-byte identical TSV
        assert out_stream.read_text() == out_full.read_text()
        assert len(load_annotations(out_stream)) == 18

    def test_cli_annotate_streaming_bigwig_zero_drift(self, tmp_path):
        from figwig import write_bigwig

        motif = _make_motif(L=8, seed=8)
        h5 = tmp_path / "motifs.h5"
        _write_synthetic_h5(h5, [motif])

        rng = np.random.default_rng(88)
        chrom_len = 2500
        seq_arr = rng.choice(list("ACGT"), size=chrom_len)
        track = rng.normal(0.0, 0.01, size=chrom_len).astype(np.float32)

        consensus = motif.pwm.argmax(axis=0)
        cwm_proj = motif.cwm_contrib
        starts: list[int] = []
        for k in range(12):
            reg_s = 100 + k * 180
            plant = reg_s + 40
            for j in range(motif.length):
                b = int(consensus[j])
                seq_arr[plant + j] = "ACGT"[b]
                track[plant + j] = float(3.0 * cwm_proj[b, j])
            starts.append(reg_s)
            if k % 3 == 0:
                starts.append(reg_s + 10)

        fa = tmp_path / "ref.fa"
        seq_str = "".join(seq_arr)
        fa.write_text(
            ">chr1\n" + "\n".join(seq_str[i : i + 80] for i in range(0, chrom_len, 80)) + "\n"
        )
        bw = tmp_path / "contrib.bigWig"
        write_bigwig(bw, {"chr1": chrom_len}, ["chr1"], [0], track[None, :], n_jobs=1)

        bed = tmp_path / "regions.bed"
        bed.write_text("".join(f"chr1\t{s}\t{s + 100}\tpk_{i}\n" for i, s in enumerate(starts)))

        parser = _build_parser()
        common = [
            "annotate",
            "--motifs",
            str(h5),
            "--attr-bw",
            str(bw),
            "--fasta",
            str(fa),
            "--regions-bed",
            str(bed),
            "--deduplicate",
            "exact",
            "--no-revcomp",
            "--workers",
            "2",
        ]

        full_tsv = tmp_path / "full_bw.tsv.gz"
        full_genomic = tmp_path / "full_genomic.tsv.gz"
        full_bed = tmp_path / "full_hits.bed.gz"
        stream_tsv = tmp_path / "stream_bw.tsv.gz"
        stream_genomic = tmp_path / "stream_genomic.tsv.gz"
        stream_bed = tmp_path / "stream_hits.bed.gz"

        _run_annotate(
            parser.parse_args(
                [
                    *common,
                    "--stream-batch-size",
                    "0",
                    "--output",
                    str(full_tsv),
                    "--output-genomic",
                    str(full_genomic),
                    "--output-bed",
                    str(full_bed),
                ]
            )
        )
        _run_annotate(
            parser.parse_args(
                [
                    *common,
                    "--stream-batch-size",
                    "4",
                    "--output",
                    str(stream_tsv),
                    "--output-genomic",
                    str(stream_genomic),
                    "--output-bed",
                    str(stream_bed),
                ]
            )
        )

        # Zero output drift across peak-local TSV, genomic TSV, and BED6
        with gzip.open(full_tsv, "rt") as f1, gzip.open(stream_tsv, "rt") as f2:
            assert f2.read() == f1.read()
        with gzip.open(full_genomic, "rt") as f1, gzip.open(stream_genomic, "rt") as f2:
            assert f2.read() == f1.read()
        with gzip.open(full_bed, "rt") as f1, gzip.open(stream_bed, "rt") as f2:
            assert f2.read() == f1.read()

        assert len(load_annotations(stream_tsv)) == len(starts)
        assert sum(len(v) for v in load_annotations(stream_genomic).values()) == 12
