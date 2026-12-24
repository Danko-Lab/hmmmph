"""Tests for out-of-core streaming I/O, incremental writers, and CLI streaming annotation."""

from __future__ import annotations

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
    iter_attribution_batches,
    iter_attribution_batches_from_bigwig,
    load_annotations,
    load_attribution_batch,
    load_attribution_batch_from_bigwig,
    load_fasta_index,
    project_annotations_to_genome,
    write_annotations,
)
from hmmmph.cli import _build_parser, _run_annotate
from hmmmph.cli.annotate import _resolve_stream_batch_size, _stratified_block_ranges
from hmmmph.io import (
    GenomicHitCollector,
    is_npz_seekable,
    peek_npz_shape,
    sample_attribution_batch_npz,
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
        assert is_npz_seekable(p_attr) is (not compressed)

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

    @pytest.mark.parametrize("projected_only", [True, False])
    def test_sample_attribution_batch_npz_seekable(self, tmp_path, projected_only):
        rng = np.random.default_rng(13)
        n, N = 40, 48
        attr = rng.normal(size=(n, 4, N)).astype(np.float32)
        ohe = np.zeros((n, 4, N), dtype=np.int8)
        ohe[np.arange(n)[:, None], rng.integers(0, 4, size=(n, N)), np.arange(N)[None, :]] = 1
        p_attr = tmp_path / "attr.npz"
        p_ohe = tmp_path / "ohe.npz"
        np.savez(p_attr, attr)
        np.savez(p_ohe, ohe)

        ranges = [(0, 4), (15, 20), (35, 40)]
        expected_idx = np.array([0, 1, 2, 3, 15, 16, 17, 18, 19, 35, 36, 37, 38, 39])
        expected = load_attribution_batch(
            p_attr, p_ohe, indices=expected_idx, crop_width=32, projected_only=projected_only
        )
        sampled = sample_attribution_batch_npz(
            p_attr, p_ohe, ranges, crop_width=32, chunk_rows=3, projected_only=projected_only
        )
        assert sampled.sequence_ids == expected.sequence_ids
        np.testing.assert_array_equal(sampled.packed_bases, expected.packed_bases)
        np.testing.assert_array_equal(sampled.attributions, expected.attributions)

        # Compressed archive is rejected by sample_attribution_batch_npz
        p_attr_c = tmp_path / "attr_c.npz"
        p_ohe_c = tmp_path / "ohe_c.npz"
        np.savez_compressed(p_attr_c, attr)
        np.savez_compressed(p_ohe_c, ohe)
        with pytest.raises(ValueError, match="ZIP_STORED"):
            sample_attribution_batch_npz(p_attr_c, p_ohe_c, ranges)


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
        assert _resolve_stream_batch_size(None, 1000, True) == 32768
        assert _resolve_stream_batch_size(None, 1000, False) == 8192
        # Longer windows automatically scale down batch size to keep byte budget bounded
        assert _resolve_stream_batch_size(None, 2114, True) < 32768
        assert _resolve_stream_batch_size(None, 10000, True) < 5000

    def test_stratified_block_ranges(self):
        assert _stratified_block_ranges(0, 100) == []
        assert _stratified_block_ranges(50, 0) == []
        assert _stratified_block_ranges(50, 100) == [(0, 50)]

        for n_total, target in [(100, 50), (1000, 128), (270_000, 16_384), (73, 17)]:
            ranges = _stratified_block_ranges(n_total, target, n_blocks=64)
            assert sum(e - s for s, e in ranges) == target
            prev_e = -1
            for s, e in ranges:
                assert 0 <= s < e <= n_total
                assert s >= prev_e
                prev_e = e


class TestCliStreamingEndToEnd:
    @pytest.mark.parametrize("compressed", [False, True])
    @pytest.mark.parametrize("attr_mode", ["projected", "hybrid"])
    def test_cli_annotate_streaming_npz(self, tmp_path, compressed, attr_mode):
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
            "--uniform-bg-freqs",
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

        anns_full = load_annotations(out_full)
        anns_stream = load_annotations(out_stream)
        assert len(anns_full) == 18
        assert len(anns_stream) == 18
        for sid in anns_full:
            assert len(anns_stream[sid]) == len(anns_full[sid]) == 1
            assert anns_stream[sid][0].start == anns_full[sid][0].start
            assert anns_stream[sid][0].end == anns_full[sid][0].end
            assert anns_stream[sid][0].posterior_prob is not None
            assert anns_stream[sid][0].motif_occupancy >= 0.5

    def test_cli_annotate_streaming_bigwig_with_genomic_dedup(self, tmp_path):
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
        # Plant 12 motifs along chr1; include overlapping BED regions around several hits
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
                starts.append(reg_s + 10)  # overlapping window containing the exact same motif

        fa = tmp_path / "ref.fa"
        seq_str = "".join(seq_arr)
        fa.write_text(
            ">chr1\n" + "\n".join(seq_str[i : i + 80] for i in range(0, chrom_len, 80)) + "\n"
        )
        bw = tmp_path / "contrib.bigWig"
        write_bigwig(bw, {"chr1": chrom_len}, ["chr1"], [0], track[None, :], n_jobs=1)

        bed = tmp_path / "regions.bed"
        bed.write_text("".join(f"chr1\t{s}\t{s + 100}\tpk_{i}\n" for i, s in enumerate(starts)))

        out_tsv = tmp_path / "stream_bw.tsv.gz"
        out_genomic = tmp_path / "stream_genomic.tsv.gz"
        out_bed = tmp_path / "stream_hits.bed.gz"
        parser = _build_parser()
        _run_annotate(
            parser.parse_args(
                [
                    "annotate",
                    "--motifs",
                    str(h5),
                    "--attr-bw",
                    str(bw),
                    "--fasta",
                    str(fa),
                    "--regions-bed",
                    str(bed),
                    "--stream-batch-size",
                    "4",
                    "--output",
                    str(out_tsv),
                    "--output-genomic",
                    str(out_genomic),
                    "--output-bed",
                    str(out_bed),
                    "--deduplicate",
                    "exact",
                    "--no-revcomp",
                    "--workers",
                    "2",
                    "--verbose",
                ]
            )
        )

        peak_anns = load_annotations(out_tsv)
        assert len(peak_anns) == len(starts)
        genomic_anns = load_annotations(out_genomic)
        # 4 overlapping duplicate windows should collapse to 12 unique genomic hits
        n_genomic_hits = sum(len(v) for v in genomic_anns.values())
        assert n_genomic_hits == 12
        assert out_bed.exists() and out_bed.stat().st_size > 0
