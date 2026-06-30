#!/usr/bin/env python3
"""Benchmark emission JIT, decoder packing, and chunked decode throughput on real data.

Example:
    uv run python scripts/benchmark_decode_throughput.py \
        --motifs modisco.h5 --attr attr.npz --ohe ohe.npz \
        --max-sequences 1000 --workers 8 --chunk-sizes 1 8 32 64 128
"""

from __future__ import annotations

import argparse
import time
import timeit
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, TypeVar

import numpy as np

from hmmmph.emission import (
    _USE_NUMBA,
    _score_motif_rows_numpy,
    background_score_track,
    make_emission_params,
    score_matrix,
)
from hmmmph.io import load_attribution_maps, load_motifs, trim_motifs_by_contrib_scores
from hmmmph.params import make_trans_motif
from hmmmph.types import AttributionMap, Motif
from hmmmph.viterbi import ViterbiDecoder

T = TypeVar("T")

_WORKER_DECODER: ViterbiDecoder | None = None
_WORKER_SIGMA2: np.ndarray | None = None
_WORKER_SIGMA2_BG: float | None = None


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _chunks(items: Iterable[T], chunk_size: int) -> list[list[T]]:
    chunk: list[T] = []
    chunks: list[list[T]] = []
    for item in items:
        chunk.append(item)
        if len(chunk) == chunk_size:
            chunks.append(chunk)
            chunk = []
    if chunk:
        chunks.append(chunk)
    return chunks


def _bench_ms(fn, repeat: int, number: int) -> float:
    times = timeit.repeat(fn, repeat=repeat, number=number)
    return min(times) / number * 1000.0


def _time_once(fn) -> tuple[object, float]:
    start = time.perf_counter()
    result = fn()
    return result, (time.perf_counter() - start) * 1000.0


def _score_matrix_numpy_correlate(
    attr_map: AttributionMap,
    motifs: list[Motif],
    sigma2: np.ndarray,
    sigma2_bg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Score emissions with the grouped NumPy backend that uses np.correlate.

    This bypasses the production auto-dispatch so the benchmark can compare
    the serial Numba kernel against the grouped NumPy implementation directly.
    The motif rows are filled by ``_score_motif_rows_numpy``, whose attribution
    inner product uses ``np.correlate`` per channel while sharing sequence-only
    length caches across motifs.
    """
    K = len(motifs)
    N = attr_map.length
    attr = np.asarray(attr_map.attributions, dtype=np.float64)
    base_idx = attr_map.base_indices()
    bg_log_freqs = np.log(np.full(4, 0.25))

    scores = np.full((K + 1, N), -np.inf)
    alphas = np.zeros((K, N))
    sigma2_arr = np.broadcast_to(np.asarray(sigma2, dtype=float), (K,))

    scores[K] = background_score_track(attr, base_idx, bg_log_freqs, sigma2_bg)
    _score_motif_rows_numpy(attr, base_idx, motifs, sigma2_arr, scores, alphas)
    return scores, alphas


def _max_abs_diff_on_finite_shared_entries(
    left: np.ndarray,
    right: np.ndarray,
) -> tuple[float, bool]:
    """Return max absolute difference without subtracting matching infinities."""
    finite_left = np.isfinite(left)
    finite_right = np.isfinite(right)
    finite_masks_match = bool(np.array_equal(finite_left, finite_right))
    shared_finite = finite_left & finite_right
    if not np.any(shared_finite):
        return 0.0, finite_masks_match
    diff = np.abs(left[shared_finite] - right[shared_finite])
    return float(diff.max()), finite_masks_match


def _init_worker(
    motifs: list[Motif],
    trans_motif: np.ndarray,
    sigma2: np.ndarray,
    sigma2_bg: float,
) -> None:
    global _WORKER_DECODER
    global _WORKER_SIGMA2
    global _WORKER_SIGMA2_BG

    _WORKER_DECODER = ViterbiDecoder(motifs, trans_motif)
    _WORKER_SIGMA2 = sigma2
    _WORKER_SIGMA2_BG = sigma2_bg


def _decode_chunk(chunk: list[AttributionMap]) -> tuple[int, int]:
    if _WORKER_DECODER is None or _WORKER_SIGMA2 is None or _WORKER_SIGMA2_BG is None:
        raise RuntimeError("worker was not initialized")

    n_annotations = 0
    for attr_map in chunk:
        anns = _WORKER_DECODER.annotate(
            attr_map,
            sigma2=_WORKER_SIGMA2,
            sigma2_bg=_WORKER_SIGMA2_BG,
        )
        n_annotations += len(anns)
    return len(chunk), n_annotations


def _decode_chunks_sequential(
    attr_maps: list[AttributionMap],
    motifs: list[Motif],
    trans_motif: np.ndarray,
    sigma2: np.ndarray,
    sigma2_bg: float,
    chunk_size: int,
) -> tuple[float, int, int]:
    decoder = ViterbiDecoder(motifs, trans_motif)
    chunks = _chunks(attr_maps, chunk_size)
    start = time.perf_counter()
    n_sequences = 0
    n_annotations = 0
    for chunk in chunks:
        for attr_map in chunk:
            anns = decoder.annotate(attr_map, sigma2=sigma2, sigma2_bg=sigma2_bg)
            n_sequences += 1
            n_annotations += len(anns)
    return time.perf_counter() - start, n_sequences, n_annotations


def _decode_chunks_parallel(
    attr_maps: list[AttributionMap],
    motifs: list[Motif],
    trans_motif: np.ndarray,
    sigma2: np.ndarray,
    sigma2_bg: float,
    workers: int,
    chunk_size: int,
) -> tuple[float, int, int]:
    chunks = _chunks(attr_maps, chunk_size)
    start = time.perf_counter()
    n_sequences = 0
    n_annotations = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(motifs, trans_motif, sigma2, sigma2_bg),
    ) as pool:
        for chunk_n, chunk_annotations in pool.map(_decode_chunk, chunks, chunksize=1):
            n_sequences += chunk_n
            n_annotations += chunk_annotations
    return time.perf_counter() - start, n_sequences, n_annotations


def _benchmark_first_worker(
    attr_maps: list[AttributionMap],
    motifs: list[Motif],
    trans_motif: np.ndarray,
    sigma2: np.ndarray,
    sigma2_bg: float,
) -> tuple[float, float, int, int]:
    """Time process startup, worker init, JIT, and one steady-state follow-up task."""
    first = [attr_maps[0]]
    second = [attr_maps[1 if len(attr_maps) > 1 else 0]]
    first_start = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=1,
        initializer=_init_worker,
        initargs=(motifs, trans_motif, sigma2, sigma2_bg),
    ) as pool:
        _, first_annotations = pool.submit(_decode_chunk, first).result()
        first_seconds = time.perf_counter() - first_start

        second_start = time.perf_counter()
        _, second_annotations = pool.submit(_decode_chunk, second).result()
        second_seconds = time.perf_counter() - second_start

    return first_seconds, second_seconds, first_annotations, second_annotations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark HMMMPH emission/decode throughput on real data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--motifs", required=True, type=Path, help="TF-MoDISco HDF5 file.")
    parser.add_argument("--attr", required=True, type=Path, help="Attribution NPZ file.")
    parser.add_argument("--ohe", required=True, type=Path, help="One-hot sequence NPZ file.")
    parser.add_argument(
        "--pattern-groups",
        nargs="+",
        default=["pos_patterns", "neg_patterns"],
        help="Motif groups to load from the HDF5 file.",
    )
    parser.add_argument("--indices", nargs="+", type=int, default=None)
    parser.add_argument("--max-sequences", type=int, default=200)
    parser.add_argument("--expected-gap", type=float, default=20.0)
    parser.add_argument(
        "--decode-cwm-trim-threshold",
        type=float,
        default=0.3,
        help="Decode-time motif trimming threshold. Use 0.0 for full stored motif widths.",
    )
    parser.add_argument("--sigma2", type=float, default=1.0, help="Shared toy sigma2 for timing.")
    parser.add_argument(
        "--sigma2-bg",
        type=float,
        default=1.0,
        help="Background sigma2 for timing.",
    )
    parser.add_argument("--repeat", type=_positive_int, default=5)
    parser.add_argument("--number", type=_positive_int, default=3)
    parser.add_argument("--workers", type=_positive_int, default=1)
    parser.add_argument("--chunk-sizes", nargs="+", type=_positive_int, default=[1, 8, 32, 128])
    parser.add_argument(
        "--skip-pool",
        action="store_true",
        help="Skip ProcessPoolExecutor chunk-size throughput benchmarks.",
    )
    args = parser.parse_args()

    pattern_groups = tuple(args.pattern_groups)
    indices = np.array(args.indices) if args.indices is not None else None

    load_start = time.perf_counter()
    motifs = load_motifs(args.motifs, pattern_groups=pattern_groups)
    decode_motifs, _, _ = trim_motifs_by_contrib_scores(
        args.motifs,
        motifs,
        threshold=args.decode_cwm_trim_threshold,
        pattern_groups=pattern_groups,
    )
    attr_maps = load_attribution_maps(args.attr, args.ohe, indices=indices)
    if args.max_sequences is not None:
        attr_maps = attr_maps[: args.max_sequences]
    load_seconds = time.perf_counter() - load_start

    if not decode_motifs:
        raise SystemExit("No motifs loaded after trimming/filtering.")
    if not attr_maps:
        raise SystemExit("No attribution maps loaded.")

    sigma2 = np.full(len(decode_motifs), args.sigma2, dtype=np.float64)
    sigma2_bg = float(args.sigma2_bg)
    trans_motif = make_trans_motif(decode_motifs, expected_gap=args.expected_gap)
    lengths = np.array([m.length for m in decode_motifs])
    total_bp = sum(am.length for am in attr_maps)

    emission_params, pack_ms = _time_once(lambda: make_emission_params(decode_motifs))
    decoder, decoder_pack_ms = _time_once(lambda: ViterbiDecoder(decode_motifs, trans_motif))
    first_map = attr_maps[0]

    print(f"numba available: {_USE_NUMBA}")
    print(f"loaded sequences={len(attr_maps)} total_bp={total_bp} load_seconds={load_seconds:.2f}")
    print(
        "motifs "
        f"K={len(decode_motifs)} unique_lengths={np.unique(lengths).size} "
        f"len_min/median/max={lengths.min()}/{np.median(lengths):.1f}/{lengths.max()}"
    )
    print(f"emission_param_pack_ms={pack_ms:.3f}")
    print(f"decoder_init_pack_ms={decoder_pack_ms:.3f}")

    if _USE_NUMBA:
        _, jit_ms = _time_once(
            lambda: score_matrix(
                first_map,
                decode_motifs,
                sigma2,
                sigma2_bg,
                emission_params=emission_params,
            )
        )
        print(f"first_score_matrix_jit_compile_ms={jit_ms:.3f}")

    scores, alphas = score_matrix(
        first_map,
        decode_motifs,
        sigma2,
        sigma2_bg,
        emission_params=emission_params,
    )
    numpy_scores, numpy_alphas = _score_matrix_numpy_correlate(
        first_map,
        decode_motifs,
        sigma2,
        sigma2_bg,
    )
    max_score_diff, score_finite_masks_match = _max_abs_diff_on_finite_shared_entries(
        scores,
        numpy_scores,
    )
    max_alpha_diff, alpha_finite_masks_match = _max_abs_diff_on_finite_shared_entries(
        alphas,
        numpy_alphas,
    )
    emit_uncached_ms = _bench_ms(
        lambda: score_matrix(first_map, decode_motifs, sigma2, sigma2_bg),
        repeat=args.repeat,
        number=args.number,
    )
    emit_cached_ms = _bench_ms(
        lambda: score_matrix(
            first_map,
            decode_motifs,
            sigma2,
            sigma2_bg,
            emission_params=emission_params,
        ),
        repeat=args.repeat,
        number=args.number,
    )
    emit_numpy_correlate_ms = _bench_ms(
        lambda: _score_matrix_numpy_correlate(
            first_map,
            decode_motifs,
            sigma2,
            sigma2_bg,
        ),
        repeat=args.repeat,
        number=args.number,
    )
    viterbi_ms = _bench_ms(
        lambda: decoder.decode(scores, alphas),
        repeat=args.repeat,
        number=args.number,
    )
    full_decode_ms = _bench_ms(
        lambda: decoder.annotate(first_map, sigma2=sigma2, sigma2_bg=sigma2_bg),
        repeat=args.repeat,
        number=args.number,
    )
    print(
        "single_sequence_ms "
        f"emission_uncached={emit_uncached_ms:.3f} "
        f"emission_cached={emit_cached_ms:.3f} "
        f"viterbi={viterbi_ms:.3f} full_decode={full_decode_ms:.3f}"
    )
    print(
        "emission_backend_ms "
        f"auto_uncached={emit_uncached_ms:.3f} "
        f"auto_cached={emit_cached_ms:.3f} "
        f"numpy_correlate={emit_numpy_correlate_ms:.3f} "
        f"score_max_abs_diff={max_score_diff:.3g} "
        f"alpha_max_abs_diff={max_alpha_diff:.3g} "
        f"score_finite_masks_match={score_finite_masks_match} "
        f"alpha_finite_masks_match={alpha_finite_masks_match}"
    )

    if args.workers > 1 and not args.skip_pool:
        first_s, second_s, first_annotations, second_annotations = _benchmark_first_worker(
            attr_maps,
            decode_motifs,
            trans_motif,
            sigma2,
            sigma2_bg,
        )
        print(
            "first_worker "
            f"first_task_wall_s={first_s:.3f} "
            f"second_task_wall_s={second_s:.3f} "
            f"first_annotations={first_annotations} "
            f"second_annotations={second_annotations}"
        )

    print("\nchunk benchmarks")
    print(
        f"{'workers':>7} {'chunk':>7} {'chunks':>7} {'wall_s':>10} "
        f"{'seq/s':>10} {'bp/s':>12} {'anns':>8}"
    )
    print("-" * 72)
    for chunk_size in args.chunk_sizes:
        chunks = _chunks(attr_maps, chunk_size)
        if args.workers == 1 or args.skip_pool:
            wall_s, n_sequences, n_annotations = _decode_chunks_sequential(
                attr_maps,
                decode_motifs,
                trans_motif,
                sigma2,
                sigma2_bg,
                chunk_size,
            )
            workers_label = 1
        else:
            wall_s, n_sequences, n_annotations = _decode_chunks_parallel(
                attr_maps,
                decode_motifs,
                trans_motif,
                sigma2,
                sigma2_bg,
                args.workers,
                chunk_size,
            )
            workers_label = args.workers

        seq_per_s = n_sequences / wall_s if wall_s else 0.0
        bp_per_s = total_bp / wall_s if wall_s else 0.0
        print(
            f"{workers_label:>7} {chunk_size:>7} {len(chunks):>7} "
            f"{wall_s:>10.3f} {seq_per_s:>10.2f} {bp_per_s:>12.2f} {n_annotations:>8}"
        )


if __name__ == "__main__":
    main()
