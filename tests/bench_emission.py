"""Benchmark emission scoring, Viterbi-only decode, and full annotation.

Run with:
    uv run python tests/bench_emission.py
"""

from __future__ import annotations

import timeit
from typing import Iterable, TypeVar

import numpy as np

from hmmmph.emission import (
    _LOG2PI,
    _sliding_inner,
    _sliding_sq_sum,
    background_score_track,
    make_emission_params,
    score_matrix,
)
from hmmmph.types import AttributionMap, Motif
from hmmmph.viterbi import ViterbiDecoder

RNG = np.random.default_rng(0)
T = TypeVar("T")

SCENARIOS = [
    ("small-shared", dict(N=500, lengths=[30] * 10)),
    ("medium-shared", dict(N=2000, lengths=[30] * 50)),
    ("medium-mixed", dict(N=2000, lengths=[24, 27, 30, 33, 36] * 10)),
    ("medium-half", dict(N=2000, lengths=list(range(20, 44)) + [30] * 26)),
    ("mostly-unique", dict(N=2000, lengths=list(range(10, 59)) + [30])),
    ("large-shared", dict(N=10000, lengths=[30] * 50)),
]


def make_motif(length: int, idx: int) -> Motif:
    rng = np.random.default_rng(10_000 + idx)
    pwm = rng.dirichlet(np.ones(4) * 2, size=length).T
    cwm = rng.standard_normal((4, length))
    return Motif(name=f"motif_{idx}", pwm=pwm, mean_hyp_contrib=cwm)


def make_attr_map(N: int) -> AttributionMap:
    seq = "".join(RNG.choice(list("ACGT"), size=N))
    attr = RNG.standard_normal((4, N))
    return AttributionMap(sequence=seq, attributions=attr)


def chunks(items: Iterable[T], chunk_size: int) -> list[list[T]]:
    chunk: list[T] = []
    chunks_out: list[list[T]] = []
    for item in items:
        chunk.append(item)
        if len(chunk) == chunk_size:
            chunks_out.append(chunk)
            chunk = []
    if chunk:
        chunks_out.append(chunk)
    return chunks_out


def score_matrix_reference(
    attr_map: AttributionMap,
    motifs: list[Motif],
    sigma2: np.ndarray,
    sigma2_bg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-grouping emission implementation used only for benchmarking."""
    K = len(motifs)
    N = attr_map.length
    attr = attr_map.attributions
    base_idx = attr_map.base_indices()
    bg_log_freqs = np.log(np.full(4, 0.25))

    scores = np.full((K + 1, N), -np.inf)
    alphas = np.zeros((K, N))
    scores[K] = background_score_track(attr, base_idx, bg_log_freqs, sigma2_bg)

    for m, motif in enumerate(motifs):
        L = motif.length
        if L > N:
            continue
        F = motif.mean_hyp_contrib
        F_sq_norm = float((F**2).sum())
        inner = _sliding_inner(attr, F)
        motif_alphas = inner / F_sq_norm
        sq_sum = _sliding_sq_sum(attr, L)
        explained = inner**2 / F_sq_norm
        log_attr = -2.0 * L * (_LOG2PI + np.log(sigma2[m])) - (sq_sum - explained) / (
            2.0 * sigma2[m]
        )
        windows = np.lib.stride_tricks.sliding_window_view(base_idx, L)
        log_seq = np.log(np.clip(motif.pwm, 1e-9, 1.0))[windows, np.arange(L)].sum(axis=1)
        n_valid = N - L + 1
        scores[m, :n_valid] = log_seq + log_attr
        alphas[m, :n_valid] = motif_alphas

    return scores, alphas


def bench(fn, repeat: int = 5, number: int = 3) -> float:
    times = timeit.repeat(fn, repeat=repeat, number=number)
    return min(times) / number * 1000


def bench_chunk_packing() -> None:
    attr_maps = [make_attr_map(500) for _ in range(2000)]
    print("\nToy chunk packing")
    print(f"{'chunk':>7} {'chunks':>7} {'pack-ms':>10} {'maps/ms':>10}")
    print("-" * 39)
    for chunk_size in [1, 8, 32, 128, 512]:
        pack_ms = bench(lambda: chunks(attr_maps, chunk_size), repeat=5, number=10)
        n_chunks = len(chunks(attr_maps, chunk_size))
        print(f"{chunk_size:>7} {n_chunks:>7} {pack_ms:>10.3f} {len(attr_maps) / pack_ms:>10.1f}")


def main() -> None:
    header = (
        f"{'case':<16} {'N':>7} {'K':>4} {'G':>4} "
        f"{'emit-ref':>10} {'emit':>10} {'emit-cached':>12} "
        f"{'emit-speed':>11} {'viterbi':>10} {'decode':>10}"
    )
    print(header)
    print("-" * len(header))

    for label, params in SCENARIOS:
        attr_map = make_attr_map(params["N"])
        motifs = [make_motif(length, i) for i, length in enumerate(params["lengths"])]
        sigma2 = np.linspace(0.5, 2.0, len(motifs))
        sigma2_bg = 1.0
        trans_motif = np.full(len(motifs), 0.5 / len(motifs))
        emission_params = make_emission_params(motifs)
        decoder = ViterbiDecoder(motifs, trans_motif)

        ref_scores, ref_alphas = score_matrix_reference(attr_map, motifs, sigma2, sigma2_bg)
        opt_scores, opt_alphas = score_matrix(
            attr_map,
            motifs,
            sigma2,
            sigma2_bg,
            emission_params=make_emission_params(motifs, pwm_pseudocount=0.0),
            pwm_pseudocount=0.0,
            allow_negative_alpha=True,
        )
        np.testing.assert_allclose(opt_scores, ref_scores, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(opt_alphas, ref_alphas, rtol=1e-12, atol=1e-12)

        t_ref = bench(lambda: score_matrix_reference(attr_map, motifs, sigma2, sigma2_bg))
        t_emit = bench(lambda: score_matrix(attr_map, motifs, sigma2, sigma2_bg))
        t_emit_cached = bench(
            lambda: score_matrix(
                attr_map,
                motifs,
                sigma2,
                sigma2_bg,
                emission_params=emission_params,
            )
        )
        t_viterbi = bench(lambda: decoder.decode(opt_scores, opt_alphas))
        t_decode = bench(lambda: decoder.annotate(attr_map, sigma2=sigma2, sigma2_bg=sigma2_bg))
        unique_lengths = len(set(params["lengths"]))

        print(
            f"{label:<16} {params['N']:>7} {len(motifs):>4} {unique_lengths:>4} "
            f"{t_ref:>10.2f} {t_emit:>10.2f} {t_emit_cached:>12.2f} "
            f"{t_ref / t_emit_cached:>10.2f}x "
            f"{t_viterbi:>10.2f} {t_decode:>10.2f}"
        )

    bench_chunk_packing()


if __name__ == "__main__":
    main()
