"""Benchmark Python, Numba, and length-grouped Numba Viterbi kernels.

Run with:
    uv run python tests/bench_viterbi.py
"""

import timeit

import numpy as np

from hmmmph.viterbi import (
    _precompute_group_best,
    _viterbi_dp,
    _viterbi_dp_grouped,
    make_decoder_params,
)

RNG = np.random.default_rng(0)

SCENARIOS = [
    ("small ", dict(N=500, lengths=[8] * 10)),
    ("medium", dict(N=2000, lengths=[10] * 30)),
    ("mixed ", dict(N=2000, lengths=[8, 10, 12, 14, 16] * 10)),
    ("unique", dict(N=2000, lengths=list(range(8, 57)) + [8])),
    ("large ", dict(N=10000, lengths=[12] * 50)),
]


class DummyMotif:
    def __init__(self, length: int):
        self.length = length


def make_inputs(N: int, lengths: list[int]):
    K = len(lengths)
    scores = RNG.standard_normal((K + 1, N)).astype(np.float64) - 5.0
    alphas = RNG.standard_normal((K, N)).astype(np.float64)
    lengths_arr = np.asarray(lengths, dtype=np.int64)
    log_trans = np.full(K, np.log(0.5 / K), dtype=np.float64)
    log_stay = float(np.log(0.5))
    motifs = [DummyMotif(int(L)) for L in lengths]
    params = make_decoder_params(motifs, trans_motif=np.full(K, 0.5 / K))
    gb_val, gb_mot = _precompute_group_best(
        scores, params.log_trans, params.group_idx_by_motif, params.unique_lengths.shape[0]
    )
    scalar_args = scores, alphas, lengths_arr, log_trans, log_stay
    grouped_args = (
        scores,
        alphas,
        params.lengths,
        params.unique_lengths,
        gb_val,
        gb_mot,
        params.log_stay,
    )
    return scalar_args, grouped_args, params.unique_lengths.shape[0]


def bench(fn, args, repeat: int = 5, number: int = 3) -> float:
    """Return best-of-repeat wall time in milliseconds."""
    times = timeit.repeat(lambda: fn(*args), repeat=repeat, number=number)
    return min(times) / number * 1000


def main():
    header = (
        f"{'scenario':<10}  {'N':>6}  {'K':>4}  {'G':>4}  "
        f"{'scalar-py (ms)':>15}  {'numba (ms)':>12}  {'grouped (ms)':>13}  {'numba/group':>12}"
    )
    print(header)
    print("-" * (len(header) + 2))

    for label, p in SCENARIOS:
        args, grouped_args, G = make_inputs(**p)

        t_scalar = bench(_viterbi_dp.py_func, args)
        _viterbi_dp(*args)
        _viterbi_dp_grouped(*grouped_args)
        t_numba = bench(_viterbi_dp, args)
        t_grouped = bench(_viterbi_dp_grouped, grouped_args)

        print(
            f"{label}  {p['N']:>6}  {len(p['lengths']):>4}  {G:>4}  "
            f"{t_scalar:>15.2f}  {t_numba:>12.3f}  {t_grouped:>13.3f}  "
            f"{t_numba / t_grouped:>11.1f}×"
        )


if __name__ == "__main__":
    main()
