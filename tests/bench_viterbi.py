"""Benchmark _viterbi_dp_scalar vs _viterbi_dp_np (numpy) vs _viterbi_dp (numba).

Run with:
    uv run python tests/bench_viterbi.py
"""

import timeit

import numpy as np

from hmmmph.viterbi import _USE_NUMBA, _viterbi_dp, _viterbi_dp_np, _viterbi_dp_scalar

RNG = np.random.default_rng(0)

SCENARIOS = [
    ("small ", dict(N=500, K=10, L=8)),
    ("medium", dict(N=2000, K=30, L=10)),
    ("medium2", dict(N=2000, K=50, L=10)),
    ("medium3", dict(N=2000, K=100, L=10)),
    ("large ", dict(N=10000, K=50, L=12)),
]


def make_inputs(N: int, K: int, L: int):
    scores = RNG.standard_normal((K + 1, N)).astype(np.float64) - 5.0
    alphas = RNG.standard_normal((K, N)).astype(np.float64)
    lengths = np.full(K, L, dtype=np.int64)
    log_trans = np.full(K, np.log(0.5 / K), dtype=np.float64)
    log_stay = float(np.log(0.5))
    return scores, alphas, lengths, log_trans, log_stay


def bench(fn, args, repeat: int = 5, number: int = 3) -> float:
    """Return best-of-repeat wall time in milliseconds."""
    times = timeit.repeat(lambda: fn(*args), repeat=repeat, number=number)
    return min(times) / number * 1000


def main():
    print(f"numba available: {_USE_NUMBA}\n")

    header = f"{'scenario':<10}  {'N':>6}  {'K':>4}  {'scalar-py (ms)':>15}  {'numpy (ms)':>12}  {'np/py':>7}"
    if _USE_NUMBA:
        header += f"  {'numba (ms)':>12}  {'numba/np':>10}  {'numba/py':>10}"
    print(header)
    print("-" * (len(header) + 2))

    for label, p in SCENARIOS:
        args = make_inputs(**p)

        t_scalar = bench(_viterbi_dp_scalar, args)
        t_np = bench(_viterbi_dp_np, args)

        row = (
            f"{label}  {p['N']:>6}  {p['K']:>4}  "
            f"{t_scalar:>15.2f}  {t_np:>12.2f}  {t_scalar / t_np:>6.1f}×"
        )

        if _USE_NUMBA:
            _viterbi_dp(*args)  # warm up JIT
            t_numba = bench(_viterbi_dp, args)
            row += f"  {t_numba:>12.3f}  {t_np / t_numba:>9.1f}×  {t_scalar / t_numba:>9.1f}×"

        print(row)

    if not _USE_NUMBA:
        print("\nInstall numba for compiled timings: uv pip install -e '.[fast]'")


if __name__ == "__main__":
    main()
