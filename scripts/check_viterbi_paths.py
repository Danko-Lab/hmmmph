"""Check exactness and benchmark the Viterbi decoder paths.

Run with:
    uv run python scripts/check_viterbi_paths.py

The exactness check treats ``_viterbi_dp_scalar`` as the reference and compares
the numpy, compiled numba, grouped, public ``viterbi()``, and reusable
``ViterbiDecoder.decode()`` paths against it.
"""

from __future__ import annotations

import argparse
import sys
import timeit
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hmmmph.types import Annotation, Motif  # noqa: E402
from hmmmph.viterbi import (  # noqa: E402
    _USE_NUMBA,
    ViterbiDecoder,
    _precompute_group_best_motif,
    _precompute_group_best_motif_numba,
    _precompute_group_best_motif_scalar,
    _viterbi_dp,
    _viterbi_dp_grouped,
    _viterbi_dp_grouped_scalar,
    _viterbi_dp_np,
    _viterbi_dp_scalar,
    make_decoder_params,
    viterbi,
)

KernelResult = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]


@dataclass(frozen=True)
class Case:
    name: str
    scores: np.ndarray
    alphas: np.ndarray
    motifs: list[Motif]
    trans_motif: np.ndarray


def make_motifs(lengths: list[int]) -> list[Motif]:
    motifs = []
    for i, length in enumerate(lengths):
        pwm = np.full((4, length), 0.25, dtype=np.float64)
        mean_hyp_contrib = np.ones((4, length), dtype=np.float64)
        motifs.append(
            Motif(name=f"motif_{i}_L{length}", pwm=pwm, mean_hyp_contrib=mean_hyp_contrib)
        )
    return motifs


def make_random_case(name: str, N: int, lengths: list[int], seed: int) -> Case:
    rng = np.random.default_rng(seed)
    K = len(lengths)
    scores = rng.standard_normal((K + 1, N)).astype(np.float64) - 3.0
    scores[-1] = rng.standard_normal(N).astype(np.float64) - 1.0
    alphas = rng.standard_normal((K, N)).astype(np.float64)
    trans_motif = np.full(K, 0.5 / K, dtype=np.float64)
    return Case(name, scores, alphas, make_motifs(lengths), trans_motif)


def make_tie_case() -> Case:
    N = 24
    K = 4
    scores = np.zeros((K + 1, N), dtype=np.float64)
    scores[-1] = -10.0
    alphas = np.ones((K, N), dtype=np.float64)
    return Case("ties", scores, alphas, make_motifs([6] * K), np.full(K, 0.05))


def make_neg_inf_case() -> Case:
    case = make_random_case("neg-inf-candidates", N=48, lengths=[5, 5, 9, 9], seed=11)
    case.scores[:-1, ::3] = -np.inf
    case.scores[0, 7] = -np.inf
    case.scores[1, 7] = -np.inf
    return case


def make_cases() -> list[Case]:
    return [
        make_random_case("shared-length", N=80, lengths=[8] * 12, seed=1),
        make_random_case("mixed-length", N=90, lengths=[5, 7, 7, 11, 11, 13], seed=2),
        make_tie_case(),
        make_neg_inf_case(),
    ]


def scalar_args(case: Case) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    params = make_decoder_params(case.motifs, case.trans_motif)
    return case.scores, case.alphas, params.lengths, params.log_trans, params.log_stay


def grouped_args(
    case: Case,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    params = make_decoder_params(case.motifs, case.trans_motif)
    group_best_motif = _precompute_group_best_motif(case.scores, params)
    return (
        case.scores,
        case.alphas,
        params.lengths,
        params.unique_lengths,
        group_best_motif,
        params.log_trans,
        params.log_stay,
    )


def precompute_args(case: Case) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    params = make_decoder_params(case.motifs, case.trans_motif)
    return (
        case.scores,
        params.log_trans,
        params.group_idx_by_motif,
        params.unique_lengths.shape[0],
    )


def annotations_from_kernel(case: Case, result: KernelResult) -> list[Annotation]:
    starts, ends, mot_idx, ann_alphas, ann_scores, n = result
    order = np.argsort(starts[:n])
    return [
        Annotation(
            motif_name=case.motifs[mot_idx[order[k]]].name,
            start=int(starts[order[k]]),
            end=int(ends[order[k]]),
            alpha=float(ann_alphas[order[k]]),
            log_score=float(ann_scores[order[k]]),
        )
        for k in range(n)
    ]


def assert_kernel_exact(label: str, expected: KernelResult, actual: KernelResult) -> None:
    exp_starts, exp_ends, exp_idx, exp_alphas, exp_scores, exp_n = expected
    act_starts, act_ends, act_idx, act_alphas, act_scores, act_n = actual
    if exp_n != act_n:
        raise AssertionError(f"{label}: n mismatch: expected {exp_n}, got {act_n}")

    checks = [
        ("starts", exp_starts[:exp_n], act_starts[:act_n]),
        ("ends", exp_ends[:exp_n], act_ends[:act_n]),
        ("motif_idx", exp_idx[:exp_n], act_idx[:act_n]),
        ("alphas", exp_alphas[:exp_n], act_alphas[:act_n]),
        ("scores", exp_scores[:exp_n], act_scores[:act_n]),
    ]
    for field, exp, act in checks:
        if not np.array_equal(exp, act, equal_nan=True):
            raise AssertionError(f"{label}: {field} mismatch\nexpected={exp}\nactual={act}")


def assert_annotations_exact(
    label: str,
    expected: list[Annotation],
    actual: list[Annotation],
) -> None:
    if expected != actual:
        raise AssertionError(f"{label}: annotation mismatch\nexpected={expected}\nactual={actual}")


def check_exactness() -> None:
    print(f"numba available: {_USE_NUMBA}")
    print("\nExactness")
    print("-" * 9)

    for case in make_cases():
        reference = _viterbi_dp_scalar(*scalar_args(case))
        expected_anns = annotations_from_kernel(case, reference)

        paths: list[tuple[str, Callable[[], KernelResult]]] = [
            ("numpy", lambda case=case: _viterbi_dp_np(*scalar_args(case))),
            (
                "grouped-python",
                lambda case=case: _viterbi_dp_grouped_scalar(*grouped_args(case)),
            ),
        ]
        if _USE_NUMBA:
            precompute_expected = _precompute_group_best_motif_scalar(*precompute_args(case))
            precompute_actual = _precompute_group_best_motif_numba(*precompute_args(case))
            if not np.array_equal(precompute_expected, precompute_actual):
                raise AssertionError(f"{case.name}: compiled group precompute mismatch")

            paths.extend(
                [
                    ("numba", lambda case=case: _viterbi_dp(*scalar_args(case))),
                    ("grouped-numba", lambda case=case: _viterbi_dp_grouped(*grouped_args(case))),
                ]
            )

        for label, fn in paths:
            assert_kernel_exact(label, reference, fn())

        assert_annotations_exact(
            "viterbi",
            expected_anns,
            viterbi(case.scores, case.alphas, case.motifs, case.trans_motif),
        )
        decoder = ViterbiDecoder(case.motifs, case.trans_motif)
        assert_annotations_exact(
            "ViterbiDecoder.decode",
            expected_anns,
            decoder.decode(case.scores, case.alphas),
        )

        print(f"  {case.name:<18} ok  annotations={len(expected_anns)}")


def bench_ms(fn: Callable[[], object], repeat: int, number: int) -> float:
    times = timeit.repeat(fn, repeat=repeat, number=number)
    return min(times) / number * 1000.0


def benchmark(repeat: int, number: int) -> None:
    cases = [
        make_random_case("small-shared", N=500, lengths=[8] * 10, seed=21),
        make_random_case("medium-shared", N=2_000, lengths=[10] * 50, seed=22),
        make_random_case("medium-mixed", N=2_000, lengths=[8, 10, 12, 14, 16] * 10, seed=23),
        make_random_case("medium-half", N=2_000, lengths=list(range(8, 32)) * 2 + [8, 10], seed=23),
        make_random_case("mostly-unique", N=2_000, lengths=list(range(8, 57)) + [8], seed=25),
        make_random_case("large-shared", N=10_000, lengths=[12] * 50, seed=24),
    ]

    print("\nTimings")
    print("-" * 7)
    header = (
        f"{'case':<16} {'N':>7} {'K':>4} {'G':>3} "
        f"{'scalar':>9} {'numpy':>9} {'group-py':>9} "
        f"{'viterbi':>9} {'decoder':>9}"
    )
    if _USE_NUMBA:
        header += f" {'numba':>9} {'precomp':>9} {'group-nb':>9} {'group-total':>11}"
    print(header)
    print("-" * len(header))

    for case in cases:
        params = make_decoder_params(case.motifs, case.trans_motif)
        s_args = scalar_args(case)
        g_args = grouped_args(case)
        pc_args = (
            case.scores,
            params.log_trans,
            params.group_idx_by_motif,
            params.unique_lengths.shape[0],
        )
        decoder = ViterbiDecoder(case.motifs, case.trans_motif)

        timings = {
            "scalar": bench_ms(lambda: _viterbi_dp_scalar(*s_args), repeat, number),
            "numpy": bench_ms(lambda: _viterbi_dp_np(*s_args), repeat, number),
            "group-py": bench_ms(lambda: _viterbi_dp_grouped_scalar(*g_args), repeat, number),
            "viterbi": bench_ms(
                lambda: viterbi(case.scores, case.alphas, case.motifs, case.trans_motif),
                repeat,
                number,
            ),
            "decoder": bench_ms(lambda: decoder.decode(case.scores, case.alphas), repeat, number),
        }

        if _USE_NUMBA:
            _viterbi_dp(*s_args)
            _viterbi_dp_grouped(*g_args)
            _precompute_group_best_motif_numba(*pc_args)
            timings["numba"] = bench_ms(lambda: _viterbi_dp(*s_args), repeat, number)
            timings["precomp"] = bench_ms(
                lambda: _precompute_group_best_motif_numba(*pc_args),
                repeat,
                number,
            )
            timings["group-nb"] = bench_ms(lambda: _viterbi_dp_grouped(*g_args), repeat, number)
            timings["group-total"] = bench_ms(
                lambda case=case, params=params: _viterbi_dp_grouped(
                    *grouped_args_with_params(case, params)
                ),
                repeat,
                number,
            )

        row = (
            f"{case.name:<16} {case.scores.shape[1]:>7} {len(case.motifs):>4} "
            f"{params.unique_lengths.shape[0]:>3} "
            f"{timings['scalar']:>9.2f} {timings['numpy']:>9.2f} "
            f"{timings['group-py']:>9.2f} {timings['viterbi']:>9.2f} "
            f"{timings['decoder']:>9.2f}"
        )
        if _USE_NUMBA:
            row += (
                f" {timings['numba']:>9.2f} {timings['precomp']:>9.2f} "
                f"{timings['group-nb']:>9.2f} {timings['group-total']:>11.2f}"
            )
        print(row)


def grouped_args_with_params(
    case: Case,
    params,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    group_best_motif = _precompute_group_best_motif(case.scores, params)
    return (
        case.scores,
        case.alphas,
        params.lengths,
        params.unique_lengths,
        group_best_motif,
        params.log_trans,
        params.log_stay,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5, help="timeit repeats per path")
    parser.add_argument("--number", type=int, default=3, help="calls per timing repeat")
    parser.add_argument("--exact-only", action="store_true", help="skip timing benchmarks")
    args = parser.parse_args()

    check_exactness()
    if not args.exact_only:
        benchmark(repeat=args.repeat, number=args.number)


if __name__ == "__main__":
    main()
