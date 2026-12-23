"""Decoder parameters, two-state transition utilities, and chunked worker execution."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, TypeVar

import numpy as np

from hmmmph.types import Motif

VALID_BACKGROUND_MODELS = ("single", "two_state")

_T = TypeVar("_T")


@dataclass(frozen=True)
class ViterbiDecoderParams:
    """Precomputed transition and motif-length parameters for Viterbi decoding."""

    lengths: np.ndarray
    log_trans: np.ndarray
    log_stay: float
    unique_lengths: np.ndarray
    group_idx_by_motif: np.ndarray


def make_decoder_params(
    motifs: list[Motif],
    trans_motif: float | np.ndarray,
) -> ViterbiDecoderParams:
    """Precompute decoder parameters shared across sequences."""
    K = len(motifs)
    lengths = np.array([m.length for m in motifs], dtype=np.int64)
    trans_arr = np.broadcast_to(np.asarray(trans_motif, dtype=np.float64), (K,))
    if trans_arr.sum() >= 1.0:
        raise ValueError(
            f"sum(trans_motif) = {trans_arr.sum():.4g} must be < 1; "
            "reduce per-motif transition probabilities"
        )

    unique_lengths, group_idx_by_motif = np.unique(lengths, return_inverse=True)
    return ViterbiDecoderParams(
        lengths=lengths,
        log_trans=np.log(trans_arr),
        log_stay=float(np.log(1.0 - trans_arr.sum())),
        unique_lengths=unique_lengths.astype(np.int64, copy=False),
        group_idx_by_motif=group_idx_by_motif.astype(np.int64, copy=False),
    )


def _length_grouping_is_worthwhile(K: int, n_unique_lengths: int) -> bool:
    """Return whether grouped Viterbi should beat the per-motif Numba kernel."""
    return n_unique_lengths * 2 <= K


def _two_state_log_transitions(
    log_trans: np.ndarray,
    log_stay: float,
    expected_quiet_len: float,
    expected_active_len: float,
) -> tuple[np.ndarray, float, float, float, float, float, float]:
    """Compute valid log transitions for the 2-state background Markov chain."""
    if expected_quiet_len <= 1.0:
        raise ValueError(f"expected_quiet_len must be > 1; got {expected_quiet_len}")
    if expected_active_len <= 1.0:
        raise ValueError(f"expected_active_len must be > 1; got {expected_active_len}")

    p_qa = min(0.5, 1.0 / float(expected_quiet_len))
    p_qq = 1.0 - p_qa
    p_aq = min(0.5, 1.0 / float(expected_active_len))
    active_mass = 1.0 - p_aq

    log_active_mass = float(np.log(active_mass))
    log_trans_active = log_trans + log_active_mass
    log_aa = log_stay + log_active_mass

    pi_stat_a = p_qa / (p_qa + p_aq)
    log_init_q = float(np.log(1.0 - pi_stat_a))
    log_init_a = float(np.log(pi_stat_a))
    return (
        log_trans_active,
        float(np.log(p_qq)),
        float(np.log(p_qa)),
        float(np.log(p_aq)),
        float(log_aa),
        log_init_q,
        log_init_a,
    )


def _run_chunked(
    chunk_fn: Callable[[int, int], list[_T]],
    n_seqs: int,
    n_workers: int,
    chunk_size: int,
    progress_cb: Callable[[int], None] | None = None,
) -> list[_T]:
    """Warm up on sequence 0, then execute *chunk_fn* over remaining chunks."""
    first_res = chunk_fn(0, 1)
    if progress_cb is not None:
        progress_cb(1)
    if n_seqs == 1:
        return first_res

    step = max(1, int(chunk_size))
    ranges = [(s, min(s + step, n_seqs)) for s in range(1, n_seqs, step)]
    results: list[_T] = list(first_res)

    if n_workers <= 1:
        for s, e in ranges:
            chunk_out = chunk_fn(s, e)
            results.extend(chunk_out)
            if progress_cb is not None:
                progress_cb(e - s)
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for chunk_out in pool.map(lambda r: chunk_fn(r[0], r[1]), ranges):
                results.extend(chunk_out)
                if progress_cb is not None:
                    progress_cb(len(chunk_out))
    return results
