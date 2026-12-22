"""
Annotate attribution maps with motifs using Viterbi dynamic programming
over the emission model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hmmmph.types import Annotation, AttributionMap, Motif

try:
    import numba

    _njit = numba.njit(cache=True)
    _USE_NUMBA = True
except ImportError:

    def _njit(fn):  # no-op decorator when numba is not installed
        return fn

    _USE_NUMBA = False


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
    """Precompute decoder parameters shared across sequences.

    This is useful when decoding many attribution maps against the same motif
    collection and transition probabilities. It avoids rebuilding motif lengths,
    transition logs, and length-group indexes for every sequence.
    """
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


def _precompute_group_best_motif_scalar(
    scores: np.ndarray,
    log_trans: np.ndarray,
    group_idx_by_motif: np.ndarray,
    n_groups: int,
) -> np.ndarray:
    """Return best motif index for each length group and start position.

    Ties are resolved with strict ``>`` updates, preserving the original Viterbi
    behavior where the lowest motif index wins among equal motif candidates.
    """
    K = group_idx_by_motif.shape[0]
    N = scores.shape[1]
    group_best_val = np.full((n_groups, N), -np.inf, dtype=np.float64)
    group_best_motif = np.full((n_groups, N), -1, dtype=np.int64)

    for m in range(K):
        g = group_idx_by_motif[m]
        for start in range(N):
            candidate = scores[m, start] + log_trans[m]
            if candidate > group_best_val[g, start]:
                group_best_val[g, start] = candidate
                group_best_motif[g, start] = m

    return group_best_motif


_precompute_group_best_motif_numba = _njit(_precompute_group_best_motif_scalar)


def _precompute_group_best_motif(
    scores: np.ndarray,
    params: ViterbiDecoderParams,
) -> np.ndarray:
    """Return best motif index for each length group and start position."""
    kernel = (
        _precompute_group_best_motif_numba
        if _USE_NUMBA
        else _precompute_group_best_motif_scalar
    )
    return kernel(
        scores,
        params.log_trans,
        params.group_idx_by_motif,
        params.unique_lengths.shape[0],
    )


def _length_grouping_is_worthwhile(K: int, n_unique_lengths: int) -> bool:
    """Return whether grouped Viterbi should beat the per-motif numba kernel.

    Grouping pays a precompute cost over all motifs and starts before reducing
    the DP recurrence from K motif checks to ``n_unique_lengths`` checks. Keep
    dispatch conservative so mostly-unique motif catalogs stay on the original
    per-motif numba path.
    """
    return n_unique_lengths * 2 <= K


def _viterbi_dp_scalar(
    scores: np.ndarray,
    alphas: np.ndarray,
    lengths: np.ndarray,
    log_trans: np.ndarray,
    log_stay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Inner Viterbi DP kernel — operates on arrays only for numba compatibility.

    The K loop inside the position loop is written as explicit scalar iterations
    rather than vectorized numpy operations. numba compiles this to native code;
    for moderate K the scalar loop is faster than numpy overhead on small arrays.

    Parameters
    ----------
    scores:
        Shape (K+1, N). Precomputed log-emission scores; row K is background.
    alphas:
        Shape (K, N). MLE amplitude estimates.
    lengths:
        Shape (K,) int64. Motif lengths.
    log_trans:
        Shape (K,) float64. Log transition probabilities background → motif m.
    log_stay:
        float64. Log probability of staying in background.

    Returns
    -------
    ann_starts, ann_ends, ann_mot_idx, ann_alphas, ann_log_scores : np.ndarray
        Pre-allocated output arrays of length N; valid entries are ``[:n_found]``.
    n_found : int
        Number of annotations written.
    """
    K = lengths.shape[0]
    N = scores.shape[1]
    NEG_INF = -np.inf

    best = np.full(N + 1, NEG_INF)
    best[0] = 0.0
    back = np.full(N + 1, -2, dtype=np.int64)  # -1 background, >=0 motif index

    for end in range(1, N + 1):
        i = end - 1
        best_val = best[end - 1] + log_stay + scores[K, i]
        best_prev = -1

        for m in range(K):
            start_m = end - lengths[m]
            if start_m >= 0:
                c = best[start_m] + log_trans[m] + scores[m, start_m]
                if c > best_val:
                    best_val = c
                    best_prev = m

        best[end] = best_val
        back[end] = best_prev

    # --- Traceback — write into pre-allocated output arrays ---
    ann_starts = np.empty(N, dtype=np.int64)
    ann_ends = np.empty(N, dtype=np.int64)
    ann_mot_idx = np.empty(N, dtype=np.int64)
    ann_alphas = np.empty(N, dtype=np.float64)
    ann_log_scores = np.empty(N, dtype=np.float64)
    n_found = 0

    idx = N
    while idx > 0:
        prev = back[idx]
        if prev == -1:
            idx -= 1
        else:
            m = prev
            start = idx - lengths[m]
            ann_starts[n_found] = start
            ann_ends[n_found] = idx
            ann_mot_idx[n_found] = m
            ann_alphas[n_found] = alphas[m, start]
            ann_log_scores[n_found] = scores[m, start]
            n_found += 1
            idx = start

    return ann_starts, ann_ends, ann_mot_idx, ann_alphas, ann_log_scores, n_found


# Compiled version of _viterbi_dp_scalar; falls back to plain Python without numba.
_viterbi_dp = _njit(_viterbi_dp_scalar)


def _viterbi_dp_grouped_scalar(
    scores: np.ndarray,
    alphas: np.ndarray,
    lengths: np.ndarray,
    unique_lengths: np.ndarray,
    group_best_motif: np.ndarray,
    log_trans: np.ndarray,
    log_stay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Length-grouped Viterbi DP kernel.

    Motifs of the same length share the same ``best[end - L]`` term. The best
    motif per length and start position is precomputed in ``group_best_motif``,
    so the DP scans unique lengths instead of every motif.
    """
    G = unique_lengths.shape[0]
    N = scores.shape[1]
    K = alphas.shape[0]
    NEG_INF = -np.inf

    best = np.full(N + 1, NEG_INF)
    best[0] = 0.0
    back = np.full(N + 1, -2, dtype=np.int64)

    for end in range(1, N + 1):
        i = end - 1
        best_val = best[end - 1] + log_stay + scores[K, i]
        best_prev = -1

        for g in range(G):
            start_g = end - unique_lengths[g]
            if start_g >= 0:
                m = group_best_motif[g, start_g]
                if m >= 0:
                    c = best[start_g] + log_trans[m] + scores[m, start_g]
                    if c > best_val or (best_prev >= 0 and c == best_val and m < best_prev):
                        best_val = c
                        best_prev = m

        best[end] = best_val
        back[end] = best_prev

    ann_starts = np.empty(N, dtype=np.int64)
    ann_ends = np.empty(N, dtype=np.int64)
    ann_mot_idx = np.empty(N, dtype=np.int64)
    ann_alphas = np.empty(N, dtype=np.float64)
    ann_log_scores = np.empty(N, dtype=np.float64)
    n_found = 0

    idx = N
    while idx > 0:
        prev = back[idx]
        if prev == -1:
            idx -= 1
        else:
            m = prev
            start = idx - lengths[m]
            ann_starts[n_found] = start
            ann_ends[n_found] = idx
            ann_mot_idx[n_found] = m
            ann_alphas[n_found] = alphas[m, start]
            ann_log_scores[n_found] = scores[m, start]
            n_found += 1
            idx = start

    return ann_starts, ann_ends, ann_mot_idx, ann_alphas, ann_log_scores, n_found


_viterbi_dp_grouped = _njit(_viterbi_dp_grouped_scalar)


def _viterbi_dp_np(
    scores: np.ndarray,
    alphas: np.ndarray,
    lengths: np.ndarray,
    log_trans: np.ndarray,
    log_stay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Numpy-vectorized Viterbi DP kernel — used when numba is not available.

    The motif update at each position is vectorized over K with numpy fancy
    indexing, avoiding a Python loop over motifs. This is faster than the scalar
    loop in ``_viterbi_dp`` when running as interpreted Python (typically K > 10).
    When numba *is* available, ``_viterbi_dp`` is preferred because numba
    eliminates Python overhead entirely and the scalar loop compiles to
    branchless native code that is 2–5× faster than this numpy path.

    The output format is identical to ``_viterbi_dp``.
    """
    K = lengths.shape[0]
    N = scores.shape[1]
    NEG_INF = -np.inf
    mot_idx = np.arange(K)

    best = np.full(N + 1, NEG_INF)
    best[0] = 0.0
    back = np.full(N + 1, -2, dtype=np.int64)

    for end in range(1, N + 1):
        i = end - 1
        starts_k = end - lengths  # (K,)
        valid = starts_k >= 0
        best_val = float(best[end - 1] + log_stay + scores[K, i])
        best_prev = -1

        if valid.any():
            safe = np.where(valid, starts_k, 0)
            candidates = best[safe] + log_trans + scores[mot_idx, safe]
            masked = np.where(valid, candidates, NEG_INF)
            best_mot_val = float(masked.max())
            if best_mot_val > best_val:
                best_val = best_mot_val
                best_prev = int(masked.argmax())

        best[end] = best_val
        back[end] = best_prev

    # Traceback — same structure as _viterbi_dp
    ann_starts = np.empty(N, dtype=np.int64)
    ann_ends = np.empty(N, dtype=np.int64)
    ann_mot_idx = np.empty(N, dtype=np.int64)
    ann_alphas = np.empty(N, dtype=np.float64)
    ann_log_scores = np.empty(N, dtype=np.float64)
    n_found = 0

    idx = N
    while idx > 0:
        prev = int(back[idx])
        if prev == -1:
            idx -= 1
        else:
            m = prev
            start = idx - int(lengths[m])
            ann_starts[n_found] = start
            ann_ends[n_found] = idx
            ann_mot_idx[n_found] = m
            ann_alphas[n_found] = alphas[m, start]
            ann_log_scores[n_found] = scores[m, start]
            n_found += 1
            idx = start

    return ann_starts, ann_ends, ann_mot_idx, ann_alphas, ann_log_scores, n_found


VALID_BACKGROUND_MODELS = ("single", "two_state")


def _viterbi_dp_two_state_scalar(
    scores: np.ndarray,
    alphas: np.ndarray,
    lengths: np.ndarray,
    log_trans_active: np.ndarray,
    log_qq: float,
    log_qa: float,
    log_aq: float,
    log_aa: float,
    log_init_q: float,
    log_init_a: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Two-state background (``bg_quiet`` + sticky ``bg_active``) semi-Markov Viterbi DP.

    ``scores`` has shape ``(K + 2, N)`` where row ``K`` is ``bg_quiet`` and row
    ``K + 1`` is ``bg_active``. Motif states enter from and exit to ``bg_active``.
    """
    K = lengths.shape[0]
    N = scores.shape[1]
    NEG_INF = -np.inf

    best_q = np.full(N + 1, NEG_INF)
    best_a = np.full(N + 1, NEG_INF)
    best_q[0] = log_init_q
    best_a[0] = log_init_a

    back_q = np.zeros(N + 1, dtype=np.int64)  # 0 = from quiet, 1 = from active
    back_a = np.full(N + 1, -2, dtype=np.int64)  # -2 = from quiet, -1 = from active, >=0 = motif

    for end in range(1, N + 1):
        i = end - 1

        # Quiet background at position i
        q_from_q = best_q[end - 1] + log_qq
        q_from_a = best_a[end - 1] + log_aq
        if q_from_a > q_from_q:
            best_q[end] = q_from_a + scores[K, i]
            back_q[end] = 1
        else:
            best_q[end] = q_from_q + scores[K, i]
            back_q[end] = 0

        # Active background or motif ending at prefix `end`
        a_from_q = best_q[end - 1] + log_qa + scores[K + 1, i]
        a_from_a = best_a[end - 1] + log_aa + scores[K + 1, i]
        if a_from_a >= a_from_q:
            best_val = a_from_a
            best_prev = -1
        else:
            best_val = a_from_q
            best_prev = -2

        for m in range(K):
            start_m = end - lengths[m]
            if start_m >= 0:
                c = best_a[start_m] + log_trans_active[m] + scores[m, start_m]
                if c > best_val:
                    best_val = c
                    best_prev = m

        best_a[end] = best_val
        back_a[end] = best_prev

    ann_starts = np.empty(N, dtype=np.int64)
    ann_ends = np.empty(N, dtype=np.int64)
    ann_mot_idx = np.empty(N, dtype=np.int64)
    ann_alphas = np.empty(N, dtype=np.float64)
    ann_log_scores = np.empty(N, dtype=np.float64)
    n_found = 0

    idx = N
    state = 1 if best_a[N] > best_q[N] else 0
    while idx > 0:
        if state == 0:
            state = back_q[idx]
            idx -= 1
        else:
            prev = back_a[idx]
            if prev == -2:
                state = 0
                idx -= 1
            elif prev == -1:
                state = 1
                idx -= 1
            else:
                m = prev
                start = idx - lengths[m]
                ann_starts[n_found] = start
                ann_ends[n_found] = idx
                ann_mot_idx[n_found] = m
                ann_alphas[n_found] = alphas[m, start]
                ann_log_scores[n_found] = scores[m, start]
                n_found += 1
                idx = start
                state = 1

    return ann_starts, ann_ends, ann_mot_idx, ann_alphas, ann_log_scores, n_found


_viterbi_dp_two_state = _njit(_viterbi_dp_two_state_scalar)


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


class ViterbiDecoder:
    """Reusable Viterbi decoder for a fixed motif set and transition model."""

    def __init__(
        self,
        motifs: list[Motif],
        trans_motif: float | np.ndarray,
        *,
        bg_freqs: np.ndarray | None = None,
        pwm_pseudocount: float = 1.0,
        background_model: str = "single",
        expected_quiet_len: float = 200.0,
        expected_active_len: float = 150.0,
    ):
        if background_model not in VALID_BACKGROUND_MODELS:
            raise ValueError(
                f"background_model must be one of {VALID_BACKGROUND_MODELS}; "
                f"got {background_model!r}"
            )
        self.motifs = motifs
        self.background_model = background_model
        self.expected_quiet_len = float(expected_quiet_len)
        self.expected_active_len = float(expected_active_len)
        self.params = make_decoder_params(motifs, trans_motif)
        from hmmmph.emission import make_emission_params

        self.emission_params = make_emission_params(
            motifs,
            bg_freqs=bg_freqs,
            pwm_pseudocount=pwm_pseudocount,
        )

    def decode(self, scores: np.ndarray, alphas: np.ndarray) -> list[Annotation]:
        """Decode one precomputed score matrix into motif annotations."""
        K = len(self.motifs)
        if K == 0:
            return []

        scores_arr = np.asarray(scores, dtype=np.float64)
        alphas_arr = np.asarray(alphas, dtype=np.float64)

        use_two_state = self.background_model == "two_state" or scores_arr.shape[0] == K + 2
        if use_two_state:
            if scores_arr.shape[0] != K + 2:
                raise ValueError(
                    f"Two-state background decode expects scores shape ({K + 2}, N); "
                    f"got {scores_arr.shape}"
                )
            (
                log_trans_active,
                log_qq,
                log_qa,
                log_aq,
                log_aa,
                log_init_q,
                log_init_a,
            ) = _two_state_log_transitions(
                self.params.log_trans,
                self.params.log_stay,
                self.expected_quiet_len,
                self.expected_active_len,
            )
            _two_kernel = _viterbi_dp_two_state if _USE_NUMBA else _viterbi_dp_two_state_scalar
            starts, ends, mot_idx, ann_alphas, ann_scores, n = _two_kernel(
                scores_arr,
                alphas_arr,
                self.params.lengths,
                log_trans_active,
                log_qq,
                log_qa,
                log_aq,
                log_aa,
                log_init_q,
                log_init_a,
            )
        elif _USE_NUMBA and _length_grouping_is_worthwhile(K, self.params.unique_lengths.shape[0]):
            group_best_motif = _precompute_group_best_motif(scores_arr, self.params)
            starts, ends, mot_idx, ann_alphas, ann_scores, n = _viterbi_dp_grouped(
                scores_arr,
                alphas_arr,
                self.params.lengths,
                self.params.unique_lengths,
                group_best_motif,
                self.params.log_trans,
                self.params.log_stay,
            )
        else:
            _kernel = _viterbi_dp if _USE_NUMBA else _viterbi_dp_np
            starts, ends, mot_idx, ann_alphas, ann_scores, n = _kernel(
                scores_arr,
                alphas_arr,
                self.params.lengths,
                self.params.log_trans,
                self.params.log_stay,
            )

        # Sort by start position (traceback produces annotations in reverse order)
        order = np.argsort(starts[:n])
        return [
            Annotation(
                motif_name=self.motifs[mot_idx[order[k]]].name,
                start=int(starts[order[k]]),
                end=int(ends[order[k]]),
                alpha=float(ann_alphas[order[k]]),
                log_score=float(ann_scores[order[k]]),
                strand=self.motifs[mot_idx[order[k]]].strand,
            )
            for k in range(n)
        ]

    def annotate(
        self,
        attr_map: AttributionMap,
        sigma2: float | np.ndarray = 1.0,
        sigma2_bg: float = 1.0,
        bg_freqs: np.ndarray | None = None,
        filter_negative_alpha: bool = True,
        min_alpha: float = 0.0,
        *,
        seq_weight: float = 1.0,
        pwm_pseudocount: float = 1.0,
        emission_model: str = "gaussian",
        attr_mode: str = "hypothetical",
        alpha_mu: float | np.ndarray | None = None,
        alpha_sigma: float | np.ndarray | None = None,
        student_t_df: float = 4.0,
        hybrid_proj_weight: float = 0.5,
        sigma2_bg_proj: float | None = None,
        sigma2_bg_quiet: float | None = None,
        sigma2_bg_quiet_proj: float | None = None,
    ) -> list[Annotation]:
        """Score and decode one attribution map using the cached decoder params."""
        from hmmmph.emission import score_matrix

        scores, alphas = score_matrix(
            attr_map,
            self.motifs,
            sigma2,
            sigma2_bg,
            bg_freqs,
            emission_params=self.emission_params,
            pwm_pseudocount=pwm_pseudocount,
            seq_weight=seq_weight,
            allow_negative_alpha=not filter_negative_alpha,
            min_alpha=min_alpha,
            emission_model=emission_model,
            attr_mode=attr_mode,
            alpha_mu=alpha_mu,
            alpha_sigma=alpha_sigma,
            student_t_df=student_t_df,
            hybrid_proj_weight=hybrid_proj_weight,
            sigma2_bg_proj=sigma2_bg_proj,
            two_state_bg=(self.background_model == "two_state"),
            sigma2_bg_quiet=sigma2_bg_quiet,
            sigma2_bg_quiet_proj=sigma2_bg_quiet_proj,
        )
        anns = self.decode(scores, alphas)
        if filter_negative_alpha:
            anns = [a for a in anns if a.alpha > 0]
        if min_alpha > 0.0:
            anns = [a for a in anns if a.alpha >= min_alpha]
        return anns


def viterbi(
    scores: np.ndarray,
    alphas: np.ndarray,
    motifs: list[Motif],
    trans_motif: float | np.ndarray,
) -> list[Annotation]:
    """Decode an attribution map via semi-Markov Viterbi.

    Operates on the precomputed log-emission score matrix from
    :func:`~hmmmph.emission.score_matrix`. The state space has one background
    state (emits one position at a time) and K motif states (each consumes
    exactly L_m consecutive positions when entered).

    DP recurrence (log-space) over consumed prefix length ``j``, where ``V[j]``
    is the best log-probability for the first ``j`` positions and ``V[0] = 0``
    is the empty-prefix sentinel:

        V[j] = max(
            V[j-1] + log_stay + scores[K, j-1],
            max_m V[j-L_m] + log_pi_m + scores[m, j-L_m]
        )

    A motif of length ``L_m`` that ends at prefix ``j`` therefore competes
    directly against the background path for the same consumed prefix, rather
    than being combined with an extra background emission at its terminal base.

    Dispatches to the fastest available kernel:

    - **numba** (``[fast]`` extra): ``_viterbi_dp`` — scalar loop compiled to
      native code; ~20–50× faster than pure Python for typical (N, K).
    - **numpy fallback**: ``_viterbi_dp_np`` — vectorized over K with numpy
      fancy indexing; ~10–20× faster than scalar Python for K > ~10.

    Parameters
    ----------
    scores:
        Shape (K+1, N). ``scores[m, i]`` is the log-emission for motif m
        starting at position i; ``scores[K, i]`` is the background
        log-emission at position i.
    alphas:
        Shape (K, N). MLE amplitude estimates from ``score_matrix``.
    motifs:
        List of K motifs.
    trans_motif:
        Background-to-motif transition probability. Either a single float
        (shared across all motifs) or a (K,) array of per-motif probabilities.
        Must satisfy ``sum(trans_motif) < 1``.

    Returns
    -------
    list[Annotation]
        Motif annotations sorted by start position. Empty if no motif
        placement improves over pure background.
    """
    K = len(motifs)
    if K == 0:
        return []

    return ViterbiDecoder(motifs, trans_motif).decode(scores, alphas)


def annotate(
    attr_map: AttributionMap,
    motifs: list[Motif],
    trans_motif: float | np.ndarray,
    sigma2: float | np.ndarray = 1.0,
    sigma2_bg: float = 1.0,
    bg_freqs: np.ndarray | None = None,
    filter_negative_alpha: bool = True,
    min_alpha: float = 0.0,
    *,
    seq_weight: float = 1.0,
    pwm_pseudocount: float = 1.0,
    emission_model: str = "gaussian",
    attr_mode: str = "hypothetical",
    background_model: str = "single",
    alpha_mu: float | np.ndarray | None = None,
    alpha_sigma: float | np.ndarray | None = None,
    student_t_df: float = 4.0,
    hybrid_proj_weight: float = 0.5,
    sigma2_bg_proj: float | None = None,
    sigma2_bg_quiet: float | None = None,
    sigma2_bg_quiet_proj: float | None = None,
    expected_quiet_len: float = 200.0,
    expected_active_len: float = 150.0,
) -> list[Annotation]:
    """Score and decode an attribution map in one call.

    Convenience wrapper that calls :func:`~hmmmph.emission.score_matrix`
    followed by :func:`viterbi`.
    """
    decoder = ViterbiDecoder(
        motifs,
        trans_motif,
        bg_freqs=bg_freqs,
        pwm_pseudocount=pwm_pseudocount,
        background_model=background_model,
        expected_quiet_len=expected_quiet_len,
        expected_active_len=expected_active_len,
    )
    return decoder.annotate(
        attr_map,
        sigma2=sigma2,
        sigma2_bg=sigma2_bg,
        bg_freqs=bg_freqs,
        filter_negative_alpha=filter_negative_alpha,
        min_alpha=min_alpha,
        seq_weight=seq_weight,
        pwm_pseudocount=pwm_pseudocount,
        emission_model=emission_model,
        attr_mode=attr_mode,
        alpha_mu=alpha_mu,
        alpha_sigma=alpha_sigma,
        student_t_df=student_t_df,
        hybrid_proj_weight=hybrid_proj_weight,
        sigma2_bg_proj=sigma2_bg_proj,
        sigma2_bg_quiet=sigma2_bg_quiet,
        sigma2_bg_quiet_proj=sigma2_bg_quiet_proj,
    )
