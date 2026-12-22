"""
Emission score computation: PWM log-scores, CWM sliding inner products, and score
matrix precomputation for all motifs and background.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hmmmph.types import AttributionMap, Motif

_LOG2PI = float(np.log(2.0 * np.pi))
_INV_SQRT2 = 1.0 / math.sqrt(2.0)

VALID_EMISSION_MODELS = ("gaussian", "gaussian_bayes", "student_t")
VALID_ATTR_MODES = ("hypothetical", "projected", "hybrid")

try:
    import numba

    _njit = numba.njit(cache=True, nogil=True)
    _njit_fast = numba.njit(cache=True, nogil=True, fastmath=True)
    _USE_NUMBA = True
except ImportError:

    def _njit(fn):  # no-op decorator when numba is not installed
        return fn

    def _njit_fast(fn):
        return fn

    _USE_NUMBA = False


@dataclass(frozen=True)
class EmissionParams:
    """Packed motif arrays for the optional numba emission kernel.

    The emission score has two kinds of repeated work:

    - motif-specific terms: template dot products, PWM log-scores, template
      norms, and motif lengths;
    - sequence-only terms: squared attribution norms for each length-L window.

    ``EmissionParams`` stores the motif-specific arrays once per decoder. The
    per-sequence squared-window norms are computed separately in
    :func:`_sliding_sq_sums_by_length` and indexed through
    ``group_idx_by_motif``.
    """

    lengths: np.ndarray
    unique_lengths: np.ndarray
    group_idx_by_motif: np.ndarray
    templates: np.ndarray
    contrib_templates: np.ndarray
    log_pwms: np.ndarray
    f_sq_norms: np.ndarray
    c_sq_norms: np.ndarray
    col_hyp_sq: np.ndarray
    col_proj_sq: np.ndarray
    bg_freqs: np.ndarray
    pwm_pseudocount: float
    templates_f32: np.ndarray
    contrib_templates_f32: np.ndarray
    log_pwms_f32: np.ndarray
    log_pwms_t: np.ndarray
    sgemm_motif_order: np.ndarray
    sgemm_bucket_k_offsets: np.ndarray
    sgemm_bucket_L: np.ndarray
    sgemm_bucket_w_offsets: np.ndarray
    sgemm_W_hyp: np.ndarray
    sgemm_W_proj: np.ndarray
    seq_weight_cap_len: float | None = None


def smooth_pwm(
    pwm: np.ndarray,
    bg_freqs: np.ndarray | None = None,
    n_seqlets: int | None = None,
    pseudocount: float = 1.0,
    default_n_seqlets: float = 20.0,
) -> np.ndarray:
    """Apply Dirichlet pseudocount smoothing to a motif PWM.

    Raw TFModisco ``sequence`` arrays are empirical base frequencies across
    seqlets; unobserved bases have exact probability 0, which causes a severe
    ``log(1e-9) ≈ -20.7`` nat cliff under hard clipping. Smoothing shrinks
    towards *bg_freqs* proportionally to ``pseudocount / (n_eff + pseudocount)``.

    Passing ``pseudocount=0.0`` disables smoothing and falls back to clipping at
    ``1e-9``.
    """
    if pseudocount < 0.0:
        raise ValueError(f"pseudocount must be non-negative; got {pseudocount}")

    pwm_arr = np.asarray(pwm, dtype=np.float64)
    if pseudocount == 0.0:
        return np.clip(pwm_arr, 1e-9, 1.0)

    if bg_freqs is None:
        bg = np.full(4, 0.25, dtype=np.float64)
    else:
        bg = np.asarray(bg_freqs, dtype=np.float64)
        bg = bg / bg.sum()

    eff_n = float(n_seqlets) if (n_seqlets is not None and n_seqlets > 0) else default_n_seqlets
    smoothed = (eff_n * np.clip(pwm_arr, 0.0, 1.0) + pseudocount * bg[:, np.newaxis]) / (
        eff_n + pseudocount
    )
    return np.clip(smoothed, 1e-9, 1.0)


def _build_sgemm_buckets(
    lengths: np.ndarray,
    templates_f32: np.ndarray,
    contrib_templates_f32: np.ndarray,
    max_buckets: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition motifs into <= *max_buckets* length buckets for dense float32 SGEMM.

    Uses exact 1-D DP over unique lengths to minimize padded FLOPs plus a small
    per-bucket GEMM launch overhead. Packs each bucket's templates contiguously
    in ``(K_b, 4 * L_b)`` order with column index ``pos * 4 + ch`` so a single
    sequence im2col matrix ``(4 * max_L, N)`` serves every bucket via zero-copy
    row slicing ``X[:4 * L_b]``.
    """
    K = int(lengths.shape[0])
    if K == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    order = np.argsort(lengths, kind="stable").astype(np.int64)
    sorted_L = lengths[order]
    uniq_L, counts = np.unique(sorted_L, return_counts=True)
    U = len(uniq_L)
    B_max = min(max_buckets, U)

    # Prefix counts of motifs per unique length
    pref_cnt = np.zeros(U + 1, dtype=np.int64)
    pref_cnt[1:] = np.cumsum(counts)

    # DP[b][u] = min cost to cover first u unique lengths with b buckets
    # Small launch penalty (equiv to ~8 motif*bp) avoids splitting tiny singleton buckets
    launch_penalty = 8.0
    inf = 1e30
    dp = np.full((B_max + 1, U + 1), inf, dtype=np.float64)
    split = np.zeros((B_max + 1, U + 1), dtype=np.int64)
    dp[0, 0] = 0.0
    for b in range(1, B_max + 1):
        for u in range(b, U + 1):
            L_hi = float(uniq_L[u - 1])
            best_c = inf
            best_p = b - 1
            for p in range(b - 1, u):
                n_m = float(pref_cnt[u] - pref_cnt[p])
                cost = dp[b - 1, p] + n_m * L_hi + launch_penalty
                if cost < best_c:
                    best_c = cost
                    best_p = p
            dp[b, u] = best_c
            split[b, u] = best_p

    best_b = int(np.argmin(dp[1:, U])) + 1
    bounds: list[tuple[int, int]] = []
    cur = U
    for b in range(best_b, 0, -1):
        prev = int(split[b, cur])
        bounds.append((prev, cur))
        cur = prev
    bounds.reverse()

    bucket_k_offsets = np.zeros(best_b + 1, dtype=np.int64)
    bucket_L = np.zeros(best_b, dtype=np.int64)
    bucket_w_offsets = np.zeros(best_b + 1, dtype=np.int64)
    w_hyp_chunks: list[np.ndarray] = []
    w_proj_chunks: list[np.ndarray] = []

    for b_idx, (u0, u1) in enumerate(bounds):
        k0 = int(pref_cnt[u0])
        k1 = int(pref_cnt[u1])
        K_b = k1 - k0
        L_b = int(uniq_L[u1 - 1])
        D_b = 4 * L_b
        bucket_k_offsets[b_idx + 1] = k1
        bucket_L[b_idx] = L_b
        bucket_w_offsets[b_idx + 1] = bucket_w_offsets[b_idx] + K_b * D_b

        wh = np.zeros((K_b, D_b), dtype=np.float32)
        wp = np.zeros((K_b, D_b), dtype=np.float32)
        for r in range(K_b):
            m = int(order[k0 + r])
            L_m = int(lengths[m])
            # Column pos * 4 + ch matches X_im2col layout (4 * max_L, N)
            wh[r, : 4 * L_m] = templates_f32[m, :, :L_m].T.reshape(-1)
            wp[r, : 4 * L_m] = contrib_templates_f32[m, :, :L_m].T.reshape(-1)
        w_hyp_chunks.append(wh.ravel())
        w_proj_chunks.append(wp.ravel())

    return (
        order,
        bucket_k_offsets,
        bucket_L,
        bucket_w_offsets,
        np.ascontiguousarray(np.concatenate(w_hyp_chunks), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(w_proj_chunks), dtype=np.float32),
    )


def _normalize_cap_len(seq_weight_cap_len: float | None) -> float | None:
    """Normalize *seq_weight_cap_len* so ``None`` or ``<= 0`` disables capping."""
    if seq_weight_cap_len is None or seq_weight_cap_len <= 0.0:
        return None
    return float(seq_weight_cap_len)


def make_emission_params(
    motifs: list[Motif],
    bg_freqs: np.ndarray | None = None,
    pwm_pseudocount: float = 1.0,
    seq_weight_cap_len: float | None = None,
) -> EmissionParams:
    """Pack motif templates, smoothed log-PWMs, lengths, and length groups.

    Numba kernels cannot operate on Python ``Motif`` objects, so this converts
    a motif list into dense numeric arrays. Motifs with shorter lengths occupy
    only the leading ``:L`` columns of the packed arrays; padded columns are
    never read because each motif carries its own length.

    When *seq_weight_cap_len* is positive, motifs longer than *seq_weight_cap_len*
    have their log-PWMs interpolated toward ``log(bg_freqs)`` with weight
    ``gamma = seq_weight_cap_len / L``. Because background emits
    ``seq_weight * log(bg_freqs)``, this keeps ``log_pwms <= 0`` (preserving
    exact branch-and-bound lazy PWM scoring) while bounding each motif's net
    sequence LLR to ``seq_weight * (seq_weight_cap_len / L) * (log_pwm - log_bg)``.
    """
    if bg_freqs is None:
        bg = np.full(4, 0.25, dtype=np.float64)
    else:
        bg = np.asarray(bg_freqs, dtype=np.float64)
        bg = bg / bg.sum()
    bg_log = np.log(np.clip(bg, 1e-9, 1.0))
    cap_len = _normalize_cap_len(seq_weight_cap_len)

    K = len(motifs)
    max_len = max((m.length for m in motifs), default=0)
    lengths = np.array([m.length for m in motifs], dtype=np.int64)
    unique_lengths, group_idx_by_motif = np.unique(lengths, return_inverse=True)
    templates = np.zeros((K, 4, max_len), dtype=np.float64)
    contrib_templates = np.zeros((K, 4, max_len), dtype=np.float64)
    log_pwms = np.zeros((K, 4, max_len), dtype=np.float64)
    f_sq_norms = np.zeros(K, dtype=np.float64)
    c_sq_norms = np.zeros(K, dtype=np.float64)
    col_hyp_sq = np.zeros((K, max_len), dtype=np.float64)
    col_proj_sq = np.zeros((K, max_len), dtype=np.float64)

    for m, motif in enumerate(motifs):
        L = motif.length
        templates[m, :, :L] = np.asarray(motif.mean_hyp_contrib, dtype=np.float64)
        contrib_templates[m, :, :L] = np.asarray(motif.cwm_contrib, dtype=np.float64)
        pwm_smooth = smooth_pwm(
            motif.pwm,
            bg_freqs=bg,
            n_seqlets=motif.n_seqlets,
            pseudocount=pwm_pseudocount,
        )
        lp = np.log(pwm_smooth)
        if cap_len is not None and L > cap_len:
            gamma = cap_len / float(L)
            lp = gamma * lp + (1.0 - gamma) * bg_log[:, None]
        log_pwms[m, :, :L] = lp
        col_hyp_sq[m, :L] = (templates[m, :, :L] ** 2).sum(axis=0)
        col_proj_sq[m, :L] = (contrib_templates[m, :, :L] ** 2).sum(axis=0)
        f_sq_norms[m] = float(col_hyp_sq[m, :L].sum())
        c_sq_norms[m] = float(col_proj_sq[m, :L].sum())

    templates_f32 = np.ascontiguousarray(templates, dtype=np.float32)
    contrib_templates_f32 = np.ascontiguousarray(contrib_templates, dtype=np.float32)
    log_pwms_f32 = np.ascontiguousarray(log_pwms, dtype=np.float32)
    log_pwms_t = np.ascontiguousarray(np.transpose(log_pwms, (0, 2, 1)), dtype=np.float64)
    (
        sgemm_order,
        sgemm_k_off,
        sgemm_L,
        sgemm_w_off,
        sgemm_W_hyp,
        sgemm_W_proj,
    ) = _build_sgemm_buckets(lengths, templates_f32, contrib_templates_f32)

    return EmissionParams(
        lengths=lengths,
        unique_lengths=unique_lengths.astype(np.int64, copy=False),
        group_idx_by_motif=group_idx_by_motif.astype(np.int64, copy=False),
        templates=templates,
        contrib_templates=contrib_templates,
        log_pwms=log_pwms,
        f_sq_norms=f_sq_norms,
        c_sq_norms=c_sq_norms,
        col_hyp_sq=col_hyp_sq,
        col_proj_sq=col_proj_sq,
        bg_freqs=bg,
        pwm_pseudocount=float(pwm_pseudocount),
        templates_f32=templates_f32,
        contrib_templates_f32=contrib_templates_f32,
        log_pwms_f32=log_pwms_f32,
        log_pwms_t=log_pwms_t,
        sgemm_motif_order=sgemm_order,
        sgemm_bucket_k_offsets=sgemm_k_off,
        sgemm_bucket_L=sgemm_L,
        sgemm_bucket_w_offsets=sgemm_w_off,
        sgemm_W_hyp=sgemm_W_hyp,
        sgemm_W_proj=sgemm_W_proj,
        seq_weight_cap_len=cap_len,
    )


def _dot4_sliding_f32_scalar(
    c0: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    tmpl_m: np.ndarray,
    L: int,
    n_valid: int,
    out: np.ndarray,
) -> None:
    """Branchless 4-channel float32 sliding dot product (auto-vectorizes to AVX2 FMA)."""
    zero = np.float32(0.0)
    for start in range(n_valid):
        out[start] = zero
    for pos in range(L):
        t0 = tmpl_m[0, pos]
        t1 = tmpl_m[1, pos]
        t2 = tmpl_m[2, pos]
        t3 = tmpl_m[3, pos]
        for start in range(n_valid):
            idx = start + pos
            out[start] += c0[idx] * t0 + c1[idx] * t1 + c2[idx] * t2 + c3[idx] * t3


_dot4_sliding_f32 = _njit_fast(_dot4_sliding_f32_scalar)


def information_content(pwm: np.ndarray) -> np.ndarray:
    """Per-position information content from a PWM.

    Parameters
    ----------
    pwm:
        Shape (4, L). Each column should sum to 1.

    Returns
    -------
    np.ndarray
        Shape (L,), values in [0, 2] bits. Fully conserved positions have
        IC = 2; positions with uniform base frequencies have IC = 0.
    """
    pwm_safe = np.clip(pwm, 1e-9, 1.0)
    entropy = -(pwm_safe * np.log2(pwm_safe)).sum(axis=0)  # (L,)
    return 2.0 - entropy


def template_from_pwm(pwm: np.ndarray) -> np.ndarray:
    """Build an attribution template from a PWM using information content.

    Fallback for when ``Motif.mean_hyp_contrib`` is unavailable.
    Sets ``f[b, j] = IC[j] * pwm[b, j]``, so high-IC positions contribute
    large expected attributions and degenerate positions contribute near zero.

    Parameters
    ----------
    pwm:
        Shape (4, L).

    Returns
    -------
    np.ndarray
        Shape (4, L).
    """
    ic = information_content(pwm)  # (L,)
    return ic[np.newaxis, :] * pwm  # (4, L)


# ---------------------------------------------------------------------------
# Private sliding-window helpers
# ---------------------------------------------------------------------------


def _sliding_inner(attr: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Sliding Frobenius inner product <A_i, F>_F over all valid positions.

    np.correlate(a, v, 'valid') computes the 1-D cross-correlation
    sum_j a[i+j] * v[j] for each offset i where the full window fits,
    which is exactly the per-channel sliding dot product we need.
    Summing over the 4 base channels gives the Frobenius inner product
    between the length-L attribution window and the template.

    Parameters
    ----------
    attr:
        Shape (4, N).
    template:
        Shape (4, L).

    Returns
    -------
    np.ndarray
        Shape (N - L + 1,). Entry i = sum_{b,j} attr[b, i+j] * template[b, j].
    """
    N = attr.shape[1]
    L = template.shape[1]
    out = np.zeros(N - L + 1)
    for ch in range(4):
        out += np.correlate(attr[ch], template[ch], mode="valid")
    return out


def _sliding_sq_sum(attr: np.ndarray, L: int) -> np.ndarray:
    """Sum of squared attribution values in each length-L window.

    Computed in O(N) via the prefix-sum (cumsum) trick. Define the
    per-position squared Frobenius norm s_n = sum_b attr[b, n]^2 and its
    prefix sum C_k = sum_{n=0}^{k-1} s_n with C_0 = 0. Then:

        W_i = s_i + s_{i+1} + ... + s_{i+L-1} = C_{i+L} - C_i

    so every window sum is a single subtraction of two prefix-sum entries,
    giving O(N) total work regardless of L.

    Parameters
    ----------
    attr:
        Shape (4, N).
    L:
        Window length.

    Returns
    -------
    np.ndarray
        Shape (N - L + 1,). Entry i = ||A_i||_F^2.
    """
    sq = (attr**2).sum(axis=0)  # (N,)
    cs = np.concatenate([[0.0], sq.cumsum()])  # prefix sums, length N+1
    return cs[L:] - cs[:-L]


def _sliding_sq_sums_by_length(attr: np.ndarray, unique_lengths: np.ndarray) -> np.ndarray:
    """Squared attribution window sums for every unique motif length.

    The Gaussian residual for motif m at start i needs ``||A_i||_F^2`` for the
    attribution window whose width is ``L_m``. That quantity depends only on
    the sequence and the motif length, not on which motif of that length is
    being scored.

    This helper computes the per-position squared attribution norm once,
    builds one prefix sum, and then fills a dense ``(G, N)`` table where
    ``out[g, i]`` is the squared Frobenius norm of the length
    ``unique_lengths[g]`` attribution window starting at ``i``. Invalid starts
    remain zero and are never read by the scoring kernel.
    """
    N = attr.shape[1]
    sq = (attr**2).sum(axis=0)  # (N,)
    cs = np.empty(N + 1, dtype=np.float64)
    cs[0] = 0.0
    cs[1:] = np.cumsum(sq)

    out = np.zeros((len(unique_lengths), N), dtype=np.float64)
    for g, L_raw in enumerate(unique_lengths):
        L = int(L_raw)
        if L <= N:
            n_valid = N - L + 1
            out[g, :n_valid] = cs[L:] - cs[:-L]
    return out


def _sliding_log_pwm(pwm: np.ndarray, base_indices: np.ndarray) -> np.ndarray:
    """Sliding sum of log-PWM scores over all valid positions.

    Two numpy tricks make this fully vectorized with no Python loop:

    1. ``sliding_window_view(base_indices, L)`` returns a zero-copy strided
       view of shape ``(N-L+1, L)`` where ``windows[i, j] = base_indices[i+j]``
       — every length-L window of base indices, stacked as rows.

    2. ``log_pwm[windows, np.arange(L)]`` is 2-D fancy indexing: for each
       ``(i, j)`` it selects ``log_pwm[base_indices[i+j], j]``, i.e. the
       log probability of the observed base at motif column j. The result has
       shape ``(N-L+1, L)`` and summing over axis 1 gives one score per window.

    Parameters
    ----------
    pwm:
        Shape (4, L).
    base_indices:
        Integer array of shape (N,) with values in [0, 3].

    Returns
    -------
    np.ndarray
        Shape (N - L + 1,). Entry i = sum_j log(pwm[base_indices[i+j], j]).
    """
    L = pwm.shape[1]
    log_pwm = np.log(np.clip(pwm, 1e-9, 1.0))  # (4, L)
    windows = np.lib.stride_tricks.sliding_window_view(base_indices, L)  # (N-L+1, L)
    return log_pwm[windows, np.arange(L)].sum(axis=1)


def _sliding_log_pwm_from_windows(
    pwm: np.ndarray,
    windows: np.ndarray,
    *,
    bg_freqs: np.ndarray | None = None,
    n_seqlets: int | None = None,
    pwm_pseudocount: float = 0.0,
) -> np.ndarray:
    """Sliding sum of log-PWM scores using precomputed base-index windows."""
    L = pwm.shape[1]
    pwm_smooth = smooth_pwm(
        pwm,
        bg_freqs=bg_freqs,
        n_seqlets=n_seqlets,
        pseudocount=pwm_pseudocount,
    )
    log_pwm = np.log(pwm_smooth)  # (4, L)
    return log_pwm[windows, np.arange(L)].sum(axis=1)


def _motif_score_track_cached(
    attr: np.ndarray,
    base_windows: np.ndarray,
    sq_sum: np.ndarray,
    motif: Motif,
    sigma2: float,
    *,
    bg_freqs: np.ndarray | None = None,
    pwm_pseudocount: float = 1.0,
    seq_weight: float = 1.0,
    seq_weight_cap_len: float | None = None,
    allow_negative_alpha: bool = False,
    min_alpha: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Motif score track using per-length sequence caches."""
    F = motif.mean_hyp_contrib  # (4, L)
    L = F.shape[1]
    n_valid = attr.shape[1] - L + 1

    F_sq_norm = float((F**2).sum())  # ||F||_F^2
    if F_sq_norm <= 0.0:
        return np.full(n_valid, -np.inf, dtype=np.float64), np.zeros(n_valid, dtype=np.float64)

    # <A_i, F>_F for every valid start position
    inner = _sliding_inner(attr, F)  # (N-L+1,)

    # MLE alpha at each position
    alphas = inner / F_sq_norm  # (N-L+1,)

    # Gaussian log-likelihood at MLE alpha: normalization + residual term
    explained = inner**2 / F_sq_norm  # (N-L+1,)
    log_attr = -2.0 * L * (_LOG2PI + np.log(sigma2)) - (sq_sum - explained) / (2.0 * sigma2)

    # Log-PWM sequence score
    if seq_weight != 0.0:
        log_seq = _sliding_log_pwm_from_windows(
            motif.pwm,
            base_windows,
            bg_freqs=bg_freqs,
            n_seqlets=motif.n_seqlets,
            pwm_pseudocount=pwm_pseudocount,
        )  # (N-L+1,)
        cap_len = _normalize_cap_len(seq_weight_cap_len)
        if cap_len is not None and L > cap_len:
            bg_arr = (
                np.full(4, 0.25, dtype=np.float64)
                if bg_freqs is None
                else np.asarray(bg_freqs, dtype=np.float64)
            )
            bg_arr = bg_arr / bg_arr.sum()
            bg_log = np.log(np.clip(bg_arr, 1e-9, 1.0))
            log_bg_win = bg_log[base_windows].sum(axis=1)
            gamma = cap_len / float(L)
            log_seq = gamma * log_seq + (1.0 - gamma) * log_bg_win
        scores = seq_weight * log_seq + log_attr
    else:
        scores = log_attr

    # Enforce amplitude constraints inside the emission matrix so invalid
    # (negative or sub-threshold) placements cannot shadow valid motifs in DP.
    if not allow_negative_alpha:
        scores = np.where(alphas > 0.0, scores, -np.inf)
    if min_alpha > 0.0:
        scores = np.where(alphas >= min_alpha, scores, -np.inf)

    return scores, alphas


def _score_matrix_numba_kernel_scalar(
    attr: np.ndarray,
    base_idx: np.ndarray,
    lengths: np.ndarray,
    group_idx_by_motif: np.ndarray,
    templates: np.ndarray,
    log_pwms: np.ndarray,
    f_sq_norms: np.ndarray,
    sq_sums_by_length: np.ndarray,
    sigma2_arr: np.ndarray,
    scores: np.ndarray,
    alphas: np.ndarray,
    log2pi: float,
    seq_weight: float,
    allow_negative_alpha: bool,
    min_alpha: float,
) -> None:
    """Fill motif rows using explicit scalar loops for numba compilation.

    The kernel does only motif-specific work:

    1. compute ``<A_i, F_m>`` for each motif/start;
    2. accumulate the motif PWM log-score for the observed sequence;
    3. combine those with the precomputed sequence-only ``||A_i||^2`` table;
    4. enforce amplitude constraints (positive alpha and optional min_alpha)
       directly in the score matrix before Viterbi DP.

    ``sq_sums_by_length[group_idx_by_motif[m], start]`` supplies
    ``||A_i||^2`` for the motif's length, avoiding redundant square/add work
    across motifs that share a length.
    """
    K = lengths.shape[0]
    N = attr.shape[1]

    for m in range(K):
        L = lengths[m]
        if L > N:
            continue

        f_sq_norm = f_sq_norms[m]
        if f_sq_norm <= 0.0:
            continue

        sigma2_m = sigma2_arr[m]
        norm = -2.0 * L * (log2pi + np.log(sigma2_m))
        n_valid = N - L + 1

        for start in range(n_valid):
            inner = 0.0
            log_seq = 0.0

            for pos in range(L):
                base = base_idx[start + pos]
                log_seq += log_pwms[m, base, pos]

                for ch in range(4):
                    attr_val = attr[ch, start + pos]
                    inner += attr_val * templates[m, ch, pos]

            alpha = inner / f_sq_norm
            alphas[m, start] = alpha

            if (not allow_negative_alpha and alpha <= 0.0) or (
                min_alpha > 0.0 and alpha < min_alpha
            ):
                continue

            explained = inner * inner / f_sq_norm
            sq_sum = sq_sums_by_length[group_idx_by_motif[m], start]
            scores[m, start] = seq_weight * log_seq + norm - (sq_sum - explained) / (2.0 * sigma2_m)


_score_matrix_numba_kernel = _njit(_score_matrix_numba_kernel_scalar)


def _score_motif_rows_numpy(
    attr: np.ndarray,
    base_idx: np.ndarray,
    motifs: list[Motif],
    sigma2_arr: np.ndarray,
    scores: np.ndarray,
    alphas: np.ndarray,
    *,
    bg_freqs: np.ndarray | None = None,
    pwm_pseudocount: float = 1.0,
    seq_weight: float = 1.0,
    seq_weight_cap_len: float | None = None,
    allow_negative_alpha: bool = False,
    min_alpha: float = 0.0,
) -> None:
    """Fill motif rows with the grouped NumPy implementation."""
    N = attr.shape[1]

    motif_indices_by_length: dict[int, list[int]] = {}
    for m, motif in enumerate(motifs):
        if motif.length <= N:
            motif_indices_by_length.setdefault(motif.length, []).append(m)

    for L, motif_indices in motif_indices_by_length.items():
        n_valid = N - L + 1
        base_windows = np.lib.stride_tricks.sliding_window_view(base_idx, L)
        sq_sum = _sliding_sq_sum(attr, L)
        for m in motif_indices:
            s, a = _motif_score_track_cached(
                attr,
                base_windows,
                sq_sum,
                motifs[m],
                float(sigma2_arr[m]),
                bg_freqs=bg_freqs,
                pwm_pseudocount=pwm_pseudocount,
                seq_weight=seq_weight,
                seq_weight_cap_len=seq_weight_cap_len,
                allow_negative_alpha=allow_negative_alpha,
                min_alpha=min_alpha,
            )
            scores[m, :n_valid] = s
            alphas[m, :n_valid] = a


# ---------------------------------------------------------------------------
# Public emission functions
# ---------------------------------------------------------------------------


def motif_score_track(
    attr: np.ndarray,
    base_indices: np.ndarray,
    motif: Motif,
    sigma2: float,
    *,
    bg_freqs: np.ndarray | None = None,
    pwm_pseudocount: float = 1.0,
    seq_weight: float = 1.0,
    seq_weight_cap_len: float | None = None,
    allow_negative_alpha: bool = False,
    min_alpha: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian log-emission scores and MLE amplitudes for all valid starting positions.

    Uses vector (hypothetical attribution) mode: all 4 channels contribute to
    the emission. The Gaussian log-likelihood plugs in the closed-form MLE
    ``alpha_hat``:

        alpha_hat_i = <A_i, F>_F / ||F||_F^2

        log p(A_i | motif, sigma2) = -2L * log(2*pi*sigma2)
                                      - (||A_i||^2 - <A_i,F>^2/||F||^2) / (2*sigma2)

    By default ``allow_negative_alpha=False`` masks positions with
    ``alpha_hat <= 0`` (and any position with ``alpha_hat < min_alpha`` when
    ``min_alpha > 0``) to ``-inf`` so anti-correlated or sub-threshold
    placements cannot shadow valid motifs during Viterbi decoding.

    Parameters
    ----------
    attr:
        Shape (4, N) attribution array, all four channels (including
        hypothetical attributions for non-observed bases).
    base_indices:
        Shape (N,) integer array of observed base indices.
    motif:
        Motif whose ``mean_hyp_contrib`` is used as template F.
    sigma2:
        Gaussian noise variance for this motif.
    bg_freqs:
        Optional shape (4,) background base frequencies used for PWM
        pseudocount smoothing. Defaults to uniform (0.25).
    pwm_pseudocount:
        Dirichlet pseudocount added to motif PWMs before taking logs.
        Default 1.0; set to 0.0 for legacy ``1e-9`` clipping.
    seq_weight:
        Multiplier on the sequence log-PWM term. Default 1.0; set to 0.0 for
        attribution-only scoring.
    allow_negative_alpha:
        If False (default), positions with ``alpha <= 0`` receive ``-inf``.
    min_alpha:
        If > 0, positions with ``alpha < min_alpha`` receive ``-inf``.

    Returns
    -------
    scores:
        Shape (N - L + 1,). Gaussian log-emission + weighted PWM log-score
        at MLE alpha for each start position.
    alphas:
        Shape (N - L + 1,). MLE amplitude estimate for each start position.
    """
    if seq_weight < 0.0:
        raise ValueError(f"seq_weight must be non-negative; got {seq_weight}")
    L = motif.mean_hyp_contrib.shape[1]
    base_windows = np.lib.stride_tricks.sliding_window_view(base_indices, L)
    sq_sum = _sliding_sq_sum(attr, L)
    return _motif_score_track_cached(
        attr,
        base_windows,
        sq_sum,
        motif,
        sigma2,
        bg_freqs=bg_freqs,
        pwm_pseudocount=pwm_pseudocount,
        seq_weight=seq_weight,
        seq_weight_cap_len=seq_weight_cap_len,
        allow_negative_alpha=allow_negative_alpha,
        min_alpha=min_alpha,
    )


def _resolve_attr_weights(attr_mode: str, hybrid_proj_weight: float) -> tuple[float, float]:
    """Return ``(w_proj, w_hyp)`` channel weights for *attr_mode*."""
    if attr_mode not in VALID_ATTR_MODES:
        raise ValueError(f"attr_mode must be one of {VALID_ATTR_MODES}; got {attr_mode!r}")
    if attr_mode == "hypothetical":
        return 0.0, 1.0
    if attr_mode == "projected":
        return 1.0, 0.0
    if not (0.0 < hybrid_proj_weight < 1.0):
        raise ValueError(f"hybrid_proj_weight must be strictly in (0, 1); got {hybrid_proj_weight}")
    return float(hybrid_proj_weight), 1.0 - float(hybrid_proj_weight)


def _log_norm_cdf_scalar(z: float) -> float:
    """Numerically stable log standard-normal CDF ``log Phi(z)``."""
    if z >= 8.5:
        return 0.0
    if z >= -6.0:
        return math.log(0.5 * math.erfc(-z * _INV_SQRT2))
    inv_z2 = 1.0 / (z * z)
    series = 1.0 - inv_z2 * (1.0 - 3.0 * inv_z2 * (1.0 - 5.0 * inv_z2))
    return -0.5 * z * z - 0.5 * _LOG2PI - math.log(-z) + math.log(series)


_log_norm_cdf = _njit(_log_norm_cdf_scalar)


def _student_t_const_scalar(nu: float, dof: float, s0_sq: float) -> float:
    """Exact per-position multivariate Student-t log normalization constant."""
    return (
        math.lgamma(0.5 * (nu + dof))
        - math.lgamma(0.5 * nu)
        - 0.5 * dof * math.log(nu * math.pi * s0_sq)
    )


_student_t_const = _njit(_student_t_const_scalar)


def _background_track_gaussian_bayes(
    hyp_sq: np.ndarray,
    obs_sq: np.ndarray,
    base_indices: np.ndarray,
    bg_log_freqs: np.ndarray,
    sigma2_hyp: float,
    sigma2_proj: float,
    w_proj: float,
    w_hyp: float,
    seq_weight: float,
) -> np.ndarray:
    """Per-position background log-emission for ``gaussian_bayes`` (3-DOF hyp / 1-DOF proj)."""
    log_attr = np.zeros_like(hyp_sq, dtype=np.float64)
    if w_hyp > 0.0:
        log_attr += w_hyp * (-1.5 * (_LOG2PI + math.log(sigma2_hyp)) - hyp_sq / (2.0 * sigma2_hyp))
    if w_proj > 0.0:
        log_attr += w_proj * (
            -0.5 * (_LOG2PI + math.log(sigma2_proj)) - obs_sq / (2.0 * sigma2_proj)
        )
    if seq_weight == 0.0:
        return log_attr
    return seq_weight * bg_log_freqs[base_indices] + log_attr


def _background_track_student_t(
    hyp_sq: np.ndarray,
    obs_sq: np.ndarray,
    base_indices: np.ndarray,
    bg_log_freqs: np.ndarray,
    s0_sq_hyp: float,
    s0_sq_proj: float,
    nu: float,
    w_proj: float,
    w_hyp: float,
    seq_weight: float,
) -> np.ndarray:
    """Per-position normalized multivariate Student-t background log-emission."""
    log_attr = np.zeros_like(hyp_sq, dtype=np.float64)
    if w_hyp > 0.0:
        c_hyp = _student_t_const_scalar(nu, 3.0, s0_sq_hyp)
        log_attr += w_hyp * (c_hyp - 0.5 * (nu + 3.0) * np.log1p(hyp_sq / (nu * s0_sq_hyp)))
    if w_proj > 0.0:
        c_proj = _student_t_const_scalar(nu, 1.0, s0_sq_proj)
        log_attr += w_proj * (c_proj - 0.5 * (nu + 1.0) * np.log1p(obs_sq / (nu * s0_sq_proj)))
    if seq_weight == 0.0:
        return log_attr
    return seq_weight * bg_log_freqs[base_indices] + log_attr


def _score_matrix_gaussian_bayes_scalar(
    attr: np.ndarray,
    obs_attr: np.ndarray,
    hyp_sq: np.ndarray,
    obs_sq: np.ndarray,
    base_idx: np.ndarray,
    lengths: np.ndarray,
    templates: np.ndarray,
    contrib_templates: np.ndarray,
    log_pwms: np.ndarray,
    f_sq_norms: np.ndarray,
    c_sq_norms: np.ndarray,
    alpha_mu: np.ndarray,
    alpha_sigma: np.ndarray,
    sigma2_hyp: float,
    sigma2_proj: float,
    w_proj: float,
    w_hyp: float,
    seq_weight: float,
    allow_negative_alpha: bool,
    min_alpha: float,
    scores: np.ndarray,
    alphas: np.ndarray,
) -> None:
    """Exact shared-variance marginal log-emission under ``alpha ~ N_+(mu_m, tau_m^2)``.

    Uses loop interchange (``pos`` outer, ``start`` inner) over contiguous
    channel slices so LLVM auto-vectorizes the 4-channel dot products across
    adjacent start positions in L1 cache.
    """
    K = lengths.shape[0]
    N = attr.shape[1]
    inv_s2_hyp = 1.0 / sigma2_hyp
    inv_s2_proj = 1.0 / sigma2_proj
    norm_hyp_1 = -1.5 * (_LOG2PI + math.log(sigma2_hyp))
    norm_proj_1 = -0.5 * (_LOG2PI + math.log(sigma2_proj))
    neg_inf = -np.inf

    # Prefix sums of per-position squared norms for O(1) window norms
    cs_hyp = np.empty(N + 1, dtype=np.float64)
    cs_proj = np.empty(N + 1, dtype=np.float64)
    cs_hyp[0] = 0.0
    cs_proj[0] = 0.0
    for i in range(N):
        cs_hyp[i + 1] = cs_hyp[i] + hyp_sq[i]
        cs_proj[i + 1] = cs_proj[i] + obs_sq[i]

    # Contiguous channel slices (fit in L1 cache for typical N ~ 1000)
    a0 = attr[0]
    a1 = attr[1]
    a2 = attr[2]
    a3 = attr[3]

    # Pre-split observed attribution into 4 contiguous channel arrays so
    # projected dot products also vectorize cleanly without indirect indexing.
    p0 = np.zeros(N, dtype=np.float64)
    p1 = np.zeros(N, dtype=np.float64)
    p2 = np.zeros(N, dtype=np.float64)
    p3 = np.zeros(N, dtype=np.float64)
    if w_proj > 0.0:
        for i in range(N):
            b = base_idx[i]
            v = obs_attr[i]
            if b == 0:
                p0[i] = v
            elif b == 1:
                p1[i] = v
            elif b == 2:
                p2[i] = v
            else:
                p3[i] = v

    # L1-resident scratch buffers reused across all K motifs
    inner_hyp_buf = np.empty(N, dtype=np.float64)
    inner_proj_buf = np.empty(N, dtype=np.float64)
    log_seq_buf = np.empty(N, dtype=np.float64)
    use_hyp = w_hyp > 0.0
    use_proj = w_proj > 0.0
    use_seq = seq_weight > 0.0

    for m in range(K):
        L = lengths[m]
        if L > N:
            continue

        f_sq = f_sq_norms[m]
        c_sq = c_sq_norms[m]
        if (use_hyp and f_sq <= 0.0) or (use_proj and c_sq <= 0.0):
            for start in range(N - L + 1):
                scores[m, start] = neg_inf
                alphas[m, start] = 0.0
            continue

        e_prec = w_hyp * f_sq * inv_s2_hyp + w_proj * c_sq * inv_s2_proj
        if e_prec <= 0.0:
            for start in range(N - L + 1):
                scores[m, start] = neg_inf
                alphas[m, start] = 0.0
            continue

        mu_m = alpha_mu[m]
        tau_m = alpha_sigma[m]
        inv_tau2 = 1.0 / (tau_m * tau_m)
        v_post = 1.0 / (e_prec + inv_tau2)
        inv_v_post = e_prec + inv_tau2
        inv_sqrt_v_post = math.sqrt(inv_v_post)
        prior_const = (
            0.5 * math.log(v_post * inv_tau2)
            - 0.5 * mu_m * mu_m * inv_tau2
            - _log_norm_cdf(mu_m / tau_m)
        )
        bg_norm_window = L * (w_hyp * norm_hyp_1 + w_proj * norm_proj_1)
        mu_inv_tau2 = mu_m * inv_tau2
        w_hyp_inv_s2 = w_hyp * inv_s2_hyp
        w_proj_inv_s2 = w_proj * inv_s2_proj
        n_valid = N - L + 1

        if use_hyp:
            for start in range(n_valid):
                inner_hyp_buf[start] = 0.0
            for pos in range(L):
                t0 = templates[m, 0, pos]
                t1 = templates[m, 1, pos]
                t2 = templates[m, 2, pos]
                t3 = templates[m, 3, pos]
                for start in range(n_valid):
                    idx = start + pos
                    inner_hyp_buf[start] += (
                        a0[idx] * t0 + a1[idx] * t1 + a2[idx] * t2 + a3[idx] * t3
                    )

        if use_proj:
            for start in range(n_valid):
                inner_proj_buf[start] = 0.0
            for pos in range(L):
                c0 = contrib_templates[m, 0, pos]
                c1 = contrib_templates[m, 1, pos]
                c2 = contrib_templates[m, 2, pos]
                c3 = contrib_templates[m, 3, pos]
                for start in range(n_valid):
                    idx = start + pos
                    inner_proj_buf[start] += (
                        p0[idx] * c0 + p1[idx] * c1 + p2[idx] * c2 + p3[idx] * c3
                    )

        if use_seq:
            for start in range(n_valid):
                log_seq_buf[start] = 0.0
            for pos in range(L):
                lp0 = log_pwms[m, 0, pos]
                lp1 = log_pwms[m, 1, pos]
                lp2 = log_pwms[m, 2, pos]
                lp3 = log_pwms[m, 3, pos]
                for start in range(n_valid):
                    b = base_idx[start + pos]
                    if b == 0:
                        log_seq_buf[start] += lp0
                    elif b == 1:
                        log_seq_buf[start] += lp1
                    elif b == 2:
                        log_seq_buf[start] += lp2
                    else:
                        log_seq_buf[start] += lp3

        for start in range(n_valid):
            ih = inner_hyp_buf[start] if use_hyp else 0.0
            ip = inner_proj_buf[start] if use_proj else 0.0
            s_prec = w_hyp_inv_s2 * ih + w_proj_inv_s2 * ip
            alpha_map = v_post * (s_prec + mu_inv_tau2)
            alphas[m, start] = alpha_map

            if not allow_negative_alpha:
                if (use_hyp and ih <= 0.0) or (use_proj and ip <= 0.0) or alpha_map <= 0.0:
                    scores[m, start] = neg_inf
                    continue
            if min_alpha > 0.0 and alpha_map < min_alpha:
                scores[m, start] = neg_inf
                continue

            sq_hyp_win = cs_hyp[start + L] - cs_hyp[start]
            sq_proj_win = cs_proj[start + L] - cs_proj[start]
            bg_attr_win = bg_norm_window - 0.5 * (
                w_hyp_inv_s2 * sq_hyp_win + w_proj_inv_s2 * sq_proj_win
            )
            llr_attr = (
                prior_const
                + 0.5 * alpha_map * alpha_map * inv_v_post
                + _log_norm_cdf(alpha_map * inv_sqrt_v_post)
            )
            ls = log_seq_buf[start] if use_seq else 0.0
            scores[m, start] = seq_weight * ls + bg_attr_win + llr_attr


_score_matrix_gaussian_bayes_numba = _njit(_score_matrix_gaussian_bayes_scalar)


def _score_matrix_student_t_scalar(
    attr: np.ndarray,
    obs_attr: np.ndarray,
    hyp_sq: np.ndarray,
    obs_sq: np.ndarray,
    base_idx: np.ndarray,
    lengths: np.ndarray,
    templates: np.ndarray,
    contrib_templates: np.ndarray,
    col_hyp_sq: np.ndarray,
    col_proj_sq: np.ndarray,
    log_pwms: np.ndarray,
    f_sq_norms: np.ndarray,
    c_sq_norms: np.ndarray,
    alpha_mu: np.ndarray,
    alpha_sigma: np.ndarray,
    s0_sq_hyp: float,
    s0_sq_proj: float,
    nu: float,
    w_proj: float,
    w_hyp: float,
    seq_weight: float,
    allow_negative_alpha: bool,
    min_alpha: float,
    scores: np.ndarray,
    alphas: np.ndarray,
) -> None:
    """Per-position multivariate Student-t emission with Log-Normal prior on ``alpha > 0``.

    For each motif start, finds the MAP ``u = log(alpha)`` via damped 1-D Newton
    iterations over the exact per-position Student-t log-likelihood plus
    ``-(u - mu_u)^2 / (2 * sigma_u^2)``, and includes the Laplace Occam factor
    ``-0.5 * log(1 + sigma_u^2 * H(u_hat))``.
    """
    K = lengths.shape[0]
    N = attr.shape[1]
    max_len = templates.shape[2]
    if max_len == 0:
        return

    nu_s0_hyp = nu * s0_sq_hyp
    nu_s0_proj = nu * s0_sq_proj
    wt_hyp = w_hyp * 0.5 * (nu + 3.0)
    wt_proj = w_proj * 0.5 * (nu + 1.0)
    c_hyp_1 = _student_t_const(nu, 3.0, s0_sq_hyp) if w_hyp > 0.0 else 0.0
    c_proj_1 = _student_t_const(nu, 1.0, s0_sq_proj) if w_proj > 0.0 else 0.0

    # Reusable per-column dot-product scratch buffers (no allocation in inner loop)
    c_hyp_buf = np.empty(max_len, dtype=np.float64)
    c_proj_buf = np.empty(max_len, dtype=np.float64)

    for m in range(K):
        L = lengths[m]
        if L > N:
            continue

        f_sq = f_sq_norms[m]
        c_sq = c_sq_norms[m]
        if (w_hyp > 0.0 and f_sq <= 0.0) or (w_proj > 0.0 and c_sq <= 0.0):
            continue

        e_eff = w_hyp * f_sq / s0_sq_hyp + w_proj * c_sq / s0_sq_proj
        if e_eff <= 0.0:
            continue

        mu_u = alpha_mu[m]
        sig_u = alpha_sigma[m]
        inv_sig_u2 = 1.0 / (sig_u * sig_u)
        sig_u2 = sig_u * sig_u
        u_lo = mu_u - 12.0
        u_hi = mu_u + 12.0
        norm_const_win = L * (w_hyp * c_hyp_1 + w_proj * c_proj_1)
        n_valid = N - L + 1

        for start in range(n_valid):
            inner_hyp = 0.0
            inner_proj = 0.0
            log_seq = 0.0

            for pos in range(L):
                idx = start + pos
                base = base_idx[idx]
                log_seq += log_pwms[m, base, pos]
                if w_proj > 0.0:
                    cp = obs_attr[idx] * contrib_templates[m, base, pos]
                    c_proj_buf[pos] = cp
                    inner_proj += cp
                if w_hyp > 0.0:
                    ch_dot = 0.0
                    for ch in range(4):
                        ch_dot += attr[ch, idx] * templates[m, ch, pos]
                    c_hyp_buf[pos] = ch_dot
                    inner_hyp += ch_dot

            s_eff = w_hyp * inner_hyp / s0_sq_hyp + w_proj * inner_proj / s0_sq_proj
            alpha_mle = s_eff / e_eff

            if not allow_negative_alpha:
                if (w_hyp > 0.0 and inner_hyp <= 0.0) or (w_proj > 0.0 and inner_proj <= 0.0):
                    alphas[m, start] = alpha_mle
                    continue
                if alpha_mle <= 0.0:
                    alphas[m, start] = alpha_mle
                    continue

            # Initialize u = log(alpha) at positive MLE (clamped near prior mode)
            alpha_init = alpha_mle if alpha_mle > 1e-4 * math.exp(mu_u) else 1e-4 * math.exp(mu_u)
            u = math.log(alpha_init)
            if u < mu_u - 8.0:
                u = mu_u - 8.0
            elif u > mu_u + 8.0:
                u = mu_u + 8.0

            # Damped 1-D Newton iterations in u = log(alpha)
            for _it in range(6):
                alpha = math.exp(u)
                grad_lik = 0.0
                neg_hess_lik = 0.0

                for pos in range(L):
                    idx = start + pos
                    if w_hyp > 0.0:
                        f2 = col_hyp_sq[m, pos]
                        c_dot = c_hyp_buf[pos]
                        r2 = hyp_sq[idx] - 2.0 * alpha * c_dot + alpha * alpha * f2
                        if r2 < 0.0:
                            r2 = 0.0
                        q = nu_s0_hyp + r2
                        ag = 2.0 * alpha * (alpha * f2 - c_dot)
                        ah = 2.0 * alpha * (2.0 * alpha * f2 - c_dot)
                        grad_lik -= wt_hyp * (ag / q)
                        neg_hess_lik += wt_hyp * ((ah * q - ag * ag) / (q * q))

                    if w_proj > 0.0:
                        p2 = col_proj_sq[m, pos]
                        cp_dot = c_proj_buf[pos]
                        r2p = obs_sq[idx] - 2.0 * alpha * cp_dot + alpha * alpha * p2
                        if r2p < 0.0:
                            r2p = 0.0
                        qp = nu_s0_proj + r2p
                        agp = 2.0 * alpha * (alpha * p2 - cp_dot)
                        ahp = 2.0 * alpha * (2.0 * alpha * p2 - cp_dot)
                        grad_lik -= wt_proj * (agp / qp)
                        neg_hess_lik += wt_proj * ((ahp * qp - agp * agp) / (qp * qp))

                grad = grad_lik - (u - mu_u) * inv_sig_u2
                curv = (neg_hess_lik if neg_hess_lik > 0.0 else 0.0) + inv_sig_u2
                step = grad / curv
                if step > 1.5:
                    step = 1.5
                elif step < -1.5:
                    step = -1.5
                u = u + step
                if u < u_lo:
                    u = u_lo
                elif u > u_hi:
                    u = u_hi
                if abs(step) < 1e-6:
                    break

            alpha_hat = math.exp(u)
            alphas[m, start] = alpha_hat

            if min_alpha > 0.0 and alpha_hat < min_alpha:
                continue

            # Evaluate final Student-t log-likelihood and curvature at u_hat
            log_lik = norm_const_win
            h_lik = 0.0
            for pos in range(L):
                idx = start + pos
                if w_hyp > 0.0:
                    f2 = col_hyp_sq[m, pos]
                    c_dot = c_hyp_buf[pos]
                    r2 = hyp_sq[idx] - 2.0 * alpha_hat * c_dot + alpha_hat * alpha_hat * f2
                    if r2 < 0.0:
                        r2 = 0.0
                    q = nu_s0_hyp + r2
                    log_lik -= wt_hyp * math.log1p(r2 / nu_s0_hyp)
                    ag = 2.0 * alpha_hat * (alpha_hat * f2 - c_dot)
                    ah = 2.0 * alpha_hat * (2.0 * alpha_hat * f2 - c_dot)
                    h_lik += wt_hyp * ((ah * q - ag * ag) / (q * q))

                if w_proj > 0.0:
                    p2 = col_proj_sq[m, pos]
                    cp_dot = c_proj_buf[pos]
                    r2p = obs_sq[idx] - 2.0 * alpha_hat * cp_dot + alpha_hat * alpha_hat * p2
                    if r2p < 0.0:
                        r2p = 0.0
                    qp = nu_s0_proj + r2p
                    log_lik -= wt_proj * math.log1p(r2p / nu_s0_proj)
                    agp = 2.0 * alpha_hat * (alpha_hat * p2 - cp_dot)
                    ahp = 2.0 * alpha_hat * (2.0 * alpha_hat * p2 - cp_dot)
                    h_lik += wt_proj * ((ahp * qp - agp * agp) / (qp * qp))

            if h_lik < 0.0:
                h_lik = 0.0
            du = u - mu_u
            prior_pen = -0.5 * du * du * inv_sig_u2
            occam_pen = -0.5 * math.log1p(sig_u2 * h_lik)
            scores[m, start] = seq_weight * log_seq + log_lik + prior_pen + occam_pen


_score_matrix_student_t_numba = _njit(_score_matrix_student_t_scalar)


def background_score_track(
    attr: np.ndarray,
    base_indices: np.ndarray,
    bg_log_freqs: np.ndarray,
    sigma2_bg: float,
    seq_weight: float = 1.0,
) -> np.ndarray:
    """Background log-emission at every position.

    Emission: seq_weight * log p_bg(b_i) + sum_b log N(attr[b, i] | 0, sigma2_bg)

    Parameters
    ----------
    attr:
        Shape (4, N).
    base_indices:
        Shape (N,) integer array of observed base indices.
    bg_log_freqs:
        Shape (4,) log background base frequencies.
    sigma2_bg:
        Background Gaussian noise variance.
    seq_weight:
        Multiplier on the background sequence log-probability. Must match the
        ``seq_weight`` used for motif rows.

    Returns
    -------
    np.ndarray
        Shape (N,).
    """
    if seq_weight < 0.0:
        raise ValueError(f"seq_weight must be non-negative; got {seq_weight}")
    # Prefactor: 4 channels × (-1/2) per Gaussian = -2.0 (one position at a time).
    log_attr = -2.0 * (_LOG2PI + np.log(sigma2_bg)) - (attr**2).sum(axis=0) / (
        2.0 * sigma2_bg
    )  # (N,)
    if seq_weight == 0.0:
        return log_attr
    log_seq = bg_log_freqs[base_indices]  # (N,)
    return seq_weight * log_seq + log_attr


def _prep_seq_stats_scalar(
    attr: np.ndarray,
    base_idx: np.ndarray,
    obs_attr: np.ndarray,
    obs_sq: np.ndarray,
    hyp_sq: np.ndarray,
) -> None:
    """Fill per-position observed attribution and squared norms in one pass."""
    N = attr.shape[1]
    a0 = attr[0]
    a1 = attr[1]
    a2 = attr[2]
    a3 = attr[3]
    for i in range(N):
        v0 = float(a0[i])
        v1 = float(a1[i])
        v2 = float(a2[i])
        v3 = float(a3[i])
        hyp_sq[i] = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
        b = base_idx[i]
        if b == 0:
            ov = v0
        elif b == 1:
            ov = v1
        elif b == 2:
            ov = v2
        else:
            ov = v3
        obs_attr[i] = ov
        obs_sq[i] = ov * ov


_prep_seq_stats_numba = _njit(_prep_seq_stats_scalar)


def score_matrix_arrays(
    attr: np.ndarray,
    base_idx: np.ndarray,
    motifs: list[Motif],
    sigma2: float | np.ndarray,
    sigma2_bg: float,
    bg_freqs: np.ndarray | None = None,
    emission_params: EmissionParams | None = None,
    *,
    pwm_pseudocount: float = 1.0,
    seq_weight: float = 1.0,
    seq_weight_cap_len: float | None = None,
    allow_negative_alpha: bool = False,
    min_alpha: float = 0.0,
    emission_model: str = "gaussian",
    attr_mode: str = "hypothetical",
    alpha_mu: float | np.ndarray | None = None,
    alpha_sigma: float | np.ndarray | None = None,
    student_t_df: float = 4.0,
    hybrid_proj_weight: float = 0.5,
    sigma2_bg_proj: float | None = None,
    two_state_bg: bool = False,
    sigma2_bg_quiet: float | None = None,
    sigma2_bg_quiet_proj: float | None = None,
    out_scores: np.ndarray | None = None,
    out_alphas: np.ndarray | None = None,
    scratch: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Array-native emission score computation supporting reusable scratch buffers."""
    if seq_weight < 0.0:
        raise ValueError(f"seq_weight must be non-negative; got {seq_weight}")
    cap_len = _normalize_cap_len(seq_weight_cap_len)
    if emission_model not in VALID_EMISSION_MODELS:
        raise ValueError(
            f"emission_model must be one of {VALID_EMISSION_MODELS}; got {emission_model!r}"
        )
    if student_t_df <= 0.0:
        raise ValueError(f"student_t_df must be positive; got {student_t_df}")

    w_proj, w_hyp = _resolve_attr_weights(attr_mode, hybrid_proj_weight)

    K = len(motifs)
    N = int(attr.shape[1])

    if bg_freqs is None:
        bg_arr = np.full(4, 0.25, dtype=np.float64)
    else:
        bg_arr = np.asarray(bg_freqs, dtype=np.float64)
        bg_arr = bg_arr / bg_arr.sum()
    bg_log_freqs = np.log(np.clip(bg_arr, 1e-9, 1.0))

    n_bg_rows = 2 if two_state_bg else 1
    if out_scores is not None:
        scores = out_scores
        if emission_model != "gaussian_bayes":
            scores.fill(-np.inf)
    else:
        scores = np.full((K + n_bg_rows, N), -np.inf, dtype=np.float64)

    if out_alphas is not None:
        alphas = out_alphas
        if emission_model != "gaussian_bayes":
            alphas.fill(0.0)
    else:
        alphas = np.zeros((K, N), dtype=np.float64)

    s2_hyp = float(sigma2_bg)
    s2_proj = float(sigma2_bg if sigma2_bg_proj is None else sigma2_bg_proj)
    s2_quiet_hyp = float(s2_hyp if sigma2_bg_quiet is None else sigma2_bg_quiet)
    s2_quiet_proj = float(
        (s2_proj * (s2_quiet_hyp / s2_hyp) if s2_hyp > 0 else s2_proj)
        if sigma2_bg_quiet_proj is None
        else sigma2_bg_quiet_proj
    )

    if emission_model == "gaussian":
        attr_f64 = np.asarray(attr, dtype=np.float64)
        base_i64 = np.asarray(base_idx, dtype=np.int64)
        sigma2_arr = np.broadcast_to(np.asarray(sigma2, dtype=float), (K,))
        if two_state_bg:
            scores[K] = background_score_track(
                attr_f64, base_i64, bg_log_freqs, s2_quiet_hyp, seq_weight=seq_weight
            )
            scores[K + 1] = background_score_track(
                attr_f64, base_i64, bg_log_freqs, s2_hyp, seq_weight=seq_weight
            )
        else:
            scores[K] = background_score_track(
                attr_f64, base_i64, bg_log_freqs, s2_hyp, seq_weight=seq_weight
            )

        if _USE_NUMBA and K > 0:
            if (
                emission_params is not None
                and emission_params.pwm_pseudocount == float(pwm_pseudocount)
                and emission_params.seq_weight_cap_len == cap_len
                and np.allclose(emission_params.bg_freqs, bg_arr)
            ):
                params = emission_params
            else:
                params = make_emission_params(
                    motifs,
                    bg_freqs=bg_arr,
                    pwm_pseudocount=pwm_pseudocount,
                    seq_weight_cap_len=cap_len,
                )
            sq_sums_by_length = _sliding_sq_sums_by_length(attr_f64, params.unique_lengths)
            _score_matrix_numba_kernel(
                attr_f64,
                base_i64,
                params.lengths,
                params.group_idx_by_motif,
                params.templates,
                params.log_pwms,
                params.f_sq_norms,
                sq_sums_by_length,
                sigma2_arr.astype(np.float64, copy=False),
                scores,
                alphas,
                float(_LOG2PI),
                float(seq_weight),
                bool(allow_negative_alpha),
                float(min_alpha),
            )
        else:
            _score_motif_rows_numpy(
                attr_f64,
                base_i64,
                motifs,
                sigma2_arr,
                scores,
                alphas,
                bg_freqs=bg_arr,
                pwm_pseudocount=pwm_pseudocount,
                seq_weight=seq_weight,
                seq_weight_cap_len=cap_len,
                allow_negative_alpha=allow_negative_alpha,
                min_alpha=min_alpha,
            )
        return scores, alphas

    # Shared precomputations for gaussian_bayes and student_t
    if scratch is not None:
        obs_attr, obs_sq, hyp_sq = scratch
    else:
        obs_attr = np.empty(N, dtype=np.float64)
        obs_sq = np.empty(N, dtype=np.float64)
        hyp_sq = np.empty(N, dtype=np.float64)

    prep_kernel = _prep_seq_stats_numba if _USE_NUMBA else _prep_seq_stats_scalar
    prep_kernel(attr, base_idx, obs_attr, obs_sq, hyp_sq)

    if emission_model == "gaussian_bayes":
        if two_state_bg:
            scores[K] = _background_track_gaussian_bayes(
                hyp_sq,
                obs_sq,
                base_idx,
                bg_log_freqs,
                s2_quiet_hyp,
                s2_quiet_proj,
                w_proj,
                w_hyp,
                seq_weight,
            )
            scores[K + 1] = _background_track_gaussian_bayes(
                hyp_sq,
                obs_sq,
                base_idx,
                bg_log_freqs,
                s2_hyp,
                s2_proj,
                w_proj,
                w_hyp,
                seq_weight,
            )
        else:
            scores[K] = _background_track_gaussian_bayes(
                hyp_sq,
                obs_sq,
                base_idx,
                bg_log_freqs,
                s2_hyp,
                s2_proj,
                w_proj,
                w_hyp,
                seq_weight,
            )
    else:  # student_t
        if two_state_bg:
            scores[K] = _background_track_student_t(
                hyp_sq,
                obs_sq,
                base_idx,
                bg_log_freqs,
                s2_quiet_hyp,
                s2_quiet_proj,
                student_t_df,
                w_proj,
                w_hyp,
                seq_weight,
            )
            scores[K + 1] = _background_track_student_t(
                hyp_sq,
                obs_sq,
                base_idx,
                bg_log_freqs,
                s2_hyp,
                s2_proj,
                student_t_df,
                w_proj,
                w_hyp,
                seq_weight,
            )
        else:
            scores[K] = _background_track_student_t(
                hyp_sq,
                obs_sq,
                base_idx,
                bg_log_freqs,
                s2_hyp,
                s2_proj,
                student_t_df,
                w_proj,
                w_hyp,
                seq_weight,
            )

    if K == 0:
        return scores, alphas

    if (
        emission_params is not None
        and emission_params.pwm_pseudocount == float(pwm_pseudocount)
        and emission_params.seq_weight_cap_len == cap_len
        and np.allclose(emission_params.bg_freqs, bg_arr)
    ):
        params = emission_params
    else:
        params = make_emission_params(
            motifs,
            bg_freqs=bg_arr,
            pwm_pseudocount=pwm_pseudocount,
            seq_weight_cap_len=cap_len,
        )

    if emission_model == "gaussian_bayes":
        mu_default, sig_default = 1.0, 0.5
    else:
        mu_default, sig_default = 0.0, 0.6

    mu_arr = np.broadcast_to(
        np.asarray(mu_default if alpha_mu is None else alpha_mu, dtype=np.float64),
        (K,),
    ).astype(np.float64, copy=False)
    sig_arr = np.broadcast_to(
        np.asarray(sig_default if alpha_sigma is None else alpha_sigma, dtype=np.float64),
        (K,),
    ).astype(np.float64, copy=False)
    if np.any(sig_arr <= 0.0):
        raise ValueError(f"alpha_sigma must be positive; got {sig_arr}")

    if emission_model == "gaussian_bayes":
        kernel = (
            _score_matrix_gaussian_bayes_numba
            if _USE_NUMBA
            else _score_matrix_gaussian_bayes_scalar
        )
        kernel(
            attr,
            obs_attr,
            hyp_sq,
            obs_sq,
            base_idx,
            params.lengths,
            params.templates,
            params.contrib_templates,
            params.log_pwms,
            params.f_sq_norms,
            params.c_sq_norms,
            mu_arr,
            sig_arr,
            s2_hyp,
            s2_proj,
            w_proj,
            w_hyp,
            float(seq_weight),
            bool(allow_negative_alpha),
            float(min_alpha),
            scores,
            alphas,
        )
    else:
        kernel = _score_matrix_student_t_numba if _USE_NUMBA else _score_matrix_student_t_scalar
        kernel(
            attr,
            obs_attr,
            hyp_sq,
            obs_sq,
            base_idx,
            params.lengths,
            params.templates,
            params.contrib_templates,
            params.col_hyp_sq,
            params.col_proj_sq,
            params.log_pwms,
            params.f_sq_norms,
            params.c_sq_norms,
            mu_arr,
            sig_arr,
            s2_hyp,
            s2_proj,
            float(student_t_df),
            w_proj,
            w_hyp,
            float(seq_weight),
            bool(allow_negative_alpha),
            float(min_alpha),
            scores,
            alphas,
        )

    return scores, alphas


def score_matrix(
    attr_map: AttributionMap,
    motifs: list[Motif],
    sigma2: float | np.ndarray,
    sigma2_bg: float,
    bg_freqs: np.ndarray | None = None,
    emission_params: EmissionParams | None = None,
    *,
    pwm_pseudocount: float = 1.0,
    seq_weight: float = 1.0,
    seq_weight_cap_len: float | None = None,
    allow_negative_alpha: bool = False,
    min_alpha: float = 0.0,
    emission_model: str = "gaussian",
    attr_mode: str = "hypothetical",
    alpha_mu: float | np.ndarray | None = None,
    alpha_sigma: float | np.ndarray | None = None,
    student_t_df: float = 4.0,
    hybrid_proj_weight: float = 0.5,
    sigma2_bg_proj: float | None = None,
    two_state_bg: bool = False,
    sigma2_bg_quiet: float | None = None,
    sigma2_bg_quiet_proj: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute emission scores for all motifs and background."""
    attr = np.asarray(attr_map.attributions, dtype=np.float64)
    base_idx = attr_map.base_indices().astype(np.int64, copy=False)
    return score_matrix_arrays(
        attr,
        base_idx,
        motifs,
        sigma2,
        sigma2_bg,
        bg_freqs,
        emission_params=emission_params,
        pwm_pseudocount=pwm_pseudocount,
        seq_weight=seq_weight,
        seq_weight_cap_len=seq_weight_cap_len,
        allow_negative_alpha=allow_negative_alpha,
        min_alpha=min_alpha,
        emission_model=emission_model,
        attr_mode=attr_mode,
        alpha_mu=alpha_mu,
        alpha_sigma=alpha_sigma,
        student_t_df=student_t_df,
        hybrid_proj_weight=hybrid_proj_weight,
        sigma2_bg_proj=sigma2_bg_proj,
        two_state_bg=two_state_bg,
        sigma2_bg_quiet=sigma2_bg_quiet,
        sigma2_bg_quiet_proj=sigma2_bg_quiet_proj,
    )
