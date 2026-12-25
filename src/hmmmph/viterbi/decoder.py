"""High-level ViterbiDecoder class and convenience ``viterbi`` / ``annotate`` APIs."""

from __future__ import annotations

import threading
from collections.abc import Iterable, Iterator
from dataclasses import replace as _dc_replace
from typing import Callable

import numpy as np

from hmmmph.emission import (
    _normalize_cap_len,
    make_emission_params,
    score_matrix,
    score_matrix_arrays,
)
from hmmmph.types import (
    Annotation,
    AttributionBatch,
    AttributionMap,
    Motif,
    unpack_bases_2bit_1d,
)
from hmmmph.viterbi.dp import (
    _precompute_group_best,
    _viterbi_dp,
    _viterbi_dp_grouped,
    _viterbi_dp_two_state,
    _viterbi_dp_two_state_grouped,
)
from hmmmph.viterbi.forward_backward import (
    VALID_DECODE_MODES,
    VALID_POSTERIOR_MODES,
    ForwardBackwardResult,
    _fb_single_grouped,
    _fb_two_state_grouped,
    _mea_occupancy_dp_dense,
    _mea_segment_dp_dense,
    _precompute_group_lse,
    _score_hits_posteriors,
    _segment_posteriors_matrix,
)
from hmmmph.viterbi.fused_gb import annotate_batch_gaussian_bayes
from hmmmph.viterbi.params import (
    VALID_BACKGROUND_MODELS,
    _run_chunked,
    _two_state_log_transitions,
    make_decoder_params,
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
        seq_weight_cap_len: float | None = None,
        background_model: str = "single",
        expected_quiet_len: float = 200.0,
        expected_active_len: float = 150.0,
        length_neutral_transitions: bool = False,
        transition_ref_len: float = 8.0,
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
        self.length_neutral_transitions = bool(length_neutral_transitions)
        self.transition_ref_len = float(transition_ref_len)
        self.seq_weight_cap_len = _normalize_cap_len(seq_weight_cap_len)

        self.params = make_decoder_params(motifs, trans_motif)
        two_state_trans = _two_state_log_transitions(
            self.params.log_trans,
            self.params.log_stay,
            self.expected_quiet_len,
            self.expected_active_len,
        )
        if self.length_neutral_transitions and len(motifs) > 0:
            delta_len = self.params.lengths.astype(np.float64) - self.transition_ref_len
            self.params = _dc_replace(
                self.params,
                log_trans=self.params.log_trans + delta_len * self.params.log_stay,
            )
            lta, lqq, lqa, laq, laa, liq, lia = two_state_trans
            two_state_trans = (lta + delta_len * laa, lqq, lqa, laq, laa, liq, lia)
        self._two_state_trans = two_state_trans
        self._motif_names = [m.name for m in motifs]
        self._motif_strands = [m.strand for m in motifs]

        self.emission_params = make_emission_params(
            motifs,
            bg_freqs=bg_freqs,
            pwm_pseudocount=pwm_pseudocount,
            seq_weight_cap_len=self.seq_weight_cap_len,
        )

    def forward_backward(self, scores: np.ndarray) -> ForwardBackwardResult:
        """Run exact semi-Markov Forward–Backward inference on a precomputed score matrix."""
        K = len(self.motifs)
        scores_arr = np.asarray(scores, dtype=np.float64)
        N = scores_arr.shape[1]
        use_two_state = self.background_model == "two_state" or scores_arr.shape[0] == K + 2

        if use_two_state:
            if scores_arr.shape[0] != K + 2:
                raise ValueError(
                    f"Two-state background forward_backward expects scores shape ({K + 2}, N); "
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
            ) = self._two_state_trans
            group_lse, has_lse_start, has_lse_end = _precompute_group_lse(
                scores_arr,
                log_trans_active,
                self.params.lengths,
                self.params.group_idx_by_motif,
                self.params.unique_lengths.shape[0],
            )
            alpha_q = np.empty(N + 1, dtype=np.float64)
            alpha_a = np.empty(N + 1, dtype=np.float64)
            beta_q = np.empty(N + 1, dtype=np.float64)
            beta_a = np.empty(N + 1, dtype=np.float64)
            bg_quiet_post = np.empty(N, dtype=np.float64)
            bg_active_post = np.empty(N, dtype=np.float64)
            any_motif_post = np.empty(N, dtype=np.float64)
            log_z = _fb_two_state_grouped(
                scores_arr[K],
                scores_arr[K + 1],
                self.params.unique_lengths,
                group_lse,
                has_lse_start,
                has_lse_end,
                log_qq,
                log_qa,
                log_aq,
                log_aa,
                log_init_q,
                log_init_a,
                alpha_q,
                alpha_a,
                beta_q,
                beta_a,
                bg_quiet_post,
                bg_active_post,
                any_motif_post,
            )
            return ForwardBackwardResult(
                log_z=float(log_z),
                alpha_a=alpha_a,
                beta_a=beta_a,
                alpha_q=alpha_q,
                beta_q=beta_q,
                bg_quiet_posterior=bg_quiet_post,
                bg_active_posterior=bg_active_post,
                any_motif_posterior=any_motif_post,
            )

        group_lse, has_lse_start, has_lse_end = _precompute_group_lse(
            scores_arr,
            self.params.log_trans,
            self.params.lengths,
            self.params.group_idx_by_motif,
            self.params.unique_lengths.shape[0],
        )
        alpha_a = np.empty(N + 1, dtype=np.float64)
        beta_a = np.empty(N + 1, dtype=np.float64)
        bg_active_post = np.empty(N, dtype=np.float64)
        any_motif_post = np.empty(N, dtype=np.float64)
        log_z = _fb_single_grouped(
            scores_arr[K],
            self.params.unique_lengths,
            group_lse,
            has_lse_start,
            has_lse_end,
            self.params.log_stay,
            alpha_a,
            beta_a,
            bg_active_post,
            any_motif_post,
        )
        return ForwardBackwardResult(
            log_z=float(log_z),
            alpha_a=alpha_a,
            beta_a=beta_a,
            alpha_q=None,
            beta_q=None,
            bg_quiet_posterior=None,
            bg_active_posterior=bg_active_post,
            any_motif_posterior=any_motif_post,
        )

    def segment_posteriors(
        self,
        scores: np.ndarray,
        fb: ForwardBackwardResult | None = None,
    ) -> np.ndarray:
        """Return exact ``(K, N)`` matrix of segment posteriors ``P(m at [s, s+L_m) | X, S)``."""
        K = len(self.motifs)
        scores_arr = np.asarray(scores, dtype=np.float64)
        if K == 0:
            return np.zeros((0, scores_arr.shape[1]), dtype=np.float64)
        fb_res = self.forward_backward(scores_arr) if fb is None else fb
        use_two_state = self.background_model == "two_state" or scores_arr.shape[0] == K + 2
        log_trans_eff = self._two_state_trans[0] if use_two_state else self.params.log_trans
        return _segment_posteriors_matrix(
            scores_arr,
            self.params.lengths,
            log_trans_eff,
            fb_res.alpha_a,
            fb_res.beta_a,
            fb_res.log_z,
        )

    def decode_posterior(
        self,
        scores: np.ndarray,
        alphas: np.ndarray,
        *,
        fb: ForwardBackwardResult | None = None,
        mode: str = "occupancy",
        threshold: float = 0.4,
        min_segment_prob: float = 0.05,
    ) -> list[Annotation]:
        """Decode one precomputed score matrix via exact semi-Markov MEA posterior decoding.

        Parameters
        ----------
        scores : np.ndarray
            Emission log-score matrix of shape ``(K + 1, N)`` or ``(K + 2, N)``.
        alphas : np.ndarray
            Estimated per-placement amplitudes, shape ``(K, N)``.
        fb : ForwardBackwardResult or None
            Optional precomputed Forward–Backward result (computed if omitted).
        mode : str
            ``"occupancy"`` (default: occupancy-guided MEA rescuing split-mass
            sites with high ``P(any_motif)``) or ``"segment"`` (exact segment-MEA
            maximizing ``sum(P(m, s) - threshold)``).
        threshold : float
            Posterior probability cutoff in ``(0, 1)``. Default: ``0.4``.
        min_segment_prob : float
            Minimum individual segment posterior ``P(m, s)`` required for a
            candidate placement in ``mode="occupancy"``. Default: ``0.05``.
        """
        if mode not in VALID_POSTERIOR_MODES:
            raise ValueError(f"posterior_mode must be one of {VALID_POSTERIOR_MODES}; got {mode!r}")
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"posterior_threshold must be in (0, 1); got {threshold}")
        if not (0.0 <= min_segment_prob <= 1.0):
            raise ValueError(f"min_segment_prob must be in [0, 1]; got {min_segment_prob}")

        K = len(self.motifs)
        if K == 0:
            return []
        scores_arr = np.asarray(scores, dtype=np.float64)
        alphas_arr = np.asarray(alphas, dtype=np.float64)
        if scores_arr.shape[1] == 0:
            return []

        fb_res = self.forward_backward(scores_arr) if fb is None else fb
        seg_post = self.segment_posteriors(scores_arr, fb=fb_res)
        if mode == "occupancy":
            starts, ends, mot_idx, n = _mea_occupancy_dp_dense(
                seg_post,
                fb_res.any_motif_posterior,
                self.params.lengths,
                float(threshold),
                float(min_segment_prob),
            )
        else:
            starts, ends, mot_idx, n = _mea_segment_dp_dense(
                seg_post,
                self.params.lengths,
                float(threshold),
            )

        names = self._motif_names
        strands = self._motif_strands
        any_post = fb_res.any_motif_posterior
        anns: list[Annotation] = []
        for k in range(n):
            s = int(starts[k])
            e = int(ends[k])
            m = int(mot_idx[k])
            p_hit = float(seg_post[m, s])
            occ_mean = float(np.mean(any_post[s:e]))
            occ_mean = min(1.0, max(p_hit, occ_mean))
            anns.append(
                Annotation(
                    motif_name=names[m],
                    start=s,
                    end=e,
                    alpha=float(alphas_arr[m, s]),
                    log_score=float(scores_arr[m, s]),
                    strand=strands[m],
                    posterior_prob=p_hit,
                    motif_occupancy=occ_mean,
                )
            )
        return anns

    def decode(
        self,
        scores: np.ndarray,
        alphas: np.ndarray,
        *,
        compute_posteriors: bool = False,
    ) -> list[Annotation]:
        """Decode one precomputed score matrix into motif annotations."""
        K = len(self.motifs)
        if K == 0:
            return []

        scores_arr = np.asarray(scores, dtype=np.float64)
        alphas_arr = np.asarray(alphas, dtype=np.float64)
        use_grouped = self.params.unique_lengths.shape[0] * 2 <= K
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
            ) = self._two_state_trans
            if use_grouped:
                gb_val, gb_mot = _precompute_group_best(
                    scores_arr,
                    log_trans_active,
                    self.params.group_idx_by_motif,
                    self.params.unique_lengths.shape[0],
                )
                starts, ends, mot_idx, ann_alphas, ann_scores, n = _viterbi_dp_two_state_grouped(
                    scores_arr,
                    alphas_arr,
                    self.params.lengths,
                    self.params.unique_lengths,
                    gb_val,
                    gb_mot,
                    log_qq,
                    log_qa,
                    log_aq,
                    log_aa,
                    log_init_q,
                    log_init_a,
                )
            else:
                starts, ends, mot_idx, ann_alphas, ann_scores, n = _viterbi_dp_two_state(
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
        elif use_grouped:
            gb_val, gb_mot = _precompute_group_best(
                scores_arr,
                self.params.log_trans,
                self.params.group_idx_by_motif,
                self.params.unique_lengths.shape[0],
            )
            starts, ends, mot_idx, ann_alphas, ann_scores, n = _viterbi_dp_grouped(
                scores_arr,
                alphas_arr,
                self.params.lengths,
                self.params.unique_lengths,
                gb_val,
                gb_mot,
                self.params.log_stay,
            )
        else:
            starts, ends, mot_idx, ann_alphas, ann_scores, n = _viterbi_dp(
                scores_arr,
                alphas_arr,
                self.params.lengths,
                self.params.log_trans,
                self.params.log_stay,
            )

        ann_post: np.ndarray | None = None
        ann_occ: np.ndarray | None = None
        if compute_posteriors and n > 0:
            fb_res = self.forward_backward(scores_arr)
            log_trans_eff = self._two_state_trans[0] if use_two_state else self.params.log_trans
            ann_post = np.empty(n, dtype=np.float64)
            ann_occ = np.empty(n, dtype=np.float64)
            _score_hits_posteriors(
                starts,
                ends,
                mot_idx,
                ann_scores,
                n,
                log_trans_eff,
                fb_res.alpha_a,
                fb_res.beta_a,
                fb_res.log_z,
                fb_res.any_motif_posterior,
                ann_post,
                ann_occ,
            )

        names = self._motif_names
        strands = self._motif_strands
        return [
            Annotation(
                motif_name=names[int(mot_idx[k])],
                start=int(starts[k]),
                end=int(ends[k]),
                alpha=float(ann_alphas[k]),
                log_score=float(ann_scores[k]),
                strand=strands[int(mot_idx[k])],
                posterior_prob=float(ann_post[k]) if ann_post is not None else None,
                motif_occupancy=float(ann_occ[k]) if ann_occ is not None else None,
            )
            for k in range(n - 1, -1, -1)
        ]

    def annotate_batch(
        self,
        batch: AttributionBatch,
        sigma2: float | np.ndarray = 1.0,
        sigma2_bg: float = 1.0,
        bg_freqs: np.ndarray | None = None,
        filter_negative_alpha: bool = True,
        min_alpha: float = 0.0,
        *,
        seq_weight: float = 1.0,
        pwm_pseudocount: float = 1.0,
        seq_weight_cap_len: float | None = None,
        emission_model: str = "gaussian",
        attr_mode: str = "hypothetical",
        alpha_mu: float | np.ndarray | None = None,
        alpha_sigma: float | np.ndarray | None = None,
        student_t_df: float = 4.0,
        hybrid_proj_weight: float = 0.5,
        sigma2_bg_proj: float | None = None,
        sigma2_bg_quiet: float | None = None,
        sigma2_bg_quiet_proj: float | None = None,
        n_workers: int = 1,
        chunk_size: int = 250,
        progress_cb: Callable[[int], None] | None = None,
        compute_posteriors: bool = False,
        decode_mode: str = "viterbi",
        posterior_mode: str = "occupancy",
        posterior_threshold: float = 0.4,
        posterior_min_segment_prob: float = 0.05,
    ) -> list[tuple[str, list[Annotation]]]:
        """Score and decode a contiguous :class:`AttributionBatch` using reusable buffers."""
        if decode_mode not in VALID_DECODE_MODES:
            raise ValueError(
                f"decode_mode must be one of {VALID_DECODE_MODES}; got {decode_mode!r}"
            )
        if posterior_mode not in VALID_POSTERIOR_MODES:
            raise ValueError(
                f"posterior_mode must be one of {VALID_POSTERIOR_MODES}; got {posterior_mode!r}"
            )
        if not (0.0 < posterior_threshold < 1.0):
            raise ValueError(f"posterior_threshold must be in (0, 1); got {posterior_threshold}")
        if not (0.0 <= posterior_min_segment_prob <= 1.0):
            raise ValueError(
                f"posterior_min_segment_prob must be in [0, 1]; got {posterior_min_segment_prob}"
            )

        cap_len = (
            self.seq_weight_cap_len
            if seq_weight_cap_len is None
            else _normalize_cap_len(seq_weight_cap_len)
        )

        n_seqs = batch.n_sequences
        if n_seqs == 0:
            return []
        seq_ids = batch.sequence_ids or [str(i) for i in range(n_seqs)]
        K = len(self.motifs)
        if K == 0:
            if progress_cb is not None:
                progress_cb(n_seqs)
            return [(sid, []) for sid in seq_ids]

        if batch.is_projected_scalar and (attr_mode != "projected" or emission_model == "gaussian"):
            raise ValueError(
                "Compact 2-D scalar AttributionBatch only supports attr_mode='projected' "
                "with emission_model='gaussian_bayes' or 'student_t'"
            )

        two_state_bg = self.background_model == "two_state"
        if emission_model == "gaussian_bayes":
            return annotate_batch_gaussian_bayes(
                batch,
                seq_ids,
                self.motifs,
                self._motif_names,
                self._motif_strands,
                self.params,
                self._two_state_trans,
                self.emission_params,
                two_state_bg=two_state_bg,
                sigma2_bg=sigma2_bg,
                bg_freqs=bg_freqs,
                filter_negative_alpha=filter_negative_alpha,
                min_alpha=min_alpha,
                seq_weight=seq_weight,
                pwm_pseudocount=pwm_pseudocount,
                cap_len=cap_len,
                attr_mode=attr_mode,
                alpha_mu=alpha_mu,
                alpha_sigma=alpha_sigma,
                hybrid_proj_weight=hybrid_proj_weight,
                sigma2_bg_proj=sigma2_bg_proj,
                sigma2_bg_quiet=sigma2_bg_quiet,
                sigma2_bg_quiet_proj=sigma2_bg_quiet_proj,
                n_workers=n_workers,
                chunk_size=chunk_size,
                progress_cb=progress_cb,
                compute_posteriors=compute_posteriors,
                decode_mode=decode_mode,
                posterior_mode=posterior_mode,
                posterior_threshold=posterior_threshold,
                posterior_min_segment_prob=posterior_min_segment_prob,
            )

        N = batch.seq_len
        n_bg_rows = 2 if two_state_bg else 1
        allow_neg = not filter_negative_alpha
        tls = threading.local()

        def _decode_range(start_idx: int, end_idx: int) -> list[tuple[str, list[Annotation]]]:
            bufs = getattr(tls, "bufs", None)
            if bufs is None:
                bufs = (
                    np.full((K + n_bg_rows, N), -np.inf, dtype=np.float64),
                    np.zeros((K, N), dtype=np.float64),
                    (
                        np.empty(N, dtype=np.float64),
                        np.empty(N, dtype=np.float64),
                        np.empty(N, dtype=np.float64),
                    ),
                    np.empty(N, dtype=np.uint8),
                )
                tls.bufs = bufs
            scores_buf, alphas_buf, scratch, base_buf = bufs
            out: list[tuple[str, list[Annotation]]] = []
            for idx in range(start_idx, end_idx):
                unpack_bases_2bit_1d(batch.packed_bases[idx], N, base_buf)
                score_matrix_arrays(
                    batch.row_4ch(idx, base_buf),
                    base_buf,
                    self.motifs,
                    sigma2,
                    sigma2_bg,
                    bg_freqs,
                    emission_params=self.emission_params,
                    pwm_pseudocount=pwm_pseudocount,
                    seq_weight=seq_weight,
                    seq_weight_cap_len=cap_len,
                    allow_negative_alpha=allow_neg,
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
                    out_scores=scores_buf,
                    out_alphas=alphas_buf,
                    scratch=scratch,
                )
                if decode_mode == "posterior":
                    anns = self.decode_posterior(
                        scores_buf,
                        alphas_buf,
                        mode=posterior_mode,
                        threshold=posterior_threshold,
                        min_segment_prob=posterior_min_segment_prob,
                    )
                else:
                    anns = self.decode(
                        scores_buf, alphas_buf, compute_posteriors=compute_posteriors
                    )
                if filter_negative_alpha:
                    anns = [a for a in anns if a.alpha > 0]
                if min_alpha > 0.0:
                    anns = [a for a in anns if a.alpha >= min_alpha]
                out.append((seq_ids[idx], anns))
            return out

        return _run_chunked(_decode_range, n_seqs, n_workers, chunk_size, progress_cb)

    def annotate_batches(
        self,
        batches: Iterable[AttributionBatch],
        sigma2: float | np.ndarray = 1.0,
        sigma2_bg: float = 1.0,
        bg_freqs: np.ndarray | None = None,
        filter_negative_alpha: bool = True,
        min_alpha: float = 0.0,
        *,
        seq_weight: float = 1.0,
        pwm_pseudocount: float = 1.0,
        seq_weight_cap_len: float | None = None,
        emission_model: str = "gaussian",
        attr_mode: str = "hypothetical",
        alpha_mu: float | np.ndarray | None = None,
        alpha_sigma: float | np.ndarray | None = None,
        student_t_df: float = 4.0,
        hybrid_proj_weight: float = 0.5,
        sigma2_bg_proj: float | None = None,
        sigma2_bg_quiet: float | None = None,
        sigma2_bg_quiet_proj: float | None = None,
        n_workers: int = 1,
        chunk_size: int = 250,
        progress_cb: Callable[[int], None] | None = None,
        compute_posteriors: bool = False,
        decode_mode: str = "viterbi",
        posterior_mode: str = "occupancy",
        posterior_threshold: float = 0.4,
        posterior_min_segment_prob: float = 0.05,
    ) -> Iterator[tuple[str, list[Annotation]]]:
        """Stream-decode an iterable of :class:`AttributionBatch` chunks out-of-core."""
        for batch in batches:
            batch_results = self.annotate_batch(
                batch,
                sigma2=sigma2,
                sigma2_bg=sigma2_bg,
                bg_freqs=bg_freqs,
                filter_negative_alpha=filter_negative_alpha,
                min_alpha=min_alpha,
                seq_weight=seq_weight,
                pwm_pseudocount=pwm_pseudocount,
                seq_weight_cap_len=seq_weight_cap_len,
                emission_model=emission_model,
                attr_mode=attr_mode,
                alpha_mu=alpha_mu,
                alpha_sigma=alpha_sigma,
                student_t_df=student_t_df,
                hybrid_proj_weight=hybrid_proj_weight,
                sigma2_bg_proj=sigma2_bg_proj,
                sigma2_bg_quiet=sigma2_bg_quiet,
                sigma2_bg_quiet_proj=sigma2_bg_quiet_proj,
                n_workers=n_workers,
                chunk_size=chunk_size,
                progress_cb=progress_cb,
                compute_posteriors=compute_posteriors,
                decode_mode=decode_mode,
                posterior_mode=posterior_mode,
                posterior_threshold=posterior_threshold,
                posterior_min_segment_prob=posterior_min_segment_prob,
            )
            del batch
            yield from batch_results
            del batch_results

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
        seq_weight_cap_len: float | None = None,
        emission_model: str = "gaussian",
        attr_mode: str = "hypothetical",
        alpha_mu: float | np.ndarray | None = None,
        alpha_sigma: float | np.ndarray | None = None,
        student_t_df: float = 4.0,
        hybrid_proj_weight: float = 0.5,
        sigma2_bg_proj: float | None = None,
        sigma2_bg_quiet: float | None = None,
        sigma2_bg_quiet_proj: float | None = None,
        compute_posteriors: bool = False,
        decode_mode: str = "viterbi",
        posterior_mode: str = "occupancy",
        posterior_threshold: float = 0.4,
        posterior_min_segment_prob: float = 0.05,
    ) -> list[Annotation]:
        """Score and decode one attribution map using the cached decoder params."""
        if decode_mode not in VALID_DECODE_MODES:
            raise ValueError(
                f"decode_mode must be one of {VALID_DECODE_MODES}; got {decode_mode!r}"
            )
        cap_len = (
            self.seq_weight_cap_len
            if seq_weight_cap_len is None
            else _normalize_cap_len(seq_weight_cap_len)
        )

        scores, alphas = score_matrix(
            attr_map,
            self.motifs,
            sigma2,
            sigma2_bg,
            bg_freqs,
            emission_params=self.emission_params,
            pwm_pseudocount=pwm_pseudocount,
            seq_weight=seq_weight,
            seq_weight_cap_len=cap_len,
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
        if decode_mode == "posterior":
            anns = self.decode_posterior(
                scores,
                alphas,
                mode=posterior_mode,
                threshold=posterior_threshold,
                min_segment_prob=posterior_min_segment_prob,
            )
        else:
            anns = self.decode(scores, alphas, compute_posteriors=compute_posteriors)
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
    *,
    compute_posteriors: bool = False,
) -> list[Annotation]:
    """Decode an attribution map via semi-Markov Viterbi."""
    if not motifs:
        return []
    return ViterbiDecoder(motifs, trans_motif).decode(
        scores, alphas, compute_posteriors=compute_posteriors
    )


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
    seq_weight_cap_len: float | None = None,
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
    length_neutral_transitions: bool = False,
    transition_ref_len: float = 8.0,
    compute_posteriors: bool = False,
    decode_mode: str = "viterbi",
    posterior_mode: str = "occupancy",
    posterior_threshold: float = 0.4,
    posterior_min_segment_prob: float = 0.05,
) -> list[Annotation]:
    """Score and decode an attribution map in one call."""
    decoder = ViterbiDecoder(
        motifs,
        trans_motif,
        bg_freqs=bg_freqs,
        pwm_pseudocount=pwm_pseudocount,
        seq_weight_cap_len=seq_weight_cap_len,
        background_model=background_model,
        expected_quiet_len=expected_quiet_len,
        expected_active_len=expected_active_len,
        length_neutral_transitions=length_neutral_transitions,
        transition_ref_len=transition_ref_len,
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
        seq_weight_cap_len=seq_weight_cap_len,
        emission_model=emission_model,
        attr_mode=attr_mode,
        alpha_mu=alpha_mu,
        alpha_sigma=alpha_sigma,
        student_t_df=student_t_df,
        hybrid_proj_weight=hybrid_proj_weight,
        sigma2_bg_proj=sigma2_bg_proj,
        sigma2_bg_quiet=sigma2_bg_quiet,
        sigma2_bg_quiet_proj=sigma2_bg_quiet_proj,
        compute_posteriors=compute_posteriors,
        decode_mode=decode_mode,
        posterior_mode=posterior_mode,
        posterior_threshold=posterior_threshold,
        posterior_min_segment_prob=posterior_min_segment_prob,
    )
