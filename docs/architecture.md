# Architecture & Performance

This document describes the current internal architecture, data model, and CPU/memory optimization strategy of **hmmmph**.

---

## Package Layout

Dependencies flow strictly downward (no circular imports), and `hmmmph.report` is lazy-imported inside `cli/report.py` so `hmmmph annotate` never incurs `matplotlib`/`jinja2` startup overhead:

```text
src/hmmmph/
├── types.py          # Motif, AttributionMap, AttributionBatch (2-bit DNA), Annotation, SeqletInterval
├── params.py         # HMMParams, empirical bg freqs, sigma2/student-t/active-bg/alpha-prior/coherence estimators
├── calibration.py    # CWM-supported sigma2 calibration spans (make_sigma2_calibration_inputs)
├── metaplot.py       # Stranded & unstranded 5'->3' hit-centered metaplots (figwig BigWig & .npz)
├── io/
│   ├── npz.py        # Concurrent chunked & out-of-core .npz streaming (iter_attribution_batches, seekable sampling)
│   ├── bigwig.py     # Indexed FASTA + figwig contribution BigWig streaming (load/iter_attribution_batches_from_bigwig)
│   ├── modisco.py    # TF-MoDISco HDF5 motif, CWM, seqlet window, and seqlet interval loaders
│   └── annotations.py# Streaming AnnotationWriter, GenomicHitCollector, TSV/BED, Fi-NeMo hits, regions.npz/BED
├── emission/
│   ├── params.py     # EmissionParams, Dirichlet smooth_pwm, information_content, DP SGEMM bucket packing
│   ├── gaussian.py   # Legacy plug-in MLE Gaussian emission
│   ├── models.py     # Compiled gaussian_bayes (marginalized truncated-normal) & student_t Numba kernels
│   └── scoring.py    # Unified score_matrix / score_matrix_arrays dispatcher
├── viterbi/
│   ├── params.py     # ViterbiDecoderParams, two-state log transitions, shared-memory _run_chunked
│   ├── dp.py         # Unified single- & two-state length-grouped Numba DP and traceback kernels
│   ├── forward_backward.py # Compiled length-grouped semi-Markov Forward–Backward & dense/sparse MEA DP kernels
│   ├── fused_gb.py   # Zero-GIL minibatch SGEMM + branch-and-bound lazy PWM + active-halo FB & MEA gaussian_bayes decoder
│   └── decoder.py    # ViterbiDecoder (decode, decode_posterior, annotate_batch, annotate_batches, forward_backward), viterbi(), annotate()
├── eval/
│   ├── types.py      # EvalReport & per-motif/bucket/recall/recon/CWM/fragmentation dataclasses
│   ├── metrics.py    # Seqlet/strand/any recall, hit fragmentation/overlap, zero/shuffled null generators
│   ├── reconstruction.py # Single-pass compiled Numba R^2 + empirical Hit CWM similarity (Gram overlap solver)
│   └── suite.py      # evaluate_annotations() orchestrator
├── report/
│   ├── svg.py        # Pure-Python vector SVG CWM logos (cached glyph paths), histograms, and metaplots
│   ├── plots.py      # Global Matplotlib PNG scatters and co-occurrence heatmap
│   ├── builder.py    # write_report() & companion motif_report.tsv / motif_occurrences.tsv writers
│   └── template.html # Jinja2 HTML/CSS template (packaged via importlib.resources)
└── cli/
    ├── common.py     # Shared dataset CLI flags, RSS/timing logger
    ├── annotate.py   # `hmmmph annotate` subcommand, motif filtering, emission calibration
    └── report.py     # `hmmmph report` subcommand (lazy-imports hmmmph.report)
```

---

## Core Data Model (`src/hmmmph/types.py`)

- **`Motif`:** stores `name`, `pwm` `(4, L)`, `mean_hyp_contrib` `(4, L)`, optional `contrib_scores` `(4, L)` (exposed via `cwm_contrib`), `strand` (`"+"` / `"-"`), and `n_seqlets`. `Motif.reverse_complement()` reverses both axes (`[::-1, ::-1]`) and flips `strand`; `expand_revcomp_motifs()` interleaves `[m, m.reverse_complement()]` pairs.
- **`AttributionMap`:** single-sequence representation (`sequence: str`, `attributions: np.ndarray` shaped `(4, N)`).
- **`AttributionBatch`:** compact dataset container for large runs — stores `packed_bases` (2-bit DNA packed 4 bases/byte, ~14 MiB for 56k × 1 kb), `valid_mask`, and contiguous `float32` `attributions` shaped either `(M, N)` (compact scalar projected mode for `--attr-mode projected` / `--attr-bw`, cutting peak RSS to `~0.9 GiB` on 56k × 1 kb) or `(M, 4, N)` (dense hypothetical mode for `hybrid`/`hypothetical`), streamed directly in chunks from `.npz` or BigWigs without materializing uncropped arrays or Python DNA strings.
- **`Annotation` / `GenomicHit` / `SeqletInterval`:** half-open `[start, end)` motif calls (`motif_name`, `strand`, `alpha`, `log_score`, plus optional `posterior_prob` and `motif_occupancy`), genomic projections, and TF-MoDISco ground-truth seqlets.

---

## High-Throughput Decoding Engine (`src/hmmmph/viterbi/fused_gb.py`, `forward_backward.py`)

For the default `gaussian_bayes` emission model, `ViterbiDecoder.annotate_batch` dispatches into `annotate_batch_gaussian_bayes`:

1. **Out-of-core streaming `.npz` & BigWig I/O (`io/npz.py`, `io/bigwig.py`, `io/annotations.py`):** `hmmmph annotate` defaults to single-pass in-memory loading (`--stream-batch-size 0`) for minimum wall-clock runtime, and supports opt-in out-of-core streaming via `--stream-batch-size N` (e.g., `65536` or `16384`) for genome-scale or memory-constrained runs. When streaming is enabled, calibration uses `sample_calibration_from_bigwig` (querying only `<= 20,000` single-bp `width=1` BigWig positions + sequential FASTA base counts) or `sample_calibration_from_npz` (`O(M)` row seeks on `ZIP_STORED` or low-RAM chunked scan on `ZIP_DEFLATED`), reproducing the exact `seed=0` calibration samples and `bg_freqs` down to 0 ULPs; batches are decoded, written incrementally via `AnnotationWriter`, projected/deduplicated via `GenomicHitCollector`, and freed immediately before loading the next batch, guaranteeing **byte-for-byte identical outputs** with up to 5.2× lower peak RSS (`~614 MiB` on 270k × 1 kb ATAC-seq).
2. **Shared-memory multi-threading (`--workers N`, auto `--chunk-size`):** uses `ThreadPoolExecutor` over shared read-only `AttributionBatch` arrays with zero pickling or forked-process memory duplication, allocating per-thread reusable `_MinibatchBuffers` and auto-sizing chunk sizes (`32–256`) for balanced minibatch SGEMM throughput.
3. **DP length-bucketed OpenBLAS `float32` `SGEMM`:** `emission/params.py:_build_sgemm_buckets` uses 1-D DP to partition motifs into $\le 4$ contiguous padded length buckets, then mini-batches (`B = 8`) compute sliding attribution inner products via `np.matmul(..., out=...)` with BLAS pinned to 1 thread per worker (`_single_thread_blas`) to prevent oversubscription.
4. **Specialized `float32` Stage-0 + exact PWM-before-CDF branch-and-bound + sparsity-guarded DP:**
   - Precomputes exact per-motif background-stay lower bounds (`m_s_prec_min` / `m_ip_min_f32`) so `_score_viterbi_proj_fast` prunes `91–99%` of candidate windows with a single `float32` comparison and zero runtime mode branches.
   - Because smoothed motif log-PWMs satisfy $\log p_m \le 0$ everywhere (including under `--seq-weight-cap-len`) and $\log \Phi(z) \le 0$, evaluating the cheap PWM lookup sum *before* transcendental `_log_norm_cdf` (`math.erfc`) yields an exact upper bound that skips ~70% of remaining CDF evaluations with bit-exact Viterbi parity (within `float32` rounding; verified by `scripts/check_viterbi_paths.py --exact-only`).
   - 1-byte `has_motif_end` guards in `_dp_single_grouped` / `_dp_two_state_grouped` skip the length-group scan on >95% of positions with zero ending motifs (~1.3–2.0× faster Viterbi; `13k–80k seq/s` on 8 CPUs).
5. **Two-pass active-halo Forward–Backward & MEA posterior decoding (`--posteriors`, `--decode-mode posterior`, `forward_backward.py`):**
   - **Viterbi + `--posteriors`:** Pass 1 runs the tight Viterbi path (skipping Forward–Backward completely on 0-hit sequences). Pass 2 populates `group_lse` within merged `max_L + 40` bp hit halos at `20`-nat margin (preserving all non-halo Viterbi cells), then runs `_fb_single_grouped` / `_fb_two_state_grouped` with 1-byte `has_lse_start` / `has_lse_end` guards and an exact `-37.0`-nat `_logaddexp` shortcut (`0` ULP error in `float64`), achieving `max |ΔP| ≤ 1.7e-5` vs. exact unpruned Forward–Backward at 1.5–2.6× faster runtime.
   - **MEA posterior decoding (`--decode-mode posterior`):** Pass 1 uses the exact logit seed bound $P(m, s \mid X, S) \ge p_{\min} \implies \Delta(m, s) \ge \operatorname{logit}(p_{\min})$ (`_find_posterior_seeds_proj_fast`) to skip 0-seed sequences and quiet flanks via `float32` Stage-0 pruning; Pass 2 populates `group_lse` inside merged seed halos and collects surviving candidates in a single pass (`_fill_halo_lse_and_collect`), then executes `_fb_*_grouped` and $O(N + n_\text{cand})$ sparse MEA DP (`_mea_dp_sparse_into`), matching dense `decode_posterior` hit-for-hit at `1.03–1.9×` the runtime of `viterbi + --posteriors`.
6. **Fast QC & vector SVG reporting:** `eval/reconstruction.py:_eval_batch_nonoverlap` computes global/per-sequence projected & hypothetical $R^2$ and empirical Hit CWMs in a single compiled Numba pass; `metaplot.py` extracts BigWig slices across threads with `figwig`; and `report/svg.py` renders all motif logos, histograms, and metaplots as compact vector SVGs using cached font glyph paths.
