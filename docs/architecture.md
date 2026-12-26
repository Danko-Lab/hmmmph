# Architecture & Performance

Internal architecture, data model, and CPU/memory optimization strategy of **hmmmph**.

---

## Package Layout

Dependencies flow strictly downward (no circular imports). `hmmmph.report` is lazy-imported inside `cli/report.py` so `hmmmph annotate` never pays `matplotlib` or `jinja2` startup overhead.

```text
src/hmmmph/
├── types.py                  # Motif, AttributionMap, AttributionBatch, Annotation, SeqletInterval
├── params.py                 # HMMParams and empirical background, sigma2, alpha, & coherence fits
├── calibration.py            # CWM-supported calibration spans (make_sigma2_calibration_inputs)
├── metaplot.py               # Stranded & unstranded hit-centered metaplots (figwig BigWig & .npz)
├── io/
│   ├── npz.py                # Chunked & out-of-core .npz streaming and seekable sampling
│   ├── bigwig.py             # Indexed FASTA + figwig contribution BigWig streaming
│   ├── modisco.py            # TF-MoDISco HDF5 motif, CWM, and seqlet loaders
│   └── annotations.py        # AnnotationWriter, GenomicHitCollector, TSV/BED, regions.npz/BED
├── emission/
│   ├── params.py             # EmissionParams, Dirichlet PWM smoothing, SGEMM bucket packing
│   ├── gaussian.py           # Legacy plug-in MLE Gaussian emission
│   ├── models.py             # Compiled gaussian_bayes and student_t Numba kernels
│   └── scoring.py            # Unified score_matrix / score_matrix_arrays dispatcher
├── viterbi/
│   ├── params.py             # ViterbiDecoderParams, two-state transitions, _run_chunked
│   ├── dp.py                 # Single- & two-state length-grouped Numba DP and traceback
│   ├── forward_backward.py   # Compiled semi-Markov Forward–Backward and MEA DP kernels
│   ├── fused_gb.py           # Zero-GIL SGEMM + branch-and-bound + active-halo gaussian_bayes
│   └── decoder.py            # ViterbiDecoder, viterbi(), and annotate() public API
├── eval/
│   ├── types.py              # EvalReport and per-motif / bucket / recall / R^2 dataclasses
│   ├── metrics.py            # Seqlet recall, hit fragmentation, zero/shuffled null generators
│   ├── reconstruction.py     # Single-pass Numba R^2 and empirical Hit CWM similarity
│   └── suite.py              # evaluate_annotations() orchestrator
├── report/
│   ├── svg.py                # Pure-Python vector SVG CWM logos, histograms, and metaplots
│   ├── plots.py              # Global Matplotlib PNG scatters and co-occurrence heatmap
│   ├── builder.py            # write_report() and companion TSV writers
│   └── template.html         # Jinja2 HTML/CSS template (packaged via importlib.resources)
└── cli/
    ├── common.py             # Shared dataset CLI flags, RSS/timing logger
    ├── annotate.py           # `hmmmph annotate` subcommand, filtering, and calibration
    └── report.py             # `hmmmph report` subcommand (lazy-imports hmmmph.report)
```

---

## Core Data Model (`src/hmmmph/types.py`)

- **`Motif`**: stores `name`, `pwm` `(4, L)`, `mean_hyp_contrib` `(4, L)`, optional `contrib_scores` `(4, L)` (via `cwm_contrib`), `strand` (`+`/`-`), and `n_seqlets`. `reverse_complement()` reverses both axes and flips `strand`; `expand_revcomp_motifs()` interleaves forward and reverse-complement pairs.
- **`AttributionMap`**: single-sequence container (`sequence: str`, `attributions: (4, N)`).
- **`AttributionBatch`**: contiguous dataset container for batch decoding:
  - `packed_bases`: 2-bit byte-packed DNA (4 bases/byte; ~14 MiB for 56k × 1 kb).
  - `attributions`: `float32` array shaped `(M, N)` in compact scalar `projected` mode (default, including `--attr-bw`), or `(M, 4, N)` in dense `hybrid`/`hypothetical` mode.
  - Streamed directly from `.npz` or BigWigs without materializing uncropped arrays or Python strings.
- **`Annotation` / `GenomicHit` / `SeqletInterval`**: half-open `[start, end)` motif hits (`motif_name`, `strand`, `alpha`, `log_score`, optional `posterior_prob` and `motif_occupancy`), genomic projections, and TF-MoDISco seqlet intervals.

---

## High-Throughput Decoding Engine

For the default `gaussian_bayes` emission model, `ViterbiDecoder.annotate_batch` dispatches into `viterbi/fused_gb.py:annotate_batch_gaussian_bayes`.

### Out-of-Core Streaming I/O (`io/npz.py`, `io/bigwig.py`, `io/annotations.py`)

- Default `--stream-batch-size 0` loads all sequences in one pass for minimum wall time.
- Opt-in `--stream-batch-size N` (e.g., `65536` or `16384`) caps RAM at genome scale while producing **byte-for-byte identical** outputs:
  - **Exact calibration:** `sample_calibration_from_bigwig` queries ≤ 20,000 single-bp BigWig positions plus sequential FASTA base counts; `sample_calibration_from_npz` uses `O(M)` row seeks on `ZIP_STORED` or a low-RAM chunked scan on `ZIP_DEFLATED`, matching full-load calibration to 0 ULPs.
  - **Incremental output:** each batch is decoded, written via `AnnotationWriter`, deduplicated via `GenomicHitCollector`, and freed immediately (up to 5.2× lower peak RSS; ~614 MiB on 270k × 1 kb ATAC-seq).

### Shared-Memory Parallelism & Bucketed `SGEMM`

- `--workers N` uses `ThreadPoolExecutor` over shared read-only `AttributionBatch` arrays (zero pickling or forked RAM duplication), with per-thread reusable `_MinibatchBuffers` and auto-sized chunks (`32–256`).
- `emission/params.py:_build_sgemm_buckets` uses 1-D DP to partition motifs into ≤ 4 padded length buckets, then mini-batches (`B = 8`) compute sliding attribution inner products via `float32` `np.matmul(..., out=...)` with BLAS pinned to 1 thread per worker (`_single_thread_blas`).

### Stage-0 Pruning, Branch-and-Bound & Sparsity-Guarded Viterbi

- **Stage-0 pruning:** precomputed per-motif background-stay lower bounds (`m_s_prec_min`, `m_ip_min_f32`) eliminate 91–99% of candidate windows with one `float32` comparison and no runtime mode branches.
- **PWM-before-CDF bound:** because smoothed motif log-PWMs satisfy $\log p_m \le 0$ and $\log \Phi(z) \le 0$, evaluating the cheap PWM sum before transcendental `_log_norm_cdf` (`erfc`) skips ~70% of remaining CDF evaluations with exact Viterbi parity (within `float32` rounding).
- **Sparsity-guarded DP:** 1-byte `has_motif_end` guards in `_dp_single_grouped` and `_dp_two_state_grouped` skip length-group scans on >95% of positions with zero ending motifs.

### Active-Halo Forward–Backward & MEA Posterior Decoding (`forward_backward.py`)

- **Viterbi + `--posteriors`:** Pass 1 runs Viterbi and skips Forward–Backward on 0-hit sequences. Pass 2 populates `group_lse` inside merged `max_L + 40` bp hit halos (20-nat margin), then runs guarded `_fb_*_grouped` with an exact `-37.0`-nat `_logaddexp` shortcut (0 ULP error in `float64`), achieving $\max |\Delta P| \le 1.7 \times 10^{-5}$ vs. unpruned Forward–Backward.
- **MEA posterior decoding (`--decode-mode posterior`):** Pass 1 finds candidate seeds using the exact bound $P(m, s \mid X, S) \ge p_{\min} \implies \Delta(m, s) \ge \operatorname{logit}(p_{\min})$ (`_find_posterior_seeds_proj_fast`), skipping 0-seed sequences and quiet flanks via `float32` Stage-0 pruning. Pass 2 fills `group_lse` inside merged seed halos and collects surviving candidates in a single pass (`_fill_halo_lse_and_collect`), then executes `_fb_*_grouped` and $O(N + n_{\text{cand}})$ sparse MEA DP (`_mea_dp_sparse_into`), matching dense `decode_posterior` hit-for-hit.

### Single-Pass QC & Vector SVG Reporting (`eval/`, `metaplot.py`, `report/`)

- `eval/reconstruction.py:_eval_batch_nonoverlap` computes global/per-sequence $R^2$ and empirical Hit CWMs in one compiled Numba pass.
- `metaplot.py` extracts BigWig signal slices across threads via `figwig`.
- `report/svg.py` renders motif logos, histograms, and metaplots as compact vector SVGs using cached glyph paths.
