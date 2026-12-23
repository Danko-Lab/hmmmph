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
│   ├── npz.py        # Concurrent chunked .npz streaming into 2-bit AttributionBatch + projected detection
│   ├── bigwig.py     # Indexed FASTA + figwig contribution BigWig streaming into compact projected batches
│   ├── modisco.py    # TF-MoDISco HDF5 motif, CWM, seqlet window, and seqlet interval loaders
│   └── annotations.py# Annotation TSV, Fi-NeMo hits (with overlapping-peak projection), regions.npz/BED
├── emission/
│   ├── params.py     # EmissionParams, Dirichlet smooth_pwm, information_content, DP SGEMM bucket packing
│   ├── gaussian.py   # Legacy plug-in MLE Gaussian emission
│   ├── models.py     # Compiled gaussian_bayes (marginalized truncated-normal) & student_t Numba kernels
│   └── scoring.py    # Unified score_matrix / score_matrix_arrays dispatcher
├── viterbi/
│   ├── params.py     # ViterbiDecoderParams, two-state log transitions, shared-memory _run_chunked
│   ├── dp.py         # Unified single- & two-state length-grouped Numba DP and traceback kernels
│   ├── forward_backward.py # Compiled length-grouped semi-Markov Forward–Backward posterior kernels
│   ├── fused_gb.py   # Zero-GIL minibatch SGEMM + branch-and-bound lazy PWM + optional FB gaussian_bayes decoder
│   └── decoder.py    # ViterbiDecoder (decode, forward_backward, segment_posteriors), viterbi(), annotate()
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
- **`AttributionBatch`:** compact dataset container for large runs — stores `packed_bases` (2-bit DNA packed 4 bases/byte, ~14 MiB for 56k × 1 kb), `valid_mask`, and contiguous `float32` `attributions` `(M, 4, N)` streamed directly in chunks from `.npz` without materializing uncropped arrays or Python DNA strings.
- **`Annotation` / `SeqletInterval`:** half-open `[start, end)` motif calls (`motif_name`, `strand`, `alpha`, `log_score`) and TF-MoDISco ground-truth seqlets.

---

## High-Throughput Decoding Engine (`src/hmmmph/viterbi/fused_gb.py`)

For the default `gaussian_bayes` emission model, `ViterbiDecoder.annotate_batch` dispatches into `annotate_batch_gaussian_bayes`:

1. **Concurrent chunked `.npz` streaming (`io/npz.py`):** reads `.npz` zip entries in fixed-size chunks with exact byte reads, applies `--crop-width` on the fly, and 2-bit-packs OHE bases immediately (`pack_bases_2bit`), cutting peak RSS ~3× vs. `np.load`.
2. **Shared-memory multi-threading (`--workers N`):** uses `ThreadPoolExecutor` over shared read-only `AttributionBatch` arrays with zero pickling or forked-process memory duplication, allocating per-thread reusable `_MinibatchBuffers`.
3. **DP length-bucketed OpenBLAS `float32` `SGEMM`:** `emission/params.py:_build_sgemm_buckets` uses 1-D DP to partition motifs into $\le 4$ contiguous padded length buckets, then mini-batches (`B = 8`) compute sliding attribution inner products via `np.matmul(..., out=...)` with BLAS pinned to 1 thread per worker (`_single_thread_blas`) to prevent oversubscription.
4. **Fused `nogil` Numba DP + exact branch-and-bound lazy PWM scoring:** because smoothed motif log-PWMs satisfy $\log p_m \le 0$ everywhere (including under `--seq-weight-cap-len`), the pure-attribution score plus transition cost forms an exact upper bound on the joint score. The kernel checks this bound against the current best motif in each length group before evaluating 2-bit DNA PWM sums, skipping >90% of PWM work with bit-exact Viterbi parity (within `float32` rounding; verified by `scripts/check_viterbi_paths.py --exact-only`).
5. **Fast QC & vector SVG reporting:** `eval/reconstruction.py:_eval_batch_nonoverlap` computes global/per-sequence projected & hypothetical $R^2$ and empirical Hit CWMs in a single compiled Numba pass; `metaplot.py` extracts BigWig slices across threads with `figwig`; and `report/svg.py` renders all motif logos, histograms, and metaplots as compact vector SVGs using cached font glyph paths.
