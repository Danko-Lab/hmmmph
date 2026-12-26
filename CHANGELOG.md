# Changelog

All notable changes to **hmmmph** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-25

### Added
- **Exact semi-Markov MEA posterior decoding (`--decode-mode posterior`)**:
  - Added `ViterbiDecoder.decode_posterior`, `VALID_DECODE_MODES`, `VALID_POSTERIOR_MODES`, and `decode_mode` / `posterior_mode` / `posterior_threshold` / `posterior_min_segment_prob` parameters across `ViterbiDecoder.annotate`, `annotate_batch`, `annotate_batches`, `annotate()`, and `hmmmph annotate`.
  - Implemented compiled dense (`_mea_occupancy_dp_dense`, `_mea_segment_dp_dense`) and sparse (`_mea_dp_sparse_into`) semi-Markov Maximum Expected Accuracy DP kernels in `src/hmmmph/viterbi/forward_backward.py`, supporting both `--posterior-mode occupancy` (rescuing split-mass palindrome/paralog loci) and `--posterior-mode segment` (maximizing $\sum (P(m, s) - \tau)$ for peak precision, AUPRC, and lowest shuffled-null FPR).
  - Implemented exact two-pass active-halo MEA decoding (`_find_posterior_seeds_proj_fast`, `_find_posterior_seeds_general`, `_fill_halo_lse_and_collect`, `_posterior_minibatch_gb`) in `src/hmmmph/viterbi/fused_gb.py` using the exact logit seed bound $P(m, s) \ge p_{\min} \implies \Delta(m, s) \ge \operatorname{logit}(p_{\min})$, matching dense `decode_posterior` hit-for-hit at `1.03–1.9×` the cost of `viterbi + --posteriors`.
- **Zero-centered half-normal amplitude prior (`--alpha-prior half_normal`)**:
  - Added `mode="half_normal"` to `fit_alpha_priors` (`src/hmmmph/params.py`) using zero-centered RMS scale $\tau_{\text{rms},m} = \operatorname{clip}(\sqrt{\mu_m^2 + \tau_m^2}, 0.75, 2.0)$, and exposed `--alpha-prior {half_normal,seqlet}` in `hmmmph annotate`.
- **Sublinear seqlet-prior exponent (`--seqlet-exponent`)**:
  - Exposed `--seqlet-exponent EXP` (default `1.0`) in `hmmmph annotate`, enabling optional sublinear weighting (e.g., `--seqlet-exponent 0.5`) to rebalance high-count vs. moderate-count TFs on multi-TF chromatin assays.
- **Out-of-core streaming annotation (`--stream-batch-size`)** ([#16](https://github.com/Danko-Lab/hmmmph/pull/16)):
  - Added streaming batch iterators `iter_attribution_batches` (`.npz`) and `iter_attribution_batches_from_bigwig` (reusing open FASTA index and `figwig.BigWigReader` handles), plus exact 0-ULP out-of-core calibration samplers `sample_calibration_from_npz` and `sample_calibration_from_bigwig`.
  - Added incremental TSV writer `AnnotationWriter`, streaming genomic projection/deduplication collector `GenomicHitCollector`, and `ViterbiDecoder.annotate_batches`.
  - Wired opt-in out-of-core streaming into `hmmmph annotate` via `--stream-batch-size N` (default `0`: single-pass in-memory for minimum runtime), cutting peak RSS up to 5.2× on 270k-peak ATAC-seq (`3,175 MiB → 614 MiB` at `16,384`) and 1.5× on 56k-peak `hybrid` `.npz` with **byte-for-byte identical outputs** (zero drift).

### Changed
- **Upgraded `hmmmph annotate` defaults to exact segment-MEA posterior decoding + `--seq-weight 0.4`** (validated on 100% of peaks across 5 K562 datasets — ATAC `269,718`, DNase `210,783`, PRO-cap count & profile `56,129` each, and CTCF `45,913` — with 35 orthogonal ENCODE TF ChIP-seq pairs and core promoter grammar):
  - Switched default decoding to `--decode-mode posterior --posterior-mode segment --posterior-threshold 0.5` with `--seq-weight 0.4` (keeping `--alpha-prior seqlet` as default; pass `--decode-mode viterbi --seq-weight 0.25` to reproduce `v0.1.0` MAP calls).
  - Automatically emits exact `posterior_prob` and `motif_occupancy` columns on every hit while cutting shuffled-null FPR `-3.5%` to `-8.7%` across all 5 full datasets (`0.000/kb` zero-attribution FPR), raising orthogonal ChIP-seq precision (`+0.9%` to `+1.4%` on ATAC, DNase, and PRO-cap profile) and AUPRC, and sharpening `TATA`/`Inr` positioning and `TATA → Inr` canonical spacing (`31.6% → 32.4%`).

## [0.1.0] - 2026-12-23

### Added
- **Sub-window TF-MoDISco seqlet alignment in `hmmmph report`** ([#13](https://github.com/Danko-Lab/hmmmph/pull/13)):
  - Added `--seqlet-offset` and `--seqlet-window` to `hmmmph report` / `write_report` (and `seqlet_offset` / `max_len` to `load_seqlet_intervals`) for native seqlet-recall alignment on ENCODE GRAMMAR ChromBPNet (500 bp seqlets) and BPNet TF ChIP-seq (400 bp seqlets) inside 1,000 bp peak windows.
- **Redesigned semi-Markov HMM emission & calibration engine** ([#2](https://github.com/Danko-Lab/hmmmph/pull/2)):
  - Forward and reverse-complement motif states (`--revcomp` / `--no-revcomp`, enabled by default).
  - Shared-variance Bayesian Gaussian emission (`--emission-model gaussian_bayes`, default) with exact analytical marginalization of positive motif amplitude $\alpha > 0$ under an empirical truncated-normal prior fitted from TF-MoDISco seqlet windows (`fit_alpha_priors`), plus heavy-tailed `--emission-model student_t` and legacy plug-in MLE `--emission-model gaussian`.
  - Three attribution modes: `--attr-mode projected` (default: OHE-masked `contrib_scores`), `hybrid` (projected + 4-channel `hypothetical_contribs`), and `hypothetical`.
  - Sticky two-state background model (`--background-model two_state`, default: `bg_quiet` + `bg_active` calibrated via `fit_student_t_scale` and `fit_active_bg_scale` at `--active-bg-quantile 85.0` and `--active-bg-floor-frac 0.25`) alongside `single`.
  - Dirichlet-smoothed PWMs (`smooth_pwm`, `--pwm-pseudocount 1.0`), empirical background nucleotide frequencies (`estimate_bg_freqs`), `--seq-weight 0.25`, in-DP positive/minimum-amplitude constraints (`--min-alpha`), and smoothed TF-MoDISco seqlet-count transition priors (`--prior-mode seqlet`).
  - CWM-core motif trimming (`trim_motifs_by_contrib_scores`, `--decode-cwm-trim-threshold 0.3`) applied prior to quality filtering.
- **Fi-NeMo-style HTML QC report & signal metaplots** (`hmmmph report`, [#2](https://github.com/Danko-Lab/hmmmph/pull/2)):
  - Self-contained HTML report with vector SVG CWM logos (TF-MoDISco vs. empirical called-hit CWMs, forward & RC), seqlet/strand/any-motif recall, projected & hypothetical reconstruction $R^2$, Hit–Seqlet CWM cosine similarity, hit-density and $\alpha$ histograms, motif co-occurrence heatmap, and optional companion TSVs (`motif_report.tsv`, `motif_occurrences.tsv`).
  - Multi-threaded hit-centered signal metaplots oriented 5'→3' via `figwig` BigWig I/O (stranded `--signal-plus`/`--signal-minus` and unstranded `--signal`) or `.npz` signal tracks (`--signal-npz`).
- **Diffuse long-pattern mitigation & quality filters** ([#3](https://github.com/Danko-Lab/hmmmph/pull/3)):
  - Length-neutral transition scoring (`--length-neutral-transitions`, enabled by default) compensating geometric background stay cost across motif lengths.
  - Sequence LLR length cap (`--seq-weight-cap-len 10.0`) preventing 40–50 bp repeats/composites from dominating crisp TF motifs on sequence length alone.
  - Robust IQR/MAD amplitude prior estimation in `fit_alpha_priors`.
  - Default motif quality filters: `--min-mean-ic 0.4` and per-seqlet coherence `--min-seqlet-cosine 0.4` (`fit_seqlet_coherence`), alongside `--min-snr 0.05` (with guidance on raising `--min-snr 0.25` to exclude weak repeat copies).
- **Evaluation & benchmarking suite** ([#2](https://github.com/Danko-Lab/hmmmph/pull/2)):
  - `evaluate_annotations` (seqlet recall, reconstruction $R^2$, Hit–Seqlet CWM similarity, fragmentation/overlap, zero/shuffled null FPR generators) and `scripts/benchmark_vs_finemo.py`.
- **High-throughput CPU & memory optimizations** ([#1](https://github.com/Danko-Lab/hmmmph/pull/1), [#2](https://github.com/Danko-Lab/hmmmph/pull/2)):
  - Streaming chunked `.npz` loader with 2-bit DNA byte-packing (`AttributionBatch`, 4 bases/byte, ~3× peak RSS reduction) and `--crop-width` / `--max-sequences` slicing.
  - Length-bucketed OpenBLAS `float32` `SGEMM` + `nogil` Numba fused Viterbi DP + exact branch-and-bound lazy PWM scoring with shared-memory multi-threading (`--workers`, `--chunk-size`).
  - Single-pass compiled Numba QC evaluation and pure-Python vector SVG rendering (~2–4× faster full-dataset annotation and reporting).
- **Semi-Markov Forward–Backward posterior probabilities (`--posteriors`, `--min-posterior`, `--min-occupancy`)** ([#10](https://github.com/Danko-Lab/hmmmph/pull/10)):
  - Added compiled length-grouped semi-Markov Forward–Backward inference (`src/hmmmph/viterbi/forward_backward.py`, `ForwardBackwardResult`, `ViterbiDecoder.forward_backward`, `ViterbiDecoder.segment_posteriors`) supporting both `single` and `two_state` backgrounds and length-neutral transitions.
  - Added per-hit `posterior_prob` ($P(\text{motif } m \text{ at } [s, e) \mid X, S)$) and `motif_occupancy` (mean per-position any-motif posterior occupancy across $[s, e)$) to `Annotation`, `GenomicHit`, TSV/genomic exports, and `hmmmph report` (summary table, motif cards, and `motif_report.tsv`).
  - Integrated two-pass active-halo, margin-pruned (`20` nats, `<2.1e-9` relative path mass) Forward–Backward accumulation into the fused `gaussian_bayes` SGEMM minibatch kernel with bit-for-bit identical Viterbi calls, alongside main-path Viterbi speedups (specialized `float32` Stage-0 `projected` kernel, exact PWM-before-`_log_norm_cdf` bound, `has_motif_end` / `has_lse_{start,end}` 1-byte DP/FB guards, exact `-37`-nat `_logaddexp` shortcut, and auto-sized `--chunk-size` for multi-threaded runs; ~1.3–2.0× faster Viterbi and ~1.5–2.6× faster Forward–Backward on 8 CPUs).
- **Exact background-floor branch-and-bound pruning & compact projected `AttributionBatch`** ([#8](https://github.com/Danko-Lab/hmmmph/pull/8)):
  - Added exact 3-stage background-stay upper-bound pruning (`m_s_prec_min` + `cs_bg_a` floor before `_log_norm_cdf` and lazy PWM scoring) in `fused_gb.py` (~3.5–4.8× faster `projected` decoding and ~2× faster `hybrid` decoding with bit-for-bit identical hits).
  - Added compact 2-D `(n, N)` scalar projected `AttributionBatch` support (`projected_only=True` in `load_attribution_batch` and `load_attribution_batch_from_bigwig`, fused `_pack_ohe_and_project_chunk` Numba streaming, and `_prep_minibatch_gb_scalar`), cutting full-K562 peak RSS from `~1.4 GiB` to `~0.9 GiB`.
  - Added ridge fallback to `np.linalg.solve` on `LinAlgError` in `eval/reconstruction.py` for degenerate overlapping-hit Gram systems.
- **Contribution BigWig + FASTA input support (`--attr-bw` / `--fasta`)** ([#7](https://github.com/Danko-Lab/hmmmph/pull/7)):
  - Added `src/hmmmph/io/bigwig.py` (`load_fasta_index`, `resolve_bigwig_region_layout`, `load_attribution_batch_from_bigwig`) to load projected attribution maps directly from scalar contribution BigWigs via `figwig` and indexed FASTA (`.fai` or in-memory fallback) with zero new dependencies.
  - Wired `--attr-bw` and `--fasta` (paired with `--regions-bed` or `--regions-npz`) into both `hmmmph annotate` and `hmmmph report` (`write_report`).
- **Genomic coordinate export & overlapping-peak deduplication** ([#6](https://github.com/Danko-Lab/hmmmph/pull/6)):
  - Added `--regions-npz` / `--regions-bed` / `--region-width` / `--crop-offset`, `--output-genomic` (TSV / `.tsv.gz`), `--output-bed` (UCSC BED6 / `.bed.gz`), and `--deduplicate {exact,same_motif,any_overlap,none}` to `hmmmph annotate`.
  - Added `GenomicHit`, `project_annotations_to_genome`, `deduplicate_genomic_hits`, `write_genomic_hits_tsv`, `write_genomic_hits_bed`, `load_region_peak_names`, and transparent `.gz` support in `write_annotations` / `load_annotations`.
- **Packaging, CI, and documentation**:
  - Release-ready `pyproject.toml` with PEP 735 `[dependency-groups]` (`dev`), PEP 639 MIT license metadata, required `numba` and `figwig` dependencies, and Python 3.11–3.14 support.
  - GitHub Actions CI (`ruff check`, `ruff format --check`, `ty check src/`, `pytest` across Python 3.11–3.14, wheel/sdist build verification) and OIDC Trusted Publishing workflow for TestPyPI/PyPI.
  - Added `CHANGELOG.md`, `ROADMAP.md`, and `CONTRIBUTING.md`.

### Changed
- **Cross-assay active-background calibration defaults** ([#9](https://github.com/Danko-Lab/hmmmph/pull/9)):
  - Updated `--active-bg-quantile` default from `80.0` to `85.0` and exposed `--active-bg-floor-frac` with default `0.25` (also updated `fit_active_bg_scale` defaults), validated across PRO-cap BPNet, ENCODE GRAMMAR ChromBPNet (ATAC-seq & DNase-seq), and BPNet TF ChIP-seq (CTCF, GATA1, HNF4A).
- **Modularized core codebase into subpackages** ([#4](https://github.com/Danko-Lab/hmmmph/pull/4)):
  - Split `io.py`, `emission.py`, `viterbi.py`, `eval.py`, `report.py`, and `cli.py` into focused subpackages (`hmmmph.io`, `hmmmph.emission`, `hmmmph.viterbi`, `hmmmph.eval`, `hmmmph.report`, `hmmmph.cli`) and extracted the HTML report template to `src/hmmmph/report/template.html`.
  - Unified length-grouped Viterbi DP/traceback across `ViterbiDecoder.decode` and the fused `gaussian_bayes` minibatch path, unified compiled `eval` reconstruction across `AttributionBatch` and `list[AttributionMap]`, and deduplicated shared `.npz`/HDF5/emission/calibration helpers (~1,330 net lines removed).

### Removed
- Removed unreachable pure-NumPy fallback paths and `try: import numba` shims now that `numba>=0.59` is a required dependency ([#2](https://github.com/Danko-Lab/hmmmph/pull/2), [#4](https://github.com/Danko-Lab/hmmmph/pull/4)).
- Removed unused pre-release helpers `template_from_pwm` and `reverse_complement_motif` (use `Motif.reverse_complement()`) ([#4](https://github.com/Danko-Lab/hmmmph/pull/4)).

[Unreleased]: https://github.com/Danko-Lab/hmmmph/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Danko-Lab/hmmmph/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Danko-Lab/hmmmph/releases/tag/v0.1.0
