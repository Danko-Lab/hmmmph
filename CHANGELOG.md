# Changelog

All notable changes to **hmmmph** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-27

### Added
- **Opt-in length-adaptive attribution mode (`--attr-mode adaptive`, `--short-motif-max-len 5`)**:
  - Recommended opt-in mode for PRO-cap and other assays with ultra-short (`L ≤ 5` bp) motifs when 4-channel DeepLIFT/SHAP `.npz` inputs are available: scores trimmed motifs with `L ≤ --short-motif-max-len` using 4-channel `hybrid` attributions (`--hybrid-proj-weight 0.5`) and longer motifs (`L > 5`) using `projected` attributions under an exact shared projected background, maintaining exact Viterbi and active-halo Forward–Backward parity across both `window_t` and `gaussian_bayes`.
  - Automatically falls back to compact scalar `projected` mode with zero memory/runtime overhead on 1-channel BigWig (`--attr-bw`) inputs or motif sets where all motifs exceed `--short-motif-max-len`.
  - Across all 147 quality-passing ENCODE PRO-cap datasets (`17.25M` windows; median `35s`/head on 16 CPUs), beats both `projected` mode and post-processed Fi-NeMo filtered on **88/89 (98.9%)** datasets for canonical 25–35 bp `TATA → Inr` spacing (`59.7%` default / `68.8%` at `P(any) >= 0.8` vs. `47.0%` / `55.8%` `projected` and `17.6%` Fi-NeMo filtered; **29.9–45.5×** vs. `2.3×` 28 bp `TATA → CA-Inr` SNR), nearly doubles 5 bp `TA-Inr` TSS precision (`0.201 → 0.365`, **128/134** datasets) while cutting fragmentation `3.5×` (`19.1% → 5.5%`, **6.0×** below Fi-NeMo filtered), lifts 4 bp `CA-Inr` precision (`0.471 → 0.515`, **143/147** datasets) and hit count (`+6.5%`), and flips both Initiators to matched top-`N` wins (**99/134** `TA-Inr`, **81/147** `CA-Inr`, **994/1,264** total PRO-cap pairs).

### Changed
- **Upgraded `hmmmph annotate` defaults to `--min-alpha 0.25 --seq-weight 0.25`** (validated across all 147 quality-passing ENCODE PRO-cap datasets [94 biosamples, `17.25M` windows] and 16 ENCODE GRAMMAR ChromBPNet/BPNet models across 5 Tier-1 cell lines [`2.31M` peaks, `285` orthogonal ChIP-seq pairs]):
  - Enforcing `--min-alpha 0.25` with `--seq-weight 0.25` suppresses low-amplitude sequence-driven false positives while tightening exact Stage-0 pruning, lifting orthogonal ChIP-seq precision `+3.2–3.9 pp`, F1 `+1.4 pp`, and speeding up CPU decoding **`2.1–2.3×`** (`35.3s` end-to-end with `--posteriors` on 269,718 K562 ATAC peaks on 16 CPUs vs. `1,141.4s` for Fi-NeMo v0.42 on NVIDIA A100-80GB = **`32.3×`** end-to-end speedup; `7.6–39.8×` across all 5 K562 datasets in `622–898 MiB` streaming RSS).
  - Across all 16 ENCODE GRAMMAR models (`n = 285` pairs), `v0.4.0` default beats Fi-NeMo (`λ = 0.7`) on **274/285 (96.1%)** precision (`0.324` vs. `0.234`), **271/285 (95.1%)** hit-level AUPRC (`0.456` vs. `0.403`; **273/285 = 95.8%** and `0.463` at `P(any) >= 0.8`), and **209/285 (73.3%)** F1 (`0.280` vs. `0.246`) with **`8.0–8.9×`** lower self-fragmentation, while every `v0.4.0` operating point sits strictly above the Fi-NeMo (`λ = 0.7–0.9`) Pareto frontier.
  - Across 147 ENCODE PRO-cap datasets, `v0.4.0` (`projected` default) sharpens canonical 28 bp `TATA → Inr` 1-bp SNR **`9.3–14.2×`** (`21.5–32.6×` vs. `2.3×` for post-processed Fi-NeMo filtered; **88/89** dataset wins) and wins **780/799 (97.6%)** count-head matched top-`N` pairs (further lifted to **`13.0–19.8×`** SNR and **994/1,264** total matched top-`N` wins with `--attr-mode adaptive`).
  - Pass `--min-alpha 0.0 --seq-weight 0.4` to reproduce `v0.3.0` default calls.

## [0.3.0] - 2026-12-26

### Added
- **Multivariate window Student-t emission model (`--emission-model window_t`, `--window-t-df`)**:
  - Added exact closed-form Normal–Inverse-Gamma marginal likelihood (`_score_matrix_window_t`, `precompute_window_t_constants`) marginalizing both positive amplitude $\alpha > 0$ and per-window noise scale $\lambda \sim \mathrm{Gamma}(\nu/2, \nu/2)$ across `projected`, `hybrid`, and `hypothetical` attribution modes (reducing bit-for-bit to `gaussian_bayes` as $\nu \to \infty$ while suppressing high-energy, low-cosine outlier spikes).
  - Integrated `window_t` into the fused zero-GIL minibatch SGEMM engine (`src/hmmmph/viterbi/fused_gb.py`) with a provably zero-false-prune `float32` Stage-0 screen (`_score_viterbi_proj_fast_wint`) and exact two-pass active-halo Forward–Backward posteriors (`7.8k–59.5k seq/s` Viterbi-only and `2.4k–29.8k seq/s` with `--posteriors` on 16 CPUs).
- **Per-hit `llr` and `hit_cosine` output metrics**:
  - Added optional `llr` (net log-likelihood ratio over the active background state) and `hit_cosine` (observed attribution window to motif CWM cosine similarity in `[-1, 1]`) fields to `Annotation` and `GenomicHit`, emitted automatically by `hmmmph annotate` in both peak-local and `--output-genomic` TSVs and round-tripped by `load_annotations` / `AnnotationWriter` / `write_annotations` / `write_genomic_hits_tsv`.

### Changed
- **Upgraded `hmmmph annotate` defaults to `window_t` Balanced Sweet Spot (validated on 100% of peaks across 5 K562 datasets — `638,456` peaks total, 35 orthogonal ENCODE TF ChIP-seq pairs, and GENCODE v49 promoter grammar)**:
  - Default emission & calibration flags are now `--emission-model window_t --window-t-df 12.0 --active-bg-quantile 65.0 --expected-gap 10.0 --seqlet-exponent 0.5 --alpha-prior half_normal --seq-weight 0.4 --posteriors`.
  - Boosts hit counts **`+50%`** over `v0.2.0` (`1.87M` vs. `1.25M` across 35 TF pairs, `+5.0%` ChIP recall), improves `TATA → Inr` canonical spacing (`31.3% → 50.3%`), stays strictly above Fi-NeMo's Pareto frontier (`+1.38%` vs. `hit_coefficient`, `+0.73%` vs. `hit_correlation`), and cuts shuffled-null FPR **`2.3×`** (`2.32 → 1.02 /kb`, `0.000/kb` zero-attribution FPR; `4.4×` lower with post-hoc `motif_occupancy >= 0.8`).
  - Documented two Pareto-validated alternatives in `docs/cli.md` and `docs/benchmarks.md`: **Precision-First** (`--active-bg-quantile 75 --expected-gap 20`, `4.1×` lower shuffled FPR, `61.8%` `TATA → Inr`) and **High-Recall / Fi-NeMo-Scale** (`--active-bg-quantile 60 --expected-gap 5`, `1.91×` `v0.2.0` hit count, `92.6%` mean seqlet recall while staying above Fi-NeMo's Pareto frontier). Pass `--emission-model gaussian_bayes --active-bg-quantile 85 --expected-gap 20 --seqlet-exponent 1.0 --alpha-prior seqlet` to reproduce `v0.2.0` defaults.

## [0.2.0] - 2026-12-25

### Added
- **Out-of-core streaming annotation (`--stream-batch-size`)** ([#16](https://github.com/Danko-Lab/hmmmph/pull/16)):
  - Added streaming batch iterators `iter_attribution_batches` (`.npz`) and `iter_attribution_batches_from_bigwig` (reusing open FASTA index and `figwig.BigWigReader` handles), plus exact 0-ULP out-of-core calibration samplers `sample_calibration_from_npz` and `sample_calibration_from_bigwig`.
  - Added incremental TSV writer `AnnotationWriter`, streaming genomic projection/deduplication collector `GenomicHitCollector`, and `ViterbiDecoder.annotate_batches`.
  - Wired opt-in out-of-core streaming into `hmmmph annotate` via `--stream-batch-size N` (default `0`: single-pass in-memory for minimum runtime), cutting peak RSS up to 5.2× on 270k-peak ATAC-seq (`3,175 MiB → 614 MiB` at `16,384`) and 1.5× on 56k-peak `hybrid` `.npz` with **byte-for-byte identical outputs** (zero drift).
- **Zero-centered half-normal amplitude prior (`--alpha-prior half_normal`)**:
  - Added `mode="half_normal"` to `fit_alpha_priors` (`src/hmmmph/params.py`) using zero-centered RMS scale $\tau_{\text{rms},m} = \operatorname{clip}(\sqrt{\mu_m^2 + \tau_m^2}, 0.75, 2.0)$, and exposed `--alpha-prior {seqlet,half_normal}` (default `seqlet`) in `hmmmph annotate` for optional high-recall discovery.
- **Sublinear seqlet-prior exponent (`--seqlet-exponent`)**:
  - Exposed `--seqlet-exponent EXP` (default `1.0`) in `hmmmph annotate`, enabling optional sublinear weighting (e.g., `--seqlet-exponent 0.5`) to rebalance high-count vs. moderate-count TFs on multi-TF chromatin assays.

### Changed
- **Enabled exact Forward–Backward posteriors by default (`--posteriors`) and raised `--seq-weight` to `0.4`** (validated on 100% of peaks across 5 K562 datasets — ATAC `269,718`, DNase `210,783`, PRO-cap count & profile `56,129` each, and CTCF `45,913` — with 35 orthogonal ENCODE TF ChIP-seq pairs and core promoter grammar):
  - `hmmmph annotate` now defaults to `--posteriors` (emitting `posterior_prob` and `motif_occupancy` on every Viterbi call with `--min-posterior 0.0` so users can filter post-hoc — e.g. `posterior_prob >= 0.5` or `motif_occupancy >= 0.8` — without re-running; pass `--no-posteriors` for fastest Viterbi-only runtime).
  - Raised default `--seq-weight` from `0.25` to `0.4` (keeping `--alpha-prior seqlet`), improving seqlet recall on 4/5 full datasets, $R^2_\text{proj}$ on 4/5, lowering shuffled-null FPR on 4/5 (`0.000/kb` zero-attribution FPR), and lifting orthogonal ChIP-seq F1 and exclusive-hit enrichment on all 4 assays (`34/35` precision wins and `33/35` AUPRC wins vs. Fi-NeMo). Pass `--seq-weight 0.25 --no-posteriors` to reproduce `v0.1.0` default output.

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

[Unreleased]: https://github.com/Danko-Lab/hmmmph/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/Danko-Lab/hmmmph/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Danko-Lab/hmmmph/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Danko-Lab/hmmmph/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Danko-Lab/hmmmph/releases/tag/v0.1.0
