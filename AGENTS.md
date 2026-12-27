# AGENTS.md

This file provides guidance for coding agents when working with code in this repository.

## Project Overview

**HMMMPH** (Hidden Markov Model Motif Phinder) is a Python bioinformatics tool for annotating attribution maps from sequence-to-function deep learning models. Given a curated set of transcription factor (TF) binding motifs (produced via TFModisco + manual curation), the goal is to map those motifs back onto raw attribution maps — explaining each attribution map as a sparse composition of known motifs plus background.

## Development Setup

`dev` dependencies (`pytest`, `ruff`, `ty`) are declared in `[dependency-groups]` (PEP 735) in `pyproject.toml`, so `uv sync` installs the editable package and dev tools into `.venv` automatically:

```bash
uv sync                          # create/sync .venv with package + dev group
```

If the sandbox cannot write to the default uv cache, keep the cache in the repo:

```bash
UV_CACHE_DIR=.uv-cache uv sync
```

All testing, linting, and benchmarking commands must be run through the local uv
environment via `uv run`:

```bash
uv run pytest                    # run all tests
uv run pytest tests/test_foo.py  # run a single test file
uv run ruff check src/ scripts/ tests/
uv run ruff format --check src/ scripts/ tests/
uv run ty check src/
uv run python scripts/benchmark_decode_throughput.py --help
```

## Architecture

See `docs/architecture.md` for the current subpackage & performance architecture, `docs/model-and-calibration.md` for emission/calibration details, `docs/benchmarks.md` for K562 PRO-cap benchmarks, and `historical_notes/` for archived pre-redesign audits and early design logs.

**Semi-Markov HMM** over joint (base, attribution) observations:

- **States:** two-state background (`bg_quiet` + sticky `bg_active`, or `single`) + forward & reverse-complement motif states; each motif state emits exactly $L_m$ consecutive positions
- **Observations:** at each position — DNA base $b_i$ (Dirichlet-smoothed PWM, default `--seq-weight 0.25`) and attributions in `projected` (default: OHE-masked `contrib_scores`, compatible with `.npz` or `--attr-bw` + `--fasta`), `adaptive` (recommended opt-in for PRO-cap / short $L_m \le 5$ motifs on 4-channel `.npz`, sharing a projected background), `hybrid` (projected + 4-channel `hypothetical_contribs`), or `hypothetical` mode
- **Emission:** default `window_t` (exact closed-form multivariate window Student-t marginalizing both positive amplitude $\alpha > 0$ and window scale, default `--window-t-df 12.0 --alpha-prior half_normal --min-alpha 0.25 --active-bg-quantile 65.0 --expected-gap 10.0 --seqlet-exponent 0.5`; optional Precision-First `--active-bg-quantile 75 --expected-gap 20` and High-Recall `--active-bg-quantile 60 --expected-gap 5` alternatives); also supports `gaussian_bayes`, `student_t`, and legacy `gaussian`
- **Inference:** exact length-grouped semi-Markov Viterbi MAP decoding with exact two-pass active-halo Forward–Backward posteriors enabled by default (`--posteriors`, emitting `llr`, `hit_cosine`, `posterior_prob`, & `motif_occupancy` with `--min-posterior 0.0` for post-hoc filtering; `--no-posteriors` skips FB), powered by `nogil` Numba + bucketed OpenBLAS `float32` `SGEMM` + exact Stage-0 + branch-and-bound lazy PWM scoring over 2-bit byte-packed DNA

**Implementation status:** core annotation, calibration, evaluation, Fi-NeMo-style reporting with `figwig` signal metaplots, and performance optimizations are implemented. Run the full `uv run pytest` suite before release or handoff.

**Source layout:**

- `src/hmmmph/types.py` — `Motif`, `AttributionMap`, `AttributionBatch` (2-bit DNA byte-packing), `Annotation`, `GenomicHit`, `SeqletInterval`
- `src/hmmmph/emission/` — emission score precomputation (`params.py`: `EmissionParams`, PWM smoothing, SGEMM bucket packing; `gaussian.py`: legacy plug-in MLE; `models.py`: `window_t`, `gaussian_bayes`, & `student_t` Numba kernels; `scoring.py`: `score_matrix` / `score_matrix_arrays`)
- `src/hmmmph/viterbi/` — semi-Markov Viterbi & Forward–Backward decoder (`params.py`: `ViterbiDecoderParams`, two-state transitions, chunked worker runner; `dp.py`: sparsity-guarded single/two-state length-grouped Numba DP/traceback kernels; `forward_backward.py`: compiled length-grouped semi-Markov Forward–Backward posterior kernels & `ForwardBackwardResult`; `fused_gb.py`: zero-GIL minibatch SGEMM + `float32` Stage-0 + PWM-before-CDF + two-pass active-halo FB `window_t` / `gaussian_bayes` decoder; `decoder.py`: `ViterbiDecoder`, `viterbi`, `annotate`)
- `src/hmmmph/params.py` — `HMMParams`, `fit_sigma2`, `fit_sigma2_bg`, `fit_student_t_scale`, `fit_active_bg_scale`, `fit_alpha_priors`, `fit_seqlet_coherence`, `apply_sigma2_floor`, `make_trans_motif`
- `src/hmmmph/io/` — `modisco.py` (TF-MoDISco HDF5 motifs, CWMs, seqlets), `npz.py` (streaming 2-bit `.npz` `load_attribution_batch` / `iter_attribution_batches` / `load_attribution_maps`), `bigwig.py` (indexed FASTA + `figwig` contribution BigWig `load_attribution_batch_from_bigwig` / `iter_attribution_batches_from_bigwig`), `annotations.py` (TSV, incremental `AnnotationWriter`, `GenomicHitCollector`, `regions.npz`/BED, genomic export/dedup, Fi-NeMo hit loaders)
- `src/hmmmph/eval/` — QC evaluation (`types.py`: summary dataclasses; `metrics.py`: seqlet recall, fragmentation, null FPR generators; `reconstruction.py`: compiled single-pass Numba $R^2$ & Hit–Seqlet CWM similarity; `suite.py`: `evaluate_annotations`)
- `src/hmmmph/metaplot.py` — stranded & unstranded hit-centered signal metaplots via `figwig` BigWig I/O or `.npz` tracks
- `src/hmmmph/report/` — Fi-NeMo-style HTML report (`svg.py`: vector SVG logos, histograms, metaplots; `plots.py`: global QC scatters & co-occurrence heatmap; `builder.py`: `write_report` & companion TSVs; `template.html`: Jinja2 HTML/CSS template)
- `src/hmmmph/cli/` — CLI subcommands (`common.py`, `annotate.py`, `report.py`, `__init__.py` entrypoint)
- `src/hmmmph/calibration.py` — CWM-supported `sigma2` calibration spans
- `scripts/` — Fi-NeMo benchmark harness (`benchmark_vs_finemo.py`), calibration sweeps, motif-filter audits, and throughput benchmarking
- `tests/` — unit tests
- `docs/` — CLI reference, model & calibration guide, report QC guide, K562 benchmarks, and architecture
- `historical_notes/` — archived pre-redesign audits and early design logs
