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

See `notes/architecture_review_and_redesign.md` for the redesigned architecture, `notes/k562_benchmark_results.md` for K562 PRO-cap benchmarks, and `notes/idea_log.md` for original design notes.

**Semi-Markov HMM** over joint (base, attribution) observations:

- **States:** two-state background (`bg_quiet` + sticky `bg_active`, or `single`) + forward & reverse-complement motif states; each motif state emits exactly $L_m$ consecutive positions
- **Observations:** at each position — DNA base $b_i$ (Dirichlet-smoothed PWM, default `--seq-weight 0.25`) and attributions in `hybrid` (default: projected `contrib_scores` + 4-channel `hypothetical_contribs`), `projected`, or `hypothetical` mode
- **Emission:** default `gaussian_bayes` (shared variance with exact marginalized truncated-normal prior on $\alpha > 0$); also supports `student_t` (heavy-tailed with Log-Normal prior) and legacy `gaussian`
- **Inference:** exact length-grouped semi-Markov Viterbi (`nogil` Numba + bucketed OpenBLAS `float32` `SGEMM` + branch-and-bound lazy PWM scoring over 2-bit byte-packed DNA)

**Implementation status:** core annotation, calibration, evaluation, Fi-NeMo-style reporting with `figwig` signal metaplots, and performance optimizations are implemented. Run the full `uv run pytest` suite before release or handoff.

**Source layout:**

- `src/hmmmph/types.py` — `Motif`, `AttributionMap`, `AttributionBatch` (2-bit DNA byte-packing), `Annotation`, `SeqletInterval`
- `src/hmmmph/emission.py` — emission score precomputation, `EmissionParams`, DP length-bucket packing for `SGEMM`, `gaussian_bayes` / `student_t` / `gaussian` kernels
- `src/hmmmph/viterbi.py` — semi-Markov Viterbi decoder (`ViterbiDecoder`, `annotate_batch`, single/two-state & length-grouped Numba kernels)
- `src/hmmmph/params.py` — `HMMParams`, `fit_sigma2`, `fit_sigma2_bg`, `fit_student_t_scale`, `fit_active_bg_scale`, `fit_alpha_priors`, `apply_sigma2_floor`, `make_trans_motif`
- `src/hmmmph/io.py` — TF-MoDISco HDF5 I/O, chunked streaming `.npz` `load_attribution_batch`, Fi-NeMo hit & `regions.npz`/BED loaders
- `src/hmmmph/eval.py` — single-pass Numba QC evaluation (seqlet/strand recall, projected & hypothetical $R^2$, empirical Hit–Seqlet CWM similarity, fragmentation, null FPR generators)
- `src/hmmmph/metaplot.py` — stranded & unstranded hit-centered signal metaplots via `figwig` BigWig I/O or `.npz` tracks
- `src/hmmmph/report.py` — self-contained Fi-NeMo-style HTML report (vector SVG CWM logos, metaplots, histograms, global QC scatters, co-occurrence heatmap, companion TSVs)
- `src/hmmmph/cli.py` — `hmmmph annotate` and `hmmmph report` subcommands
- `src/hmmmph/calibration.py` — CWM-supported `sigma2` calibration spans
- `scripts/` — Fi-NeMo benchmark harness (`benchmark_vs_finemo.py`), calibration sweeps, motif-filter audits, and throughput benchmarking
- `tests/` — unit tests
- `notes/` — architecture review, K562 benchmark results, design notes, and implementation plan
