# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Project Overview

**HMMMPH** (Hidden Markov Model Motif Phinder) is a Python bioinformatics tool for annotating attribution maps from sequence-to-function deep learning models. Given a curated set of transcription factor (TF) binding motifs (produced via TFModisco + manual curation), the goal is to map those motifs back onto raw attribution maps — explaining each attribution map as a sparse composition of known motifs plus background.

## Development Setup

```bash
uv venv .venv                    # create the repo-local virtual environment
uv pip install -e ".[dev]"       # install package + dev deps into .venv
```

If the sandbox cannot write to the default uv cache, keep the cache in the repo:

```bash
UV_CACHE_DIR=.uv-cache uv venv .venv
UV_CACHE_DIR=.uv-cache uv pip install -e ".[dev]"
```

All testing, linting, and benchmarking commands must be run through the local uv
environment via `uv run`:

```bash
uv run pytest                    # run all tests
uv run pytest tests/test_foo.py  # run a single test file
uv run ruff check src/ scripts/ tests/
uv run ruff format src/ scripts/ tests/
uv run python scripts/benchmark_decode_throughput.py --help
```

## Architecture

See `notes/idea_log.md` for full design discussion and `notes/implementation_plan.md` for the build roadmap.

**Semi-Markov HMM** over joint (base, attribution) observations:

- **States:** one background state + K motif states; each motif state emits exactly $L_m$ consecutive positions
- **Observations:** at each position — DNA base $b_i$ (PWM term) and full 4-channel hypothetical attribution vector $\mathbf{a}_i$ (Gaussian term)
- **Emission:** $p_m(b_i \mid j) \times \prod_{b'} \mathcal{N}(a_{i,b'} \mid \hat\alpha \cdot F_{m}[b', j],\ \sigma^2)$, where template $F_m$ is `mean_hyp_contrib` from TFModisco and amplitude $\hat\alpha$ is analytically optimized out (closed-form MLE)
- **Inference:** Viterbi (best segmentation); forward-backward deferred to v2

**Implementation status:** core annotation, calibration, reporting, and diagnostics are
implemented. Run the full `uv run pytest` suite before release or handoff.

**Source layout:**

- `src/hmmmph/types.py` — `Motif`, `AttributionMap`, `Annotation` dataclasses
- `src/hmmmph/emission.py` — score matrix precomputation (vectorized, no loops over positions)
- `src/hmmmph/viterbi.py` — semi-Markov Viterbi decoder; `viterbi()` (raw DP) and `annotate()` (public API)
- `src/hmmmph/params.py` — `HMMParams`, `fit_sigma2`, `fit_sigma2_bg`, `apply_sigma2_floor`, `make_trans_motif`
- `src/hmmmph/io.py` — TFModisco HDF5 I/O; npz loading with `arr_0`-first fallback
- `src/hmmmph/cli.py` — `hmmmph annotate` and `hmmmph report` subcommands
- `src/hmmmph/report.py` — self-contained HTML report (sequence logos, alpha histograms, co-occurrence heatmap)
- `src/hmmmph/calibration.py` — CWM-supported sigma2 calibration spans
- `scripts/` — calibration sweeps, motif-filter audits, decoder checks, and throughput benchmarking
- `tests/` — unit tests
- `notes/` — design notes and implementation plan
