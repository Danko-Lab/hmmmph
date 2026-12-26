# Contributing to hmmmph

Thank you for your interest in contributing to **hmmmph**! This guide covers local development setup, code quality checks, architecture conventions, benchmarking, and the release process.

## Development Setup

`hmmmph` uses [uv](https://docs.astral.sh/uv/) for environment and dependency management. Core dependencies (`numpy`, `numba`, `h5py`, `tqdm`, `matplotlib`, `jinja2`, `figwig`) and the PEP 735 `[dependency-groups] dev` tools (`pytest`, `ruff`, `ty`) are defined in `pyproject.toml` and pinned in `uv.lock`.

```bash
git clone https://github.com/Danko-Lab/hmmmph.git
cd hmmmph
uv sync                          # create/sync .venv with editable package + dev tools
```

If you are in an environment where the default uv cache directory is not writable (e.g., restricted sandboxes or HPC filesystems), keep the cache local to the repository:

```bash
UV_CACHE_DIR=.uv-cache uv sync
```

Alternatively, with plain `pip`:

```bash
pip install -e .
pip install pytest ruff ty
```

## Running Tests & Quality Checks

All checks run automatically in GitHub Actions (`.github/workflows/ci.yml`) across **Python 3.11–3.14**. Run the full suite locally before opening a pull request:

```bash
uv run pytest                                   # run unit & integration test suite
uv run pytest tests/test_viterbi.py             # run a single test module
uv run ruff check src/ scripts/ tests/          # lint (E, F, I rules; line-length 100)
uv run ruff format --check src/ scripts/ tests/ # formatting check
uv run ty check src/                            # static type check
uv build                                        # verify sdist + wheel build
```

To auto-format code before committing:

```bash
uv run ruff format src/ scripts/ tests/
uv run ruff check --fix src/ scripts/ tests/
```

## Project Layout

```text
src/hmmmph/
├── types.py          # Motif, AttributionMap, AttributionBatch (2-bit DNA), Annotation, SeqletInterval
├── params.py         # HMMParams and calibration estimators (sigma2, alpha priors, coherence, transitions)
├── calibration.py    # CWM-supported sigma2 calibration spans
├── metaplot.py       # Stranded & unstranded hit-centered metaplots (figwig BigWig & .npz)
├── io/               # TF-MoDISco HDF5, streaming 2-bit .npz & BigWig, annotations & genomic export
├── emission/         # EmissionParams, PWM smoothing, SGEMM packing, gaussian_bayes / student_t / gaussian
├── viterbi/          # Semi-Markov Viterbi & Forward–Backward/MEA kernels, fused SGEMM decoder, ViterbiDecoder
├── eval/             # Seqlet recall, compiled reconstruction R^2, Hit-Seqlet CWM similarity, null FPR
├── report/           # Vector SVG logos/hists/metaplots, global QC plots, HTML builder & template.html
└── cli/              # `hmmmph annotate` and `hmmmph report` CLI subcommands
```

### Key Architectural Invariants
- **Keep `hmmmph annotate` fast to import:** avoid importing `matplotlib` or `jinja2` at module top level outside `hmmmph.report` (the CLI lazy-imports `hmmmph.report` inside `cli/report.py`).
- **Preserve numerical parity across decode paths:** any change to `viterbi/fused_gb.py` or `emission/` must stay exact against the reference `score_matrix` + `ViterbiDecoder.decode` path. Verify with:
  ```bash
  uv run python scripts/check_viterbi_paths.py --exact-only
  ```
- **Avoid Numba/GIL regressions:** performance-critical loops use `@numba.njit(cache=True, nogil=True)` over shared read-only `AttributionBatch` arrays with OpenBLAS pinned to 1 thread per worker (`_single_thread_blas`).

## Benchmarking

For changes affecting decoding speed, calibration, or hit quality:

```bash
# Emission & Viterbi throughput microbenchmark
uv run python scripts/benchmark_decode_throughput.py --help

# End-to-end accuracy & null-FPR comparison against TF-MoDISco seqlets and Fi-NeMo
uv run python scripts/benchmark_vs_finemo.py \
  --motifs motifs.h5 --attr attr.npz --ohe ohe.npz \
  --output-dir bench_out \
  --finemo-hits finemo/hits.tsv \
  --models gaussian_bayes:hybrid:two_state gaussian_bayes:projected:two_state \
  --run-null-fpr
```

## Pull Request Guidelines

1. Branch from `main` with a descriptive name (e.g., `feat/...`, `fix/...`, `docs/...`, `refactor/...`).
2. Keep PRs focused on a single logical change and add or update unit tests in `tests/`.
3. Ensure `ruff check`, `ruff format --check`, `ty check src/`, and `pytest` all pass cleanly.
4. Update `CHANGELOG.md` (under `## [Unreleased]`) and relevant documentation for user-facing changes.

## Releasing (Maintainers)

Publishing is automated via `.github/workflows/publish.yml` using PyPI Trusted Publishing (OIDC):

1. Bump `version` in `pyproject.toml`, move `## [Unreleased]` items into a dated version heading in `CHANGELOG.md`, and merge to `main`.
2. Optionally trigger **Publish → `workflow_dispatch` → `testpypi`** to dry-run the package upload.
3. Create a GitHub Release tagged `vX.Y.Z` matching `pyproject.toml` (the workflow verifies the tag matches `uv version --short`, builds/tests the wheel, and publishes to PyPI).
