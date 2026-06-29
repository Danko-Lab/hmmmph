# Implementation Notes

This document is now a current architecture and maintenance note rather than the original
phase-by-phase build plan. See `notes/idea_log.md` for the broader mathematical design
discussion and `notes/calibration_handoff.md` for the real-data calibration handoff.

## Local environment

Use a repo-local uv virtual environment for all development, tests, and benchmarks:

```bash
uv venv .venv
uv pip install -e ".[dev]"
```

For optional numba acceleration used by longer decode benchmarks:

```bash
uv pip install -e ".[dev,fast]"
```

In sandboxed environments where the default uv cache is not writable, prefix setup and
verification commands with `UV_CACHE_DIR=.uv-cache`. Run every test, lint, diagnostic,
and benchmark through the environment with `uv run`.

## Current architecture

HMMMPH is a semi-Markov HMM over sequence bases and 4-channel hypothetical attribution
maps. The key modules are:

- `src/hmmmph/types.py`: `Motif`, `AttributionMap`, and `Annotation` dataclasses.
- `src/hmmmph/emission.py`: vectorized motif/background emission scoring and closed-form
  amplitude estimation.
- `src/hmmmph/viterbi.py`: semi-Markov Viterbi decoder plus the public `annotate` API.
- `src/hmmmph/params.py`: sigma2 fitting, background variance fitting, sigma2 floors,
  and transition-prior construction.
- `src/hmmmph/calibration.py`: calibration-only CWM support spans and sigma2 input
  cropping.
- `src/hmmmph/io.py`: TF-MoDISco HDF5 loading, NPZ loading, seqlet-window extraction,
  and annotation TSV writing.
- `src/hmmmph/cli.py`: `hmmmph annotate` and `hmmmph report`.
- `src/hmmmph/report.py`: self-contained HTML reports with CWM logos, alpha
  distributions, and co-occurrence summaries.
- `scripts/sweep_calibration_profile.py`: remote-friendly calibration/filter sweeps and
  decode profiling.
- `scripts/audit_motif_filters.py`: motif-level filter audit table.
- `scripts/diagnose_decoder_calibration.py`: legacy decoder-comparison regression check.
- `scripts/benchmark_decode_throughput.py`: focused emission, decoder, multiprocessing,
  and chunk-size benchmark on real data.

## Data model

`Motif` stores a PWM and a mean hypothetical contribution template, both shaped `(4, L)`.
The CWM template is the attribution emission target. The PWM supplies the observed-base
sequence likelihood.

`AttributionMap` stores a sequence string and a `(4, N)` attribution array. The emission
model uses all four attribution channels at each position, not just the observed base
channel.

`Annotation` stores motif name, half-open sequence coordinates, fitted alpha, and the
motif log-emission score.

## Emission model

For a motif window, the decoder scores:

```text
log p_m(sequence window) + log N(A_window | alpha_hat * F_m, sigma2_m)
```

`alpha_hat` is estimated analytically by projecting the observed attribution window onto
the motif CWM template:

```text
alpha_hat = <A, F_m> / ||F_m||^2
```

The background model uses uniform base frequencies by default and a zero-centered
Gaussian with `sigma2_bg`.

Before decoding, `score_matrix` precomputes:

- one row per motif with the best motif log-emission at each start position,
- one background row with the per-position background log-emission,
- one alpha row per motif for traceback and filtering.

## Viterbi decoder

The decoder uses a prefix-position semi-Markov recurrence. Background emits one base at a
time. Each motif emits its full length in one transition.

```text
best[j] = max(
    best[j - 1] + log_stay + bg_score[j - 1],
    max_m best[j - L_m] + log_pi_m + motif_score[m, j - L_m],
)
```

Traceback records motif starts and ends from the selected prefix transitions. Public
`annotate` returns hits sorted by start coordinate and filters `alpha <= 0` by default.
`min_alpha` can apply a stricter positive amplitude threshold.

## Parameter calibration

`fit_sigma2` estimates one residual variance per motif from matched seqlet windows:

```text
residual = window - alpha_hat * motif.mean_hyp_contrib
sigma2_m = mean(residual^2)
```

`make_sigma2_calibration_inputs` can crop only those fitting inputs to the CWM-supported
core. This addresses long TF-MoDISco seqlet windows whose flanks help alignment but should
not dominate emission variance. Cropping preserves motif names and order so the returned
`sigma2` array remains aligned to the original motif list. This calibration-only crop
does not change annotation spans or Viterbi scoring; decode-time trimming is controlled
separately by `--decode-cwm-trim-threshold`.

`fit_sigma2_bg` samples background attribution columns. `apply_sigma2_floor` then raises
`sigma2_bg` to at least `median(sigma2_m)` and floors each `sigma2_m` to
`floor_frac * sigma2_bg`. The default `floor_frac=1.0` removes the normalization bonus
from motifs with artificially small variance.

`make_trans_motif` sets a uniform transition prior:

```text
pi_m = 1 / (K * expected_gap)
sum(pi_m) = 1 / expected_gap
```

If the requested total transition mass would be too high, it is rescaled below 1 while
preserving uniform ratios. Motif length is not part of the prior.

## CLI surface

The main command is:

```bash
hmmmph annotate \
  --motifs motifs.h5 \
  --attr attr.npz \
  --ohe ohe.npz \
  --output annotations.tsv \
  [--expected-gap 20] \
  [--pattern-groups pos_patterns neg_patterns] \
  [--indices 0 1 2] \
  [--keep-negative-alpha] \
  [--min-alpha A] \
  [--sigma2-floor-frac 1.0] \
  [--sigma2-cwm-trim-threshold 0.3] \
  [--decode-cwm-trim-threshold 0.3] \
  [--min-snr 0.05] \
  [--min-mean-ic X] \
  [--min-informative-cols N] \
  [--informative-ic-threshold 0.5] \
  [--workers N] \
  [--chunk-size N] \
  [-v]
```

`hmmmph report` consumes an annotation TSV and motif HDF5 file to generate a standalone
HTML QC report.

## Diagnostics

Use `scripts/sweep_calibration_profile.py` on the remote server when attribution maps are
too large to store locally. It mirrors the CLI calibration path, sweeps alpha,
`expected_gap`, sigma2 CWM trimming, decode-time CWM trimming, sigma2 floors, SNR, and IC
filters, and writes:

- `sweep_summary.tsv`: one row per run and alpha threshold with hit counts, seqlet ratios,
  parameter summaries, and timing.
- `per_motif_top.tsv`: top overcalled motifs per run and alpha threshold.
- `recommendations.txt`: quick shortlist of rows closest to the requested hits/seqlet
  target.

Use `scripts/audit_motif_filters.py` to inspect motif-level properties. It reports
information content, CWM norms, optional hit/seqlet counts, and sigma2 calibration spans:
`sigma2_calib_start`, `sigma2_calib_end`, `sigma2_calib_len`, and
`sigma2_calib_frac`.

The decoder comparison section of `diagnose_decoder_calibration.py` is now mostly a
regression check because the corrected recurrence is in the core decoder. The script is
not needed for routine calibration sweeps.

Use `scripts/benchmark_decode_throughput.py` for performance-only checks on real data.
It reports emission packing, first-call numba compilation when available, score matrix
timings, sequential decode timings, and multiprocessing chunk-size throughput.

Current real-data throughput notes:

- With worker-local decoder initialization, `--chunk-size 1` is the preferred default.
  Larger chunks did not improve 8-worker real-data throughput and often made load
  balancing worse.
- The serial numba emission backend is substantially faster than the grouped
  `np.correlate` backend on both tested real catalogs. Keep `np.correlate` as a fallback
  and benchmark reference, not as an auto-selected production backend.
- First-worker timing should be read separately from steady-state throughput. It includes
  process startup, worker initialization, packed emission params, and first-use JIT.
  Subsequent tasks are much closer to steady-state decode cost.
- Backend score comparisons should only subtract shared finite entries. Motif rows contain
  `-inf` at invalid starts, so direct `scores - other_scores` can produce harmless
  `-inf - -inf` warnings.

## Validation

Unit tests cover the core emission, parameter, calibration, Viterbi, CLI, I/O, and report
paths. Run targeted checks with:

```bash
uv run pytest tests/test_calibration.py tests/test_io.py tests/test_params.py tests/test_cli.py tests/test_viterbi.py
```

Run the full suite and lint before releases:

```bash
uv run pytest
uv run ruff check src/ scripts/ tests/
```

If `uv` recreates the environment, dependency downloads may be required before tests can
run. In this repository's sandbox, use `UV_CACHE_DIR=.uv-cache uv run ...` if the default
uv cache is not accessible.

## Deferred ideas

### Emission performance

The current fast path packs motif templates/PWMs once per decoder and uses a serial numba
kernel inside each process worker. This keeps CPU parallelism controlled by
`ProcessPoolExecutor`, avoiding nested numba threads. The kernel also precomputes
sequence-only squared attribution window sums once per unique motif length, so the hot
loop is mostly motif-specific template dot products and PWM log-score accumulation.

Benchmarks on real 10k-sequence runs showed:

- chunk size 1 is best among tested chunk sizes after worker initialization;
- grouped `np.correlate` is about 4x slower than serial numba emission;
- manually unrolling the fixed four-channel inner loop did not help in toy benchmarks;
- `sq_sum_by_length` clarified the calculation and removes redundant work, but did not
  materially move real-data wall time.

Further speedups probably require a more meaningful layout or algorithm change:

- **Transposed attribution layout:** benchmark a kernel that consumes `(N, 4)` attribution
  arrays, so the four channels at a position are contiguous in memory. This may improve
  cache behavior for the motif/start/position loop, but it adds either a per-sequence
  transpose or an upstream storage convention change.
- **Template layout variants:** benchmark packed templates shaped `(K, L, 4)` instead of
  `(K, 4, L)` to make the four template channels for a motif column contiguous when
  paired with a transposed attribution view.
- **Length-grouped numba kernels:** iterate by length group and use length-specific
  packed motif blocks. This could improve memory locality and remove per-motif length
  checks, but it needs careful packing and exactness checks.
- **Batched same-length dot products:** for groups with many motifs of the same length,
  benchmark a `sliding_window_view` plus `einsum`/`tensordot` path with a memory cap.
  This may exploit optimized BLAS-like kernels but risks large temporary arrays and was
  not added to production without real-data evidence.
- **PWM/log-template decomposition:** separately time template dot products versus PWM
  log-score accumulation. If PWM scoring is unexpectedly large, precomputing per-motif
  PWM tracks or a small base/position lookup layout may be worthwhile.

Any future backend should be compared with `scripts/benchmark_decode_throughput.py` on
both count and profile attribution inputs, checking steady-state single-sequence emission,
8-worker throughput, and finite-entry score/alpha agreement.

Forward-backward posterior decoding would provide soft state probabilities and confidence
scores. It is most valuable as a diagnostic or as the E-step for future parameter
estimation; it should not be expected to fix overcalling unless posteriors are explicitly
thresholded.

Near-seqlet background sampling may improve positive motif sensitivity if global
background columns remain too quiet relative to signal-adjacent background.

Reverse-complement states would double motif states and report strand-aware annotations.
This matters when downstream genomic coordinates require motif orientation.

Motif-specific transition priors could use seqlet counts, known-motif status, or manual
curation confidence to penalize suspicious patterns without globally increasing
`expected_gap`.

Shorter seqlet extraction, such as tangermeme `recursive_seqlets`, could be explored if
CWM-masked sigma2 calibration does not fully solve flank-contaminated variance estimates.

Zero-sum 3-degree-of-freedom Gaussian calibration may better match mean-normalized
attribution maps, but it is a lower-priority calibration refinement.
