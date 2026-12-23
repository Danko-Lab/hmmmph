# Calibration Handoff (Historical — Pre-Redesign)

> **Historical note:** This document records the pre-redesign (`--emission-model gaussian`, single-state background, uniform priors) overcalling investigation and early fixes. It has been **superseded** by the redesigned emission/calibration architecture in [`historical_notes/architecture_review_and_redesign.md`](architecture_review_and_redesign.md), [`docs/model-and-calibration.md`](../docs/model-and-calibration.md), [`docs/architecture.md`](../docs/architecture.md), and [`docs/benchmarks.md`](../docs/benchmarks.md). Kept for historical context.

This note was the earlier calibration handoff for the real-data overcalling work. It
superseded the older pre-fix scratch baseline notes.

## Current implementation status

The current annotation path includes the calibration and decoder fixes that were added
during the handoff investigation:

- `apply_sigma2_floor` defaults to `floor_frac=1.0`, so per-motif `sigma2_m` is never
  lower than the floored background variance by default.
- `make_trans_motif` uses a uniform per-motif transition probability:
  `pi_m = 1 / (K * expected_gap)`, with total transition mass `1 / expected_gap`.
- Viterbi uses a prefix-DP semi-Markov recurrence. Motifs compete against background
  over the same emitted span, with no extra terminal background emission.
- Annotation filters include default positive-alpha filtering, optional
  `--min-alpha`, SNR filtering, and PWM information-content filtering.
- Sigma2 calibration can crop only the seqlet windows used for fitting by each motif's
  CWM-supported core through `--sigma2-cwm-trim-threshold` (default `0.3`).
- Decoding can crop motif states to CWM/contribution-supported spans through
  `--decode-cwm-trim-threshold` (default `0.3`). This affects Viterbi scoring and
  reported annotation spans; set it to `0.0` to decode full stored motif widths.
- Sigma2 calibration-only trimming does not change motif lengths, annotation
  coordinates, Viterbi scoring windows, reports, or motif logos.
- Use the repo-local uv environment for all tests, diagnostics, and benchmarks:
  `uv venv .venv`, `uv pip install -e ".[dev]"`, then `uv run ...`. In the sandbox,
  prefix uv commands with `UV_CACHE_DIR=.uv-cache` if needed.

The local `scratch/` directory is not a stable source of truth for historical results.
At the time of this cleanup it no longer contains the earlier downloaded H5/TSV/HTML
outputs, so diagnostics that depend on attribution maps or full annotation outputs need
to be rerun on the remote server or regenerated locally.

## Resolved calibration bugs

### Normalization bonus from low motif sigma2

The Gaussian normalization term gives motifs with `sigma2_m < sigma2_bg` a structural
bonus, even on quiet windows. Degenerate templates were especially vulnerable because
they could fit seqlet residuals with a very small `sigma2_m` while explaining little real
signal.

The default `floor_frac=1.0` removes this bonus by enforcing `sigma2_m >= sigma2_bg`
after the background variance has been raised to at least the median motif variance.
Setting `--sigma2-floor-frac 0.0` is still available for experiments, but it should be
treated as a diagnostic mode rather than the default real-data setting.

### Transition probability regime

The old transition formula scaled per-motif transition probability by motif length. With
many length-30 motifs and `expected_gap=20`, the total motif transition mass exceeded 1
and was rescaled close to 0.99. That made staying in background extremely unlikely and
caused near-universal motif calling.

The current formula is:

```python
pi_m = 1 / (K * expected_gap)
sum(pi_m) = 1 / expected_gap
```

`expected_gap` now means the expected number of background positions between any two
motif calls, regardless of motif identity. Motif length no longer changes the prior.

### Decoder recurrence

The decoder now uses a prefix-position recurrence:

```text
best[j] = max(
    best[j - 1] + log_stay + bg_score[j - 1],
    max_m best[j - L_m] + log_pi_m + motif_score[m, j - L_m],
)
```

This fixes the earlier unfair comparison where motif paths could be followed by an
extra background emission at the motif terminal position. The current recurrence compares
motif and background explanations for the same span.

### Seqlet flank contamination in sigma2 fitting

TF-MoDISco seqlets are often intentionally long to help alignment. If those helper
flanks are used directly for residual-variance fitting, they can dominate `sigma2_m`
even though the loaded CWM motif is already trimmed to a shorter supported core.

The current `make_sigma2_calibration_inputs` path crops only the motif copies and seqlet
windows passed to `fit_sigma2`. The span is found from CWM support:

```text
support[j] = max_b abs(mean_hyp_contrib[b, j])
keep first..last column where support >= threshold * support.max()
```

Use `--sigma2-cwm-trim-threshold 0.0` to disable this calibration-only cropping.

## Current operating knobs

- `--sigma2-floor-frac`: primary guard against low-variance motif normalization bonus.
  The default is `1.0`.
- `--sigma2-cwm-trim-threshold`: crops seqlet windows for sigma2 fitting only. The
  default is `0.3`, matching the TF-MoDISco CWM trimming convention.
- `--decode-cwm-trim-threshold`: crops motif states for decoding and reported hit spans.
  The default is `0.3`; use `0.0` to compare against full-width motif decoding.
- `--min-alpha`: post-filter for weak calls. Previous diagnostics suggested profile
  outputs may be reasonable around `0.1` to `0.2`, while counts may need closer to `0.5`.
- `--min-snr`: removes templates whose CWM energy is too small relative to fitted noise.
- `--min-mean-ic`, `--min-informative-cols`, `--informative-ic-threshold`: remove
  low-information PWMs that are prone to sequence-only overcalling.
- `--expected-gap`: controls total motif-call density through transition mass. If
  overcalling persists after alpha and motif filters, sweep larger gaps such as 50, 100,
  and 200.

## What the earlier diagnostics suggested

The earlier downloaded scratch outputs were generated across multiple fix iterations, so
they should not be treated as a clean current baseline. Still, the investigation produced
useful hypotheses:

- The decoder fix substantially reduced calls but did not eliminate overcalling by
  itself.
- Alpha sweeps were more effective for profile than counts. Counts-head outputs appeared
  to need a higher `--min-alpha` threshold.
- Counts overcalling was not limited to weak or obviously degenerate CWMs; some
  problematic motifs had substantial CWM energy and moderate positive alpha.
- Many overcalled motifs did not match known motifs, so curation and information-content
  filters are likely part of the practical solution.

## Highest-priority diagnostics to run next

1. Regenerate profile and counts annotations with the current code, default
   `--sigma2-cwm-trim-threshold 0.3`, `--decode-cwm-trim-threshold 0.3`, and
   `--sigma2-floor-frac 1.0`.
2. Run `scripts/sweep_calibration_profile.py` on the remote server to sweep alpha,
   transition density, CWM sigma2 trimming, decode-time motif trimming, and
   motif-quality filters while profiling decode throughput.
3. Start profile alpha sweeps around `--min-alpha 0.1` and `0.2`; start counts around
   `--min-alpha 0.5`, with lower values included only to map the curve.
4. Run `scripts/audit_motif_filters.py` joined to the annotation motif report. Inspect
   hits/seqlet ratios against mean IC, informative columns, CWM norm, SNR, and
   `sigma2_calib_frac`.
5. Compare CWM-masked sigma2 calibration against full-window calibration with
   `--sigma2-cwm-trim-threshold 0.0` for the top overcalled motifs.
6. If totals remain too high after alpha and IC filtering, sweep `--expected-gap` over
   50, 100, and 200 to test whether the remaining problem is mostly transition prior.
7. For motifs that still overcall, inspect CWM logos and PWM IC. Prioritize motifs with
   high hits/seqlet ratios, poor known-motif matches, low IC, or very short effective CWM
   support.

Recommended first-pass sweep:

```bash
uv run python scripts/sweep_calibration_profile.py \
  --motifs motifs.h5 \
  --attr attr.npz \
  --ohe ohe.npz \
  --output-dir sweep_profile \
  --workers 8 \
  --alpha-sweep 0 0.1 0.2 0.5 1.0 \
  --expected-gap-sweep 20 50 100 200 \
  --sigma2-cwm-trim-threshold-sweep 0.3 0.0 \
  --decode-cwm-trim-threshold-sweep 0.3 0.0 \
  --min-mean-ic-sweep 0 0.25 0.5 \
  --min-informative-cols-sweep 0 4
```

This writes `sweep_summary.tsv`, `per_motif_top.tsv`, and `recommendations.txt`.

## Continuing ideas worth exploring

- Forward-backward posteriors are useful for confidence scoring and ambiguity diagnosis.
  They are not expected to fix overcalling by themselves unless paired with a posterior
  threshold or EM-style refit.
- Near-seqlet background sampling may help if genuine positive motifs are still
  undercalled because `sigma2_bg` is too quiet relative to signal-adjacent background.
- Motif curation remains important. A known-motif whitelist, TOMTOM match status, or
  manual exclusion list would directly address non-biological patterns that pass numeric
  filters.
- Shorter seqlet discovery, for example tangermeme `recursive_seqlets`, is a reasonable
  second-stage option if CWM-masked sigma2 calibration is not enough.
- Motif-specific transition priors based on seqlet count, curation confidence, or known
  motif status could reduce overcalling from low-confidence patterns without penalizing
  curated motifs equally.
- A zero-sum 3-degree-of-freedom Gaussian model may improve absolute calibration for
  mean-normalized attribution maps, but it is lower priority than validating the current
  fixes on regenerated outputs.

## Script status

- `scripts/sweep_calibration_profile.py`: preferred current diagnostic for remote
  parameter sweeps and profiling.
- `scripts/audit_motif_filters.py`: still useful as a static motif-quality audit,
  especially when joined with a motif report.
- `scripts/diagnose_decoder_calibration.py`: legacy regression script. Keep it for
  historical decoder comparisons, but do not use it as the primary next-step diagnostic.
- `scripts/benchmark_decode_throughput.py`: focused benchmark for emission timing,
  numba first-call cost, sequential decode, multiprocessing, and chunk-size selection.

## Ideas to avoid repeating without new evidence

- Do not switch to signal-only LLR scoring without a fair background correction. It made
  quiet windows too easy to call as motifs in prior tests.
- Do not use historical scratch output names as evidence of current behavior unless the
  file provenance is clear. Regenerate or rerun diagnostics with the current code.
