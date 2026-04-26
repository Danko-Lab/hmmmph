# Calibration Handoff

## Current status

237 tests passing.

Two bugs identified and fixed:
1. **Normalization bonus from degenerate neg patterns** — fixed (floor_frac=1.0).
2. **Transition probability regime** — fixed (formula change in `make_trans_motif`).

One issue remains open:
3. **Pos undercount** — normalization penalty from sigma2_m > sigma2_bg for high-amplitude
   pos patterns; recommended fix is near-seqlet sigma2_bg sampling (see below).

The scratch TSVs and HTML reports at `scratch/*.hmmmph.{tsv,html}` are **pre-fix baseline**
outputs generated before any of these fixes were in the code.

---

## Observed results (scratch/) — pre-fix baseline

| Dataset | Pos annotations | Neg annotations | Top offender |
|---------|----------------|----------------|--------------|
| profile | 143,433 | 6,009,238 | neg_pattern_29: 3.9M, mean alpha=0.12 |
| counts  | 326,513 | 5,800,268 | neg_pattern_19: 2.2M, mean alpha=0.13 |

TFModisco seqlet counts (lower bound on expected annotations):

| Dataset | Pos seqlets | Neg seqlets |
|---------|------------|------------|
| profile | 306,182 | 134,891 |
| counts  | 181,148 | 54,031 |

Both datasets: **~6M total annotations vs ~235–441k TFModisco seqlets** (14–26× overall
ratio). Top offenders are all neg patterns with 200–3000× their seqlet count. Pos patterns
are undercounted relative to their seqlets.

---

## Bug 1: Normalization bonus from degenerate neg patterns

### Cause

The Gaussian log-likelihood has a normalization term that differs between motif and background:

```
delta_norm = 2L * log(sigma2_bg / sigma2_m)
```

When `floor_frac=0.1`, degenerate neg patterns (very low `‖F‖²`) had
`sigma2_m ≈ 0.1 * sigma2_bg`, giving `delta_norm = +2L * log(10) ≈ +4.6L` nats.
On near-zero attribution windows (most positions in peak data) the residual penalty
≈ 0, so this bonus dominated → neg patterns called everywhere.

### Fix

`apply_sigma2_floor` (`src/hmmmph/params.py`): changed `floor_frac` default from 0.1 to 1.0.
This ensures `sigma2_m ≥ sigma2_bg` for all patterns, so `delta_norm ≤ 0` always.

`src/hmmmph/cli.py`: updated `--sigma2-floor-frac` default to 1.0.

**Verified with**: `test_calibration_reduces_fp_rate_for_long_motif`,
`test_ta_annotations_fall_at_ta_dinucleotide_positions`.

---

## Bug 2: Transition probability regime (the primary overcounting driver)

This was the dominant cause of the 6M-annotation overcounting that persisted even after
Bug 1 was fixed. It was discovered by computing sigma2 values from the H5 seqlet data
and simulating the Viterbi decision rule.

### The formula

`make_trans_motif` used:

```python
pi_m = L_m / (K * expected_gap)
```

With K=155 motifs (counts) of length L=30 and expected_gap=20:

```
pi_m = 30 / (155 * 20) = 0.00968 per motif
sum(pi_m) = 155 * 0.00968 = 1.50  →  rescaled to 0.99
log_stay = log(1 - 0.99) = log(0.01) = -4.605 nats per background position
```

### Why this causes universal motif calling

In the semi-Markov Viterbi, a motif wins over background for an L-position window when:

```
score_m - sum_bg > L * log_stay - log(pi_m)
```

With the broken regime:
- `L * log_stay = 30 * (-4.605) = -138.2 nats`
- `log(pi_m) = log(0.0066) = -5.05 nats`
- Threshold: `-138.2 - (-5.05) = -133.1 nats`

A threshold of **-133 nats** means the motif needs to be **133 nats worse** than background
to lose. When `sigma2_m = sigma2_bg` (after floor fix), the normalization terms cancel and
the score difference equals only the PWM log-ratio plus the explained Gaussian variance:

```
score_m - sum_bg = (log p_m - log 0.25)_L + alpha_hat^2 * ‖F‖^2 / (2 * sigma2)
```

For a near-zero attribution window: `alpha_hat ≈ 0` and PWM delta is small (2–10 nats
for typical degenerate neg patterns). Both are well above -133. **Every window gets called
as a motif.**

Concretely:
- Zero-attribution window with pwm_delta = 2 nats: `2 > -133` → **called as motif**
- alpha=0.5 genuine seqlet: `9 nats > -133` → **called as motif**
- alpha=1.0 genuine seqlet: `30 nats > -133` → **called as motif**

The model has no ability to assign anything to background.

### Root cause in the formula

`expected_gap=20` was intended to mean "20 bp between consecutive occurrences of the
same motif." With K motifs sharing transition probability mass, the total motif occupancy
rate is:

```
sum(pi_m) = mean(L) / expected_gap = 30 / 20 = 1.5
```

This is the fraction of positions expected to be entering some motif per background step.
A value > 1 is nonsensical (can't transition with probability > 1), so the code rescales
to 0.99 — but this just makes the stay-in-background probability effectively 0.01, which
is catastrophic.

### Fix

`src/hmmmph/params.py` — `make_trans_motif`: removed the `L_m` factor.

```python
# Old: pi = lengths / (K * expected_gap)  →  sum = mean(L) / expected_gap
# New:
pi = np.ones(K, dtype=float) / (K * expected_gap)  # sum = 1 / expected_gap
```

`expected_gap` now means "expected background positions between any two consecutive motif
calls (of any type)." With expected_gap=20 and K=155:

```
sum(pi_m) = 1 / 20 = 0.05
log_stay = log(0.95) = -0.0513 nats per position
L * log_stay = 30 * (-0.0513) = -1.54 nats
log(pi_m) = log(1 / (155 * 20)) = log(3.2e-4) = -8.04 nats
Threshold = -1.54 - (-8.04) = +6.5 nats
```

A threshold of **+6.5 nats** means the motif needs genuine emission signal to win:
- Zero-attribution window (pwm_delta = 2 nats): `2 < 6.5` → **background** ✓
- alpha=0.5 genuine seqlet (9.1 nats): `9.1 > 6.5` → **called** ✓
- alpha=1.0 genuine seqlet (30 nats): `30 > 6.5` → **called** ✓

**Test updated**: `test_proportional_to_length` → `test_equal_for_different_lengths`
(pi is now uniform across motifs, not proportional to L).

**Test added**: `test_sum_less_than_one_many_motifs` now asserts `sum ≈ 1/expected_gap`.

---

## Bug 3 (open): Pos undercount — normalization penalty

After fixing bugs 1 and 2, pos patterns may still be undercounted due to a normalization
**penalty** when `sigma2_m > sigma2_bg`.

Pos patterns computed from H5 seqlet data (counts dataset):

```
sigma2_m for pos_pattern_5:  0.001664
sigma2_bg_floor:              0.002425  (= median sigma2_m after flooring)
delta_norm = 2L * log(sigma2_bg / sigma2_m) = 0 nats  (sigma2_m < sigma2_bg, floored up)
```

With floor_frac=1.0, pos patterns that naturally have `sigma2_m < sigma2_bg` (many pos
patterns) are floored to `sigma2_m = sigma2_bg` and the normalization mismatch disappears.
**These patterns are no longer penalized.**

However, pos patterns with `sigma2_m > sigma2_bg_floor` (i.e., above the median) still
incur a penalty: `delta_norm = 2L * log(sigma2_bg / sigma2_m) < 0`. For the profile
dataset the sigma2 range is much wider (3.6e-7 to 1.1e-4, 300× spread), and 28 patterns
(26%) have `delta_norm < -50 nats`. Low-alpha seqlets from those patterns will be missed.

**Whether this persists after Bug 2's fix** is unknown — needs a re-run. It's possible
that with the transition bias removed, the Gaussian discrimination alone is sufficient
for most pos patterns, and the pos undercount was dominated by neg patterns crowding them
out rather than by the normalization penalty.

### Recommended fix if pos undercount persists

Change `_sample_bg_windows` in `cli.py` to sample positions **near seqlets** (within
`flank` bp of any seqlet, but not inside one) rather than from random global positions.
This raises `sigma2_bg` to match the local noise floor at peaks, bringing it closer to
`sigma2_m` for pos patterns.

```python
def _sample_bg_windows_near_seqlets(
    attr_maps,
    seqlet_intervals,      # dict: attr_map_id → list of (start, end) seqlet spans
    flank: int = 50,       # sample within this many bp of any seqlet, but not inside
    max_windows: int = 20_000,
    seed: int = 0,
) -> list[np.ndarray]:
    """Sample background columns from signal-adjacent (but non-seqlet) positions."""
    ...
```

The seqlet intervals are already available in the H5 files via `load_seqlet_windows`.

---

## Why the LLR approach was tried and abandoned

A previous attempt changed `motif_score_track` to emit `inner² / (‖F‖² · 2σ²_m)` (the
signal term only), which eliminates the normalization constant entirely. It was reverted:

1. **Calibration breaks**: On noise windows, `E[LLR] = sigma2_bg / (2 * sigma2_m)`.
   Smaller `sigma2_m` → larger expected LLR on noise → more false positives.
   `test_calibration_reduces_fp_rate_for_long_motif` encodes the correct opposite property.

2. **Viterbi comparison becomes unfair**: The motif LLR is always ≥ 0 but the background
   score accumulates `−2L·log(2π·sigma2_bg)` per L positions. Motifs always beat
   background on zero-signal windows. Adding the per-sigma2_bg background correction to
   motif scores partially compensated but still broke property #1.

Do not re-attempt the LLR approach without addressing both issues.

---

## What to check after re-running annotation

Re-run `hmmmph annotate` with the current code (Bug 1 + Bug 2 fixes applied) and compare
to the scratch TSV baselines:

- Total annotations: should be O(seqlet_count), not 10–100× more
- Hits/seqlets ratio: target ≤ 10× for most patterns; degenerate patterns near 1×
- Neg patterns with 0 TFModisco seqlets (neg_pattern_29 profile, neg_pattern_19 counts):
  near-zero annotations
- Mean alpha for called neg patterns: should be ≥ 1.0 (not ~0.12 as in baseline)
- Pos patterns: hits should EXCEED TFModisco seqlet counts (seqlets are a lower bound;
  hmmmph can find additional instances not captured by TFModisco's stringent filtering)
- If pos undercounting persists after re-run, implement near-seqlet sigma2_bg sampling

---

## Reference data

- `scratch/merged_1_bidirectional_peaks_ACGT_1kb_profile.hmmmph.tsv` — pre-fix baseline
- `scratch/merged_1_bidirectional_peaks_ACGT_1kb_counts.hmmmph.tsv` — pre-fix baseline
- `scratch/merged_1_bidirectional_peaks_ACGT_1kb_profile.hmmmph.v2.html` — QC report from baseline
- `scratch/merged_1_bidirectional_peaks_ACGT_1kb_counts.hmmmph.v2.html` — QC report from baseline
- `scratch/merged_1_bidirectional_peaks_ACGT_1kb_profile.modisco.h5` — motifs + seqlets
- `scratch/merged_1_bidirectional_peaks_ACGT_1kb_counts.modisco.h5` — motifs + seqlets
