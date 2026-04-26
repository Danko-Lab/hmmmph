# hmmmph

**Hidden Markov Model Motif Phinder** — a Python library for annotating attribution maps from sequence-to-function deep learning models with curated transcription factor (TF) binding motifs.

## What it does

Given:
- A set of TF binding motifs (PWMs + mean hypothetical contribution profiles from TFModisco)
- One or more attribution maps (4×N arrays of per-nucleotide importance scores, e.g. from DeepLIFT or integrated gradients)

`hmmmph` returns a list of motif annotations — where each known motif occurs, its estimated amplitude, and its log emission score — by running a semi-Markov HMM decoder over the joint (sequence, attribution) signal.

## Approach

The model treats each position as a joint observation of a DNA base (scored by PWM) and a 4-channel hypothetical attribution vector (scored by a Gaussian centered on a scaled version of the motif's mean contribution profile). Motif amplitude is analytically optimized out at each candidate window, yielding a precomputed score matrix that feeds directly into the Viterbi decoder.

See `notes/idea_log.md` for the full mathematical derivation and `notes/implementation_plan.md` for the build roadmap.

## Installation

```bash
# requires uv
uv pip install -e ".[dev]"

# optional: numba-accelerated Viterbi (~20-50x faster for long sequences)
uv pip install -e ".[dev,fast]"
```

## Usage

### Command line

```bash
hmmmph annotate \
  --motifs motifs.h5 \       # TFModisco HDF5 file
  --attr attr.npz \          # attribution maps, shape (n, 4, N)
  --ohe ohe.npz \            # one-hot sequences, shape (n, 4, N)
  --output annotations.tsv \
  --verbose                  # progress bar + timing

# options
#   --expected-gap 20.0      expected bp between motif instances (default: 20)
#   --pattern-groups pos_patterns neg_patterns
#   --indices 0 1 2          annotate a subset of sequences
#   --keep-negative-alpha    retain anti-pattern hits (filtered by default)
#   --sigma2-floor-frac 0.1  floor per-motif sigma2 at FRAC * sigma2_bg (default: 0.1)
#   --min-snr 0.05           drop motifs with ||F||²/(4·L·sigma2) below threshold (default: 0.05)
#   --workers N              parallel worker processes (default: 1)
```

Output is a TSV with columns: `sequence_id`, `motif_name`, `start`, `end`, `alpha`, `log_score`.

Generate a self-contained HTML report from the annotations:

```bash
hmmmph report \
  --annotations annotations.tsv \
  --motifs motifs.h5 \
  --output report.html
```

The report includes per-motif CWM logos, alpha distributions, and a normalised co-occurrence heatmap.

### Python API

```python
import numpy as np
from hmmmph import AttributionMap, Motif, annotate

motif = Motif(name="CTCF", pwm=pwm_array, mean_hyp_contrib=mhc_array)
attr_map = AttributionMap(sequence="ACGT...", attributions=attr_array)

# annotate returns a list of Annotation objects sorted by start position
anns = annotate(attr_map, [motif], trans_motif=0.05, sigma2=0.5, sigma2_bg=1.0)
for a in anns:
    print(a.motif_name, a.start, a.end, a.alpha)
```

Parameters are auto-estimated by the CLI; for the API use `fit_sigma2`, `fit_sigma2_bg`, `apply_sigma2_floor`, and `make_trans_motif` from `hmmmph.params`.

## Calibration on real data

Sequence-to-function models concentrate attribution signal at binding sites, leaving most positions near-zero. This means `fit_sigma2_bg` (which samples randomly from full-length sequences) returns a much smaller value than `fit_sigma2` (which works from within-peak seqlet residuals). Without correction this causes pos patterns to face a large normalization penalty vs background (undercounting) and degenerate neg patterns with weak templates to score above background at every window (overcounting).

The CLI applies `apply_sigma2_floor` automatically: it raises `sigma2_bg` to at least `median(sigma2_m)` and floors each per-motif `sigma2` to `--sigma2-floor-frac * sigma2_bg` (default 0.1). The `--min-snr` filter drops motifs whose template energy is too small to discriminate signal from noise regardless of `sigma2` choice.

These defaults are conservative and should be safe across model types (profile-head, counts-head, etc.).

## Short-motif behavior

Short initiator elements (CA/TA dinucleotides, L=2) are common and important in PRO-cap attribution maps. The semi-Markov model handles them correctly but with some caveats worth knowing:

**Higher false-positive rate at short lengths.** The explained-variance signal term follows a `σ²_bg·χ²(1)` distribution that is *independent of motif length*, while the noise-rejection penalty grows with L. The Z-score separating genuine from spurious hits scales as √L, so L=2 motifs are ~2× more vulnerable to spurious calls than L=8 motifs. `make_trans_motif` partially compensates by assigning lower prior probability to shorter motifs (`pi ∝ L`).

**Sigma2 calibration helps long motifs, not short ones.** For long motifs (L≥6), tight `σ² << σ²_bg` strongly suppresses false positives because the L-proportional residual penalty dominates. For L=2, the normalization constant advantage from tight `σ²` (~9 nats at ratio 10) is comparable to the expected residual penalty, and quiet noise windows can fire more easily. The primary FP defense for short motifs is the transition cost and `filter_negative_alpha=True` (the default).

**TATA/TA disambiguation.** The TA initiator template is a sub-pattern of the TATA box. With both TATA and TA in the model, the decoder correctly prefers one TATA annotation over fragmented TA calls at a genuine TATA signal — the semi-Markov transition cost structure penalizes multiple short-motif calls (3 transition costs) vs a single long-motif call (1 transition cost). This advantage grows with signal amplitude and degrades when `expected_gap` is set very small or `sigma2` is uncalibrated.

## Status

All implementation phases complete. 220 tests passing.

## Development

```bash
uv run pytest          # run tests
uv run ruff check src/ # lint
```
