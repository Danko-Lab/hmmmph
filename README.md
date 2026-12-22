# hmmmph

**Hidden Markov Model Motif Phinder** — a Python library for annotating attribution maps from sequence-to-function deep learning models with curated transcription factor (TF) binding motifs.

## What it does

Given:
- A set of TF binding motifs (PWMs + mean hypothetical contribution profiles from TFModisco)
- One or more attribution maps (4×N arrays of per-nucleotide importance scores, e.g. from DeepLIFT or integrated gradients)

`hmmmph` returns a list of motif annotations — where each known motif occurs, its estimated amplitude, and its log emission score — by running a semi-Markov HMM decoder over the joint (sequence, attribution) signal.

## Approach

The model treats each position as a joint observation of a DNA base (scored by PWM) and a 4-channel hypothetical attribution vector (scored by a Gaussian centered on a scaled version of the motif's mean contribution profile). Motif amplitude is analytically optimized out at each candidate window, yielding a precomputed score matrix that feeds directly into the Viterbi decoder.

See `notes/idea_log.md` for the full mathematical derivation, `notes/architecture_review_and_redesign.md` for the redesigned emission/calibration architecture, and `notes/k562_benchmark_results.md` for real K562 PRO-cap benchmarks against Fi-NeMo.

## Installation

```bash
pip install hmmmph

# optional: numba-accelerated emission and Viterbi
pip install "hmmmph[fast]"
```

From a local checkout, install the editable package with pip:

```bash
pip install -e .
pip install -e ".[fast]"  # optional numba acceleration
```

If you use uv, either add the published package to your project or install the local
checkout into a uv-managed environment:

```bash
uv add hmmmph
uv pip install -e .
uv pip install -e ".[fast]"  # optional numba acceleration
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
#   --emission-model gaussian_bayes  gaussian_bayes (default), student_t, or gaussian
#   --attr-mode hybrid               hybrid (default), projected, or hypothetical
#   --background-model two_state     two_state (default: quiet + active peak bg) or single
#   --active-bg-quantile 80.0        background quantile for active-region noise scale (default: 80.0)
#   --student-t-df 4.0               degrees of freedom for --emission-model student_t
#   --hybrid-proj-weight 0.5         projected-channel weight for --attr-mode hybrid
#   --prior-mode seqlet              seqlet (default: smoothed TFModisco counts) or uniform
#   --revcomp / --no-revcomp         include reverse-complement motif states (default: --revcomp)
#   --expected-gap 20.0              expected bp between motif instances (default: 20)
#   --pattern-groups pos_patterns neg_patterns
#   --indices 0 1 2                  annotate a subset of sequences
#   --keep-negative-alpha            allow alpha <= 0 placements during decoding (disallowed by default)
#   --min-alpha A                    enforce alpha >= A inside emission scoring (default: 0.0)
#   --seq-weight W                   weight on motif/background sequence log-probs (default: 0.25)
#   --pwm-pseudocount C              Dirichlet pseudocount for PWM smoothing (default: 1.0)
#   --uniform-bg-freqs               use uniform 0.25 base freqs instead of empirical --ohe freqs
#   --sigma2-floor-frac 1.0          floor per-motif sigma2 at FRAC * sigma2_bg (default: 1.0)
#   --decode-cwm-trim-threshold 0.3
#                                    crop motifs to CWM/contrib support for decoding & calibration
#   --sigma2-cwm-trim-threshold FRAC
#                                    optional override for sigma2 calibration cropping only
#   --min-snr 0.05                   drop motifs with ||F||²/(4·L·sigma2) below threshold (default: 0.05)
#   --min-mean-ic X                  drop low-information PWMs by mean information content
#   --min-informative-cols N         require at least N columns above --informative-ic-threshold
#   --workers N                      parallel worker processes (default: 1)
#   --chunk-size N                   sequences per worker task when --workers > 1 (default: 1)
```

#### Recommended configurations

Based on K562 PRO-cap BPNet benchmarks (`notes/k562_benchmark_results.md`), two configurations are recommended as the primary picks:

1. **Balanced general-purpose default (`gaussian_bayes` + `hybrid` + `two_state`)** — no extra flags needed beyond the CLI defaults (`--active-bg-quantile 80.0 --seq-weight 0.25 --prior-mode seqlet --expected-gap 20.0 --revcomp`). Best overall balance across both count and profile heads and both projected and hypothetical attribution reconstruction, with 0% overlapping hits, 0.00/kb zero-null FPR, and ~6–7× faster CPU decoding than `student_t`.
2. **High-precision / low-FPR pick (`gaussian_bayes` + `projected` + `two_state`)** — add `--attr-mode projected`. Achieves virtually identical seqlet recall, the highest projected $R^2$ on profile heads and highest CWM cosine similarity, and **4–6× lower shuffled-null FPR (<1 hit/kb)** with ~30% faster decoding (also works directly on OHE-masked projected attributions).

```bash
# 1. Default balanced pick (dense hypothetical attributions)
hmmmph annotate --motifs motifs.h5 --attr attr.npz --ohe ohe.npz --output hits_hybrid.tsv --workers 8

# 2. High-precision / low-FPR pick (also suitable for projected-only attributions)
hmmmph annotate --motifs motifs.h5 --attr attr.npz --ohe ohe.npz --output hits_projected.tsv --attr-mode projected --workers 8
```

Output is a TSV with columns: `sequence_id`, `motif_name`, `strand`, `start`, `end`, `alpha`, `log_score`.

Generate a self-contained Fi-NeMo-style HTML QC report from the annotations:

```bash
# Minimal report (hit vs. seqlet counts, TF-MoDISco CWM logos, alpha & hit-density plots, co-occurrence)
hmmmph report \
  --annotations annotations.tsv \
  --motifs motifs.h5 \
  --output report.html

# Full QC report + stranded PRO-cap BigWig metaplots + companion TSVs (uses figwig)
hmmmph report \
  --annotations annotations.tsv \
  --motifs motifs.h5 \
  --attr attr.npz --ohe ohe.npz --crop-width 1000 \
  --signal-plus sample_pl.bigWig --signal-minus sample_mn.bigWig \
  --regions-npz regions.npz \
  --signal-label "PRO-cap signal" --metaplot-flank 100 \
  --tsv-dir report_tsvs/ \
  --output report_procap.html

# Full QC report + unstranded ATAC-seq/ChIP-seq BigWig metaplots (or --signal-npz tracks.npz)
hmmmph report \
  --annotations annotations.tsv \
  --motifs motifs.h5 \
  --attr attr.npz --ohe ohe.npz \
  --signal sample_atac.bigWig --regions-bed peaks.narrowPeak.gz --region-width 2114 \
  --signal-label "ATAC-seq signal" \
  --output report_atac.html
```

When `--attr` and `--ohe` are provided, the report computes seqlet recall, strand recall, projected & hypothetical $R^2$, side-by-side Empirical Hit CWM (FC/RC) vs. TF-MoDISco CWM (FC/RC) logos, per-motif Hit–Seqlet CWM cosine similarity, genome-wide hit density, and optional companion `motif_report.tsv` and `motif_occurrences.tsv` tables. Hit-centered metaplots orient all hits 5'→3' in the motif's canonical direction (flipping minus-strand hits, and swapping sense/antisense channels for stranded assays).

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

The CLI applies `apply_sigma2_floor` automatically: it raises `sigma2_bg` to at least `median(sigma2_m)` and floors each per-motif `sigma2` to `--sigma2-floor-frac * sigma2_bg` (default 1.0). This removes the structural normalization bonus that otherwise lets low-variance motifs win on quiet windows.

By default, sigma2 fitting also uses CWM-masked seqlet windows. `--sigma2-cwm-trim-threshold 0.3` crops only the motif copies and seqlet windows passed to `fit_sigma2`; the original motif length, annotation coordinates, Viterbi scoring span, and report logos are unchanged. Use `--sigma2-cwm-trim-threshold 0.0` to preserve full-window sigma2 fitting.

By default, decoding also trims motif states to CWM/contribution-supported spans with
`--decode-cwm-trim-threshold 0.3`. This changes the motif span used by Viterbi scoring
and reported annotations, while reports still read logos from the original motif file.
Use `--decode-cwm-trim-threshold 0.0` to decode with full stored motif widths.

The `--min-snr`, information-content, and `--min-alpha` filters provide additional defenses against weak, degenerate, or non-biological motif calls.

These defaults are safer than the original calibration path, but real datasets can still
need alpha, information-content, or transition-density sweeps. Counts-head outputs have
been especially prone to residual overcalling.

## Short-motif behavior

Short initiator elements (CA/TA dinucleotides, L=2) are common and important in PRO-cap attribution maps. The semi-Markov model handles them correctly but with some caveats worth knowing:

**Higher false-positive rate at short lengths.** The explained-variance signal term follows a `σ²_bg·χ²(1)` distribution that is *independent of motif length*, while the noise-rejection penalty grows with L. The Z-score separating genuine from spurious hits scales as √L, so L=2 motifs are ~2× more vulnerable to spurious calls than L=8 motifs. `make_trans_motif` now assigns a uniform prior across motifs; short-motif false positives should be controlled with transition density (`--expected-gap`), positive-alpha filtering, `--min-alpha`, and motif-quality filters.

**Sigma2 calibration helps long motifs, not short ones.** For long motifs (L≥6), tight residual calibration strongly suppresses false positives because the L-proportional residual penalty dominates. For L=2, quiet noise windows can still fire more easily. The primary FP defenses for short motifs are transition cost, `filter_negative_alpha=True` (the default), `min_alpha`, and motif curation.

**TATA/TA disambiguation.** The TA initiator template is a sub-pattern of the TATA box. With both TATA and TA in the model, the decoder correctly prefers one TATA annotation over fragmented TA calls at a genuine TATA signal — the semi-Markov transition cost structure penalizes multiple short-motif calls (3 transition costs) vs a single long-motif call (1 transition cost). This advantage grows with signal amplitude and degrades when `expected_gap` is set very small or `sigma2` is uncalibrated.

## Status

Core implementation is complete: annotation, calibration, reporting, calibration sweeps,
motif audits, and decode-throughput benchmarking are implemented. See
`notes/implementation_plan.md` for current architecture and
`notes/calibration_handoff.md` for the active real-data calibration plan.

## Benchmarking vs. Fi-NeMo

Use `scripts/benchmark_vs_finemo.py` to compare HMMMPH models (`student_t`, `gaussian_bayes`, `gaussian`; `hybrid`/`projected`/`hypothetical`; `single`/`two_state` background) side-by-side against TF-MoDISco seqlets and Fi-NeMo `hits.tsv` on seqlet recall, strand recall, attribution reconstruction $R^2$, called-hit CWM similarity, short-motif metrics, overlap/fragmentation, and zero/shuffled null FPR:

```bash
uv run python scripts/benchmark_vs_finemo.py \
  --motifs motifs.h5 --attr attr.npz --ohe ohe.npz \
  --output-dir bench_out \
  --finemo-hits finemo/hits.tsv \
  --models student_t:hybrid:single student_t:projected:single \
           student_t:hypothetical:single student_t:hybrid:two_state \
           gaussian_bayes:hybrid:two_state gaussian:hypothetical:single \
  --run-null-fpr
```

## Development

```bash
uv sync                                # create/update .venv from uv.lock
uv run pytest                           # run tests
uv run ruff check src/ scripts/ tests/  # lint
uv run python scripts/benchmark_decode_throughput.py --help
```
