# hmmmph 😤

[![CI](https://github.com/Danko-Lab/hmmmph/actions/workflows/ci.yml/badge.svg)](https://github.com/Danko-Lab/hmmmph/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/hmmmph.svg)](https://pypi.org/project/hmmmph/)
[![Python versions](https://img.shields.io/pypi/pyversions/hmmmph.svg)](https://pypi.org/project/hmmmph/)
[![Downloads](https://static.pepy.tech/badge/hmmmph)](https://pepy.tech/projects/hmmmph)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/Danko-Lab/hmmmph/blob/main/LICENSE)

**Hidden Markov Model Motif Phinder** — a fast Python library and CLI for annotating deep learning attribution maps (e.g., DeepLIFT/SHAP on BPNet, ChromBPNet, ProCapNet, ReporterNet, Cherimoya) with curated transcription factor (TF) binding motifs using an exact semi-Markov HMM.

## Overview

Given a TF-MoDISco HDF5 motif library and sequence attribution maps (either `(n, 4, N)` DeepLIFT/SHAP `.npz` arrays + one-hot DNA, or a scalar contribution BigWig + indexed reference FASTA + peak BED), `hmmmph` segments each sequence into **non-overlapping motif instances** plus background by running exact semi-Markov Viterbi decoding over the joint `(sequence, attribution)` signal and attaches exact Forward–Backward posterior probabilities to every hit:

- **Zero overlapping or self-fragmented hits** by construction — especially helpful for short and self-similar motifs (e.g., 4–5 bp Inr, TATA).
- **Multivariate window Student-t emission (`window_t`, default)** with `--window-t-df 12`, zero-centered `--alpha-prior half_normal`, sublinear `--seqlet-exponent 0.5`, sticky **two-state background** (`bg_quiet` + `bg_active`, calibrated with `--active-bg-quantile 65.0 --expected-gap 10.0 --active-bg-floor-frac 0.25`), **projected** (`--attr-mode projected`, default) or **hybrid** attribution scoring, `--seq-weight 0.4`, forward & reverse-complement motif states, and automatic **diffuse-pattern quality filtering**. Calls `+50%` more hits than `v0.2.0` while staying strictly above Fi-NeMo's Precision–Recall Pareto frontier and cutting shuffled-null FPR `2.3×` (`0.000/kb` zero FPR).
- **Exact semi-Markov Forward–Backward posteriors & per-hit scores by default (`--posteriors`)** — emits `llr` (net log-likelihood ratio over active background), `hit_cosine` (window-to-CWM cosine similarity), `posterior_prob` (`P(hit)`), and `motif_occupancy` (`P(any)`) on every Viterbi call so you can rank or filter post-hoc without re-running (or pass `--min-posterior 0.5` / `--min-occupancy 0.8`). Pass `--no-posteriors` for maximum raw Viterbi throughput, and `--stream-batch-size` for low-RAM out-of-core streaming.
- **Self-contained Fi-NeMo-style HTML QC reports** with vector SVG logos, seqlet recall, projected & hypothetical R², empirical Hit–Seqlet CWM similarity, posterior summaries, and multi-threaded **`figwig` BigWig metaplots** (stranded and unstranded).

## Installation

Requires Python 3.11–3.14. We recommend installing with [uv](https://docs.astral.sh/uv/):

```bash
# Install as a standalone CLI tool
uv tool install hmmmph

# Or add to a uv-managed project
uv add hmmmph

# Or install into an active virtual environment
uv pip install hmmmph
```

Standard `pip` is also supported (`pip install hmmmph`). For editable/development installation, testing, and linting, see [CONTRIBUTING.md](https://github.com/Danko-Lab/hmmmph/blob/main/CONTRIBUTING.md).

## Quick Start

### 1. Call motif instances (`hmmmph annotate`)

Recommended configurations validated across K562 PRO-cap BPNet and ENCODE GRAMMAR ATAC/DNase/TF ChIP-seq benchmarks ([docs/benchmarks.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/benchmarks.md)):

```bash
# Default (Viterbi + exact Forward-Backward posteriors) from .npz attributions + OHE
hmmmph annotate \
  --motifs motifs.h5 \
  --attr attr.npz --ohe ohe.npz --crop-width 1000 \
  --output annotations.tsv --workers 8 --verbose

# Directly from a contribution BigWig + indexed FASTA + peak BED (with genomic export)
hmmmph annotate \
  --motifs motifs.h5 \
  --attr-bw contrib.bigWig --fasta hg38.fa \
  --regions-bed peaks.narrowPeak.gz --region-width 2114 --crop-width 1000 \
  --output annotations.tsv \
  --output-genomic hits_unique.tsv.gz --output-bed hits_unique.bed.gz \
  --workers 8 --verbose

# Common alternatives & options:
#   --active-bg-quantile 75 --expected-gap 20  (Precision-First alternative: highest F1, 4.1x lower shuf FPR)
#   --active-bg-quantile 60 --expected-gap 5   (High-Recall alternative: ~1.9x v0.2 hit count, still above Fi-NeMo)
#   --min-posterior 0.5                        (or filter post-hoc: sharpest single-motif precision / lowest null FPR)
#   --min-occupancy 0.8                        (or filter post-hoc: keep split-mass palindromes while dropping noise)
#   --no-posteriors                            (fastest Viterbi only; ~2x faster end-to-end)
#   --attr-mode hybrid                         (projected + 4-ch hypothetical on dense .npz)
#   --stream-batch-size 16384                  (low-RAM streaming, byte-identical output)
```

Output is a tab-separated file with columns `sequence_id`, `motif_name`, `strand`, `start`, `end`, `alpha`, `log_score`, `llr`, `hit_cosine`, `posterior_prob`, `motif_occupancy` (all Viterbi hits are emitted by default so you can rank or filter post-hoc on `llr` / `hit_cosine` / `posterior_prob` / `motif_occupancy`; pass `--no-posteriors` to omit the last two columns). See [docs/cli.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/cli.md) for all flags.

### 2. Generate an HTML QC report (`hmmmph report`)

```bash
# Full QC report + stranded BigWig metaplots (e.g., PRO-cap, ChIP-seq / ChIP-nexus) + companion TSVs
hmmmph report \
  --annotations annotations.tsv \
  --motifs motifs.h5 \
  --attr attr.npz --ohe ohe.npz --crop-width 1000 \
  --signal-plus sample_pl.bigWig --signal-minus sample_mn.bigWig \
  --regions-npz regions.npz \
  --signal-label "PRO-cap signal" \
  --tsv-dir report_tsvs/ \
  --output report.html

# Unstranded assay (ATAC-seq / DNase-seq)
hmmmph report \
  --annotations annotations.tsv \
  --motifs motifs.h5 \
  --attr attr.npz --ohe ohe.npz \
  --signal sample_atac.bigWig --regions-bed peaks.narrowPeak.gz --region-width 2114 \
  --signal-label "ATAC-seq signal" \
  --output report_atac.html
```

Omit `--attr`/`--ohe` and signal flags for a lightweight count/logo report. See [docs/report-guide.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/report-guide.md) for definitions of all QC metrics and plots.

### 3. Python API

```python
from hmmmph import AttributionMap, Motif, annotate

motif = Motif(name="CTCF", pwm=pwm_array, mean_hyp_contrib=mhc_array)
attr_map = AttributionMap(sequence="ACGT...", attributions=attr_array)

anns = annotate(
    attr_map, [motif], trans_motif=0.05, sigma2=0.5, sigma2_bg=1.0, compute_posteriors=True
)
for a in anns:
    print(a.motif_name, a.strand, a.start, a.end, a.alpha, a.posterior_prob, a.motif_occupancy)
```

For batch decoding, exact Forward–Backward tables (`ViterbiDecoder.forward_backward`, `segment_posteriors`, `ForwardBackwardResult`), and automatic calibration from Python, see `ViterbiDecoder`, `AttributionBatch`, and the calibration helpers (`fit_alpha_priors`, `fit_student_t_scale`, `fit_active_bg_scale`, `fit_seqlet_coherence`, `make_trans_motif`) exported from `hmmmph`.

## Performance & Memory

The pipeline streams `.npz` or contribution BigWig inputs into **2-bit byte-packed DNA** + compact 2-D scalar projected arrays (`AttributionBatch`), then runs **length-bucketed OpenBLAS `float32` `SGEMM`**, **specialized `float32` Stage-0 + exact PWM-before-CDF branch-and-bound pruning**, **sparsity-guarded `nogil` Numba DP**, and **two-pass active-halo Forward–Backward** posterior inference.

Measured on full datasets (`projected` + `window_t` default + `two_state`, `1,000 bp` windows, 16 CPUs):

| Dataset (ENCODE ID) | Peaks | States (K) | Decode — `--no-posteriors` (16 CPU) | Decode — Default `--posteriors` (16 CPU) | Peak RSS (8 CPU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| K562 ATAC-seq (`ENCSR893SUD`) | 269,718 | 120 | **34.5s** (`7.8k seq/s`) | **113.5s** (`2.4k seq/s`) | **0.6–3.2 GiB*** |
| K562 DNase-seq (`ENCSR281PSW`) | 210,783 | 82 | **15.4s** (`13.7k seq/s`) | **56.8s** (`3.7k seq/s`) | — |
| K562 PRO-cap count (`ENCSR220XSM`) | 56,129 | 44 | **6.6s** (`8.5k seq/s`) | **15.3s** (`3.7k seq/s`) | **0.9 GiB** |
| K562 PRO-cap profile (`ENCSR220XSM`) | 56,129 | 76 | **5.3s** (`10.5k seq/s`) | **14.1s** (`4.0k seq/s`) | **0.9 GiB** |
| K562 CTCF ChIP-seq (`ENCSR263BFL`) | 45,913 | 6 | **0.77s** (`59.5k seq/s`) | **1.54s** (`29.8k seq/s`) | **0.8 GiB** |

*\*`3.2 GiB` in-memory default or `0.6 GiB` with `--stream-batch-size 16384` (byte-identical output).*

Full-dataset `hmmmph report` (QC evaluation + empirical Hit CWMs + `figwig` BigWig metaplots + vector SVG HTML + TSVs) completes in **17–24s** (`1.4 GiB` RSS) for 56,129 K562 PRO-cap peaks and **37–43s** for all 269,718 K562 ATAC-seq peaks. See [docs/benchmarks.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/benchmarks.md) for full accuracy and runtime tables.

## Documentation

| Document | Description |
| --- | --- |
| [docs/cli.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/cli.md) | `hmmmph annotate` & `hmmmph report` CLI reference, posterior filtering, and file formats |
| [docs/model-and-calibration.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/model-and-calibration.md) | Semi-Markov HMM, Forward–Backward posteriors, emission models, two-state background, and diffuse-pattern filters |
| [docs/report-guide.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/report-guide.md) | Interpreting HTML QC metrics (Projected/Hyp R², Seqlet/Strand/Any recall, Hit–Seqlet CWM similarity, posteriors, metaplots) & TSVs |
| [docs/benchmarks.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/benchmarks.md) | Full-dataset K562 benchmarks (`ATAC`, `DNase`, `PRO-cap`, `CTCF`), orthogonal ChIP-seq & promoter grammar vs. Fi-NeMo, and streaming |
| [docs/architecture.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/architecture.md) | Package layout, 2-bit DNA data model, and SGEMM + Numba + active-halo performance architecture |
| [CONTRIBUTING.md](https://github.com/Danko-Lab/hmmmph/blob/main/CONTRIBUTING.md) | Development install (`uv`), tests, linting/typechecking, benchmarking, and releasing |
| [ROADMAP.md](https://github.com/Danko-Lab/hmmmph/blob/main/ROADMAP.md) | Planned features and future directions |
| [CHANGELOG.md](https://github.com/Danko-Lab/hmmmph/blob/main/CHANGELOG.md) | Release history and notable changes |
| [historical_notes/](https://github.com/Danko-Lab/hmmmph/blob/main/historical_notes/README.md) | Archived pre-redesign audits and early design logs |

## Citation

If you use **hmmmph** in your research, please cite it using the [CITATION.cff](https://github.com/Danko-Lab/hmmmph/blob/main/CITATION.cff) metadata (also available via GitHub's **Cite this repository** button):

```bibtex
@software{he2026hmmmph,
  author       = {He, Adam Youlin},
  title        = {{hmmmph}: Hidden Markov Model Motif Phinder},
  year         = {2026},
  version      = {0.3.0},
  url          = {https://github.com/Danko-Lab/hmmmph}
}
```
