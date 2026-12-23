# hmmmph 😤

**Hidden Markov Model Motif Phinder** — a fast Python library and CLI for annotating deep learning attribution maps (e.g., BPNet, ChromBPNet, ProCapNet, ReporterNet, Cherimoya) with curated transcription factor (TF) binding motifs using an exact semi-Markov HMM.

## Overview

Given a TF-MoDISco HDF5 motif library and sequence attribution maps (either `(n, 4, N)` DeepLIFT/SHAP `.npz` arrays + one-hot DNA, or a scalar contribution BigWig + indexed reference FASTA + peak BED), `hmmmph` segments each sequence into **non-overlapping motif instances** plus background by running exact semi-Markov Viterbi decoding over the joint `(sequence, attribution)` signal:

- **Zero overlapping or self-fragmented hits** by construction — especially helpful for short and self-similar motifs (e.g., 4–5 bp Inr, TATA).
- **Shared-variance Bayesian emission (`gaussian_bayes`, default)** with an empirical positive-amplitude prior fitted from TF-MoDISco seqlets, sticky **two-state background** (`bg_quiet` + `bg_active`), **projected** (`--attr-mode projected`, default) or **hybrid** attribution scoring, forward & reverse-complement motif states, and automatic **diffuse-pattern quality filtering**.
- **Self-contained Fi-NeMo-style HTML QC reports** with vector SVG logos, seqlet recall, projected & hypothetical $R^2$, empirical Hit–Seqlet CWM similarity, and multi-threaded **`figwig` BigWig metaplots** (stranded and unstranded).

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

Standard `pip` is also supported (`pip install hmmmph`). For editable/development installation, testing, and linting, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Quick Start

### 1. Call motif instances (`hmmmph annotate`)

Two recommended configurations from K562 PRO-cap BPNet benchmarks ([docs/benchmarks.md](docs/benchmarks.md)):

```bash
# Default pick: gaussian_bayes + projected + two_state (from .npz attributions + OHE)
hmmmph annotate \
  --motifs motifs.h5 \
  --attr attr.npz \
  --ohe ohe.npz \
  --crop-width 1000 \
  --output annotations.tsv \
  --workers 8 --chunk-size 250 --verbose

# Or directly from a contribution score BigWig + indexed FASTA + peak BED (~3.6x faster load)
hmmmph annotate \
  --motifs motifs.h5 \
  --attr-bw contrib.bigWig \
  --fasta hg38.fa \
  --regions-bed peaks.narrowPeak.gz --region-width 2114 --crop-width 1000 \
  --output annotations.tsv \
  --output-genomic hits_unique.tsv.gz --output-bed hits_unique.bed.gz \
  --workers 8 --chunk-size 250 --verbose

# Optional hybrid mode (projected + 4-channel hypothetical; requires dense hypothetical .npz)
hmmmph annotate \
  --motifs motifs.h5 \
  --attr attr.npz \
  --ohe ohe.npz \
  --crop-width 1000 \
  --attr-mode hybrid \
  --output annotations_hybrid.tsv \
  --workers 8 --chunk-size 250 --verbose
```

Output is a tab-separated file with columns `sequence_id`, `motif_name`, `strand`, `start`, `end`, `alpha`, `log_score`. See [docs/cli.md](docs/cli.md) for all flags (including `--min-snr 0.25` to exclude low-SNR repeat elements).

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

Omit `--attr`/`--ohe` and signal flags for a lightweight count/logo report. See [docs/report-guide.md](docs/report-guide.md) for definitions of all QC metrics and plots.

### 3. Python API

```python
from hmmmph import AttributionMap, Motif, annotate

motif = Motif(name="CTCF", pwm=pwm_array, mean_hyp_contrib=mhc_array)
attr_map = AttributionMap(sequence="ACGT...", attributions=attr_array)

anns = annotate(attr_map, [motif], trans_motif=0.05, sigma2=0.5, sigma2_bg=1.0)
for a in anns:
    print(a.motif_name, a.strand, a.start, a.end, a.alpha)
```

For batch decoding and automatic calibration from Python, see `ViterbiDecoder`, `AttributionBatch`, and the calibration helpers (`fit_alpha_priors`, `fit_student_t_scale`, `fit_active_bg_scale`, `fit_seqlet_coherence`, `make_trans_motif`) exported from `hmmmph`.

## Performance & Memory

The pipeline streams `.npz` inputs into **2-bit byte-packed DNA** (`AttributionBatch`) and runs **length-bucketed OpenBLAS `float32` `SGEMM`** + **exact branch-and-bound lazy PWM scoring** inside `nogil` Numba threads.

Full K562 PRO-cap BPNet (**56,129 peaks × 1,000 bp**, 8 CPUs, `--workers 8 --chunk-size 250`):

| Task | Wall Time (8 CPUs) | Peak RSS | Output |
| --- | ---: | ---: | --- |
| `hmmmph annotate` — Count (`22/22` motifs / `44` states, `projected`) | **24–33s** (`~7,500 seq/s` decode, `7.4s`) | **0.9 GiB** | `293,448` hits (`.npz`) / `283,688` (`--attr-bw`) |
| `hmmmph report` — Count (full QC + `figwig` BigWig metaplots) | **22–23s** | **1.4 GiB** | `2.5 MB` HTML + TSVs |
| `hmmmph annotate` — Profile (`38/82` motifs / `76` states, `projected`) | **21–33s** (`~4,270 seq/s` decode, `13.1s`) | **0.9 GiB** | `229,021` hits (`.npz`) / `223,173` (`--attr-bw`) |
| `hmmmph report` — Profile (full QC + `figwig` BigWig metaplots) | **17–24s** | **1.4 GiB** | `7.1 MB` HTML + TSVs |

## Documentation

| Document | Description |
| --- | --- |
| [docs/cli.md](docs/cli.md) | Full `hmmmph annotate` & `hmmmph report` CLI flag reference, file formats, and recipes |
| [docs/model-and-calibration.md](docs/model-and-calibration.md) | Semi-Markov HMM formulation, emission models, two-state background, diffuse-pattern mitigation, and short-motif behavior |
| [docs/report-guide.md](docs/report-guide.md) | Interpreting HTML QC metrics (Projected/Hyp $R^2$, Seqlet/Strand/Any recall, Hit–Seqlet CWM similarity, metaplots) & companion TSVs |
| [docs/benchmarks.md](docs/benchmarks.md) | K562 PRO-cap BPNet benchmarks vs. Fi-NeMo, diffuse-pattern audit, and reproducing benchmarks |
| [docs/architecture.md](docs/architecture.md) | Package layout, 2-bit DNA data model, and SGEMM + Numba performance architecture |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development install (`uv`), tests, linting/typechecking, benchmarking, and releasing |
| [ROADMAP.md](ROADMAP.md) | Planned features and future directions |
| [CHANGELOG.md](CHANGELOG.md) | Release history and notable changes |
| [historical_notes/](historical_notes/README.md) | Archived pre-redesign audits and early design logs |
