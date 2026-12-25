# hmmmph 😤

**Hidden Markov Model Motif Phinder** — a fast Python library and CLI for annotating deep learning attribution maps (e.g., DeepLIFT/SHAP on BPNet, ChromBPNet, ProCapNet, ReporterNet, Cherimoya) with curated transcription factor (TF) binding motifs using an exact semi-Markov HMM.

## Overview

Given a TF-MoDISco HDF5 motif library and sequence attribution maps (either `(n, 4, N)` DeepLIFT/SHAP `.npz` arrays + one-hot DNA, or a scalar contribution BigWig + indexed reference FASTA + peak BED), `hmmmph` segments each sequence into **non-overlapping motif instances** plus background by running exact semi-Markov Viterbi decoding over the joint `(sequence, attribution)` signal:

- **Zero overlapping or self-fragmented hits** by construction — especially helpful for short and self-similar motifs (e.g., 4–5 bp Inr, TATA).
- **Shared-variance Bayesian emission (`gaussian_bayes`, default)** with an empirical zero-centered half-normal positive-amplitude prior (`--alpha-prior half_normal`, default) fitted from TF-MoDISco seqlets, sticky **two-state background** (`bg_quiet` + `bg_active`, calibrated with `--active-bg-quantile 85.0 --active-bg-floor-frac 0.25` across PRO-cap, ATAC, DNase, and TF ChIP-seq), **projected** (`--attr-mode projected`, default) or **hybrid** attribution scoring, `--seq-weight 0.4`, forward & reverse-complement motif states, and automatic **diffuse-pattern quality filtering**.
- **Exact semi-Markov Forward–Backward posteriors & MEA decoding (`--posteriors`, `--decode-mode posterior`)** — calibrated `[0, 1]` per-hit `posterior_prob` (`P(hit)`) and `motif_occupancy` (`P(any)`) confidence scores with `--min-posterior`/`--min-occupancy` filtering, plus exact non-overlapping Maximum Expected Accuracy posterior decoding (`--posterior-mode segment` for peak precision/AUPRC or `occupancy` to rescue split-mass palindrome/paralog loci) and opt-in out-of-core streaming (`--stream-batch-size`).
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
# Default pick: gaussian_bayes + projected + two_state (from .npz attributions + OHE)
hmmmph annotate \
  --motifs motifs.h5 \
  --attr attr.npz \
  --ohe ohe.npz \
  --crop-width 1000 \
  --output annotations.tsv \
  --workers 8 --verbose

# Directly from a contribution score BigWig + indexed FASTA + peak BED (~3.6x faster load)
hmmmph annotate \
  --motifs motifs.h5 \
  --attr-bw contrib.bigWig \
  --fasta hg38.fa \
  --regions-bed peaks.narrowPeak.gz --region-width 2114 --crop-width 1000 \
  --output annotations.tsv \
  --output-genomic hits_unique.tsv.gz --output-bed hits_unique.bed.gz \
  --workers 8 --verbose

# With exact Forward-Backward posterior probabilities on Viterbi calls (and optional filtering)
hmmmph annotate \
  --motifs motifs.h5 \
  --attr-bw contrib.bigWig --fasta hg38.fa --regions-bed regions.bed.gz \
  --posteriors --min-occupancy 0.8 \
  --output annotations_post.tsv \
  --workers 8 --verbose

# Exact posterior MEA decoding alternatives (automatically outputs posterior columns):
#   - segment @ 0.5: highest precision, lowest shuffled-null FPR, cleanest single-motif IDs
#   - occupancy @ 0.4: maximum recall/F1, rescues split-mass palindromes & paralogs (add --seqlet-exponent 0.5 for multi-TF rebalancing)
hmmmph annotate \
  --motifs motifs.h5 \
  --attr-bw contrib.bigWig --fasta hg38.fa --regions-bed regions.bed.gz \
  --decode-mode posterior --posterior-mode segment --posterior-threshold 0.5 \
  --output annotations_mea_seg.tsv \
  --workers 8 --verbose

# Optional hybrid mode (projected + 4-channel hypothetical; requires dense hypothetical .npz)
hmmmph annotate \
  --motifs motifs.h5 \
  --attr attr.npz \
  --ohe ohe.npz \
  --crop-width 1000 \
  --attr-mode hybrid \
  --output annotations_hybrid.tsv \
  --workers 8 --verbose
```

Output is a tab-separated file with columns `sequence_id`, `motif_name`, `strand`, `start`, `end`, `alpha`, `log_score` (plus `posterior_prob`, `motif_occupancy` when `--posteriors`, `--min-posterior`, `--min-occupancy`, or `--decode-mode posterior` is enabled). See [docs/cli.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/cli.md) for a guide to choosing between default Viterbi, `segment`/`occupancy` posterior decoding, `--seqlet-exponent`, and `--stream-batch-size` (plus `--min-snr 0.25` to exclude low-SNR repeat elements).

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

The pipeline streams `.npz` or contribution BigWig inputs into **2-bit byte-packed DNA** + compact 2-D scalar projected arrays (`AttributionBatch`), then runs **length-bucketed OpenBLAS `float32` `SGEMM`**, **specialized `float32` Stage-0 + exact PWM-before-CDF branch-and-bound pruning**, **sparsity-guarded `nogil` Numba DP**, and (when `--posteriors` is enabled) **two-pass active-halo Forward–Backward**.

Measured on 8 CPUs (`projected` + `gaussian_bayes` + `two_state`, `1,000 bp` windows):

| Dataset (ENCODE ID) | Peaks | States (K) | Decode — Viterbi | Decode — `+Posteriors` | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| K562 PRO-cap count (`ENCSR220XSM`) | 56,129 | 44 | **3.44s** (`16,300 seq/s`) | **14.97s** | **0.9 GiB** |
| K562 PRO-cap profile (`ENCSR220XSM`) | 56,129 | 76 | **4.19s** (`13,400 seq/s`) | **13.24s** | **0.9 GiB** |
| K562 CTCF ChIP-seq (`ENCSR263BFL`) | 45,913 | 6 | **0.57s** (`80,500 seq/s`) | **2.00s** | **0.8 GiB** |
| K562 ATAC-seq (`ENCSR893SUD`, 25k) | 25,000 | 120 | **1.49s** (`16,800 seq/s`) | **7.44s** | **~1.1 GiB** |

Full-dataset `hmmmph report` (QC evaluation + empirical Hit CWMs + `figwig` BigWig metaplots + vector SVG HTML + TSVs) completes in **17–24s** (`1.4 GiB` RSS) for 56,129 K562 PRO-cap peaks and **37–43s** for all 269,718 K562 ATAC-seq peaks. See [docs/benchmarks.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/benchmarks.md) for full accuracy and runtime tables.

## Documentation

| Document | Description |
| --- | --- |
| [docs/cli.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/cli.md) | Full `hmmmph annotate` & `hmmmph report` CLI flag reference, file formats, and recipes |
| [docs/model-and-calibration.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/model-and-calibration.md) | Semi-Markov HMM formulation, emission models, two-state background, diffuse-pattern mitigation, and short-motif behavior |
| [docs/report-guide.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/report-guide.md) | Interpreting HTML QC metrics (Projected/Hyp R², Seqlet/Strand/Any recall, Hit–Seqlet CWM similarity, metaplots) & companion TSVs |
| [docs/benchmarks.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/benchmarks.md) | K562 PRO-cap BPNet benchmarks vs. Fi-NeMo, diffuse-pattern audit, and reproducing benchmarks |
| [docs/architecture.md](https://github.com/Danko-Lab/hmmmph/blob/main/docs/architecture.md) | Package layout, 2-bit DNA data model, and SGEMM + Numba performance architecture |
| [CONTRIBUTING.md](https://github.com/Danko-Lab/hmmmph/blob/main/CONTRIBUTING.md) | Development install (`uv`), tests, linting/typechecking, benchmarking, and releasing |
| [ROADMAP.md](https://github.com/Danko-Lab/hmmmph/blob/main/ROADMAP.md) | Planned features and future directions |
| [CHANGELOG.md](https://github.com/Danko-Lab/hmmmph/blob/main/CHANGELOG.md) | Release history and notable changes |
| [historical_notes/](https://github.com/Danko-Lab/hmmmph/blob/main/historical_notes/README.md) | Archived pre-redesign audits and early design logs |
