# hmmmph

**Hidden Markov Model Motif Phinder** — a Python library for annotating attribution maps from sequence-to-function deep learning models with curated transcription factor (TF) binding motifs.

## What it does

Given:
- A set of TF binding motifs (PWMs + mean hypothetical contribution profiles from TFModisco)
- One or more attribution maps (4×N arrays of per-nucleotide importance scores, e.g. from DeepLIFT or integrated gradients)

`hmmmph` returns a list of motif annotations — where each known motif occurs, its estimated amplitude, and its log emission score — by running a semi-Markov HMM decoder over the joint (sequence, attribution) signal.

## Approach

The model treats each position as a joint observation of a DNA base (Dirichlet-smoothed PWM term, weighted by `--seq-weight 0.25`) and its attribution signal in `--attr-mode hybrid` (combining OHE-projected actual contributions `contrib_scores` with full 4-channel hypothetical contributions `hypothetical_contribs`), plus a sticky two-state background (`bg_quiet` for low-signal flanks and `bg_active` for elevated peak interiors). Motif amplitude $\alpha > 0$ is marginalized analytically under an empirical truncated-normal prior fitted from TF-MoDISco seqlets (`--emission-model gaussian_bayes`, shared variance across motif and active background to prevent variance arbitrage; heavy-tailed `--emission-model student_t` and legacy `--emission-model gaussian` are also supported). Exact semi-Markov Viterbi decoding finds the optimal non-overlapping segmentation across both forward and reverse-complement motif states.

See [notes/idea_log.md](notes/idea_log.md) for the original derivation, [notes/architecture_review_and_redesign.md](notes/architecture_review_and_redesign.md) for the redesigned emission/calibration architecture, and [notes/k562_benchmark_results.md](notes/k562_benchmark_results.md) for K562 PRO-cap benchmarks vs. Fi-NeMo.

## Installation

```bash
pip install hmmmph
```

From a local checkout, install the editable package with pip:

```bash
pip install -e .
```

If you use uv, either add the published package to your project or install the local
checkout into a uv-managed environment:

```bash
uv add hmmmph
uv pip install -e .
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
#   --max-sequences N                cap leading sequences loaded from --attr/--ohe
#   --crop-width W                   central crop width (e.g. 1000 for 2114 bp regions)
#   --keep-negative-alpha            allow alpha <= 0 placements during decoding (disallowed by default)
#   --min-alpha A                    enforce alpha >= A inside emission scoring (default: 0.0)
#   --seq-weight W                   weight on motif/background sequence log-probs (default: 0.25)
#   --seq-weight-cap-len BP          cap sequence LLR scaling for motifs longer than BP (default: 10.0, 0 disables)
#   --length-neutral-transitions / --no-length-neutral-transitions
#                                    compensate geometric bg stay cost across motif lengths (default: enabled)
#   --pwm-pseudocount C              Dirichlet pseudocount for PWM smoothing (default: 1.0)
#   --uniform-bg-freqs               use uniform 0.25 base freqs instead of empirical --ohe freqs
#   --sigma2-floor-frac 1.0          floor per-motif sigma2 at FRAC * sigma2_bg (legacy gaussian mode)
#   --decode-cwm-trim-threshold 0.3
#                                    crop motifs to CWM/contrib support for decoding & calibration
#   --sigma2-cwm-trim-threshold FRAC
#                                    optional override for sigma2 calibration cropping only
#   --min-snr 0.05                   drop motifs with ||F||²/(4·L·sigma2) below threshold (default: 0.05)
#   --min-mean-ic 0.4                drop low-IC diffuse patterns by mean PWM IC (default: 0.4, 0 disables)
#   --min-seqlet-cosine 0.4          drop incoherent clusters by median seqlet cosine (default: 0.4, 0 disables)
#   --min-informative-cols N         require at least N columns above --informative-ic-threshold
#   --workers N                      parallel worker threads (GIL-free Numba/OpenBLAS, default: 1)
#   --chunk-size N                   sequences per worker task when --workers > 1 (e.g. 250)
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
from hmmmph import AttributionMap, Motif, annotate

motif = Motif(name="CTCF", pwm=pwm_array, mean_hyp_contrib=mhc_array)
attr_map = AttributionMap(sequence="ACGT...", attributions=attr_array)

# annotate returns a list of Annotation objects sorted by start position
anns = annotate(attr_map, [motif], trans_motif=0.05, sigma2=0.5, sigma2_bg=1.0)
for a in anns:
    print(a.motif_name, a.strand, a.start, a.end, a.alpha)
```

Parameters are auto-estimated by the CLI; for programmatic use see `ViterbiDecoder` and the calibration helpers (`fit_alpha_priors`, `fit_student_t_scale`, `fit_active_bg_scale`, `fit_sigma2`, `fit_sigma2_bg`, `apply_sigma2_floor`, `make_trans_motif`) exported from `hmmmph`.

## Calibration on real data

Sequence-to-function attribution maps are heteroscedastic: flanks are near-zero while regulatory peak interiors have elevated diffuse background signal. Under a naive single-variance plug-in MLE model, per-motif variance differences create normalization-constant arbitrage (degenerate patterns winning on quiet windows) and a single background scale either overcalls peaks or undercalls moderate sites.

By default, `hmmmph annotate` calibrates the redesigned model automatically:

- **Shared-variance marginal likelihood (`--emission-model gaussian_bayes`):** motifs share the active-background variance scale with an empirical truncated-normal prior on $\alpha > 0$ fitted via robust IQR/MAD scaling from TF-MoDISco seqlet windows (`fit_alpha_priors`), eliminating variance arbitrage and penalizing weak-amplitude calls.
- **Two-state background (`--background-model two_state`):** calibrates `bg_quiet` from the robust median background scale (`fit_student_t_scale`) and `bg_active` from the empirical upper quantile of background attribution variance (`fit_active_bg_scale`, default `--active-bg-quantile 80.0`; raise to call fewer, stronger hits).
- **CWM-core trimming & diffuse-pattern quality filters (`--decode-cwm-trim-threshold 0.3 --min-mean-ic 0.4 --min-seqlet-cosine 0.4 --min-snr 0.05`):** trims padded TF-MoDISco flanks using `contrib_scores` before applying SNR, mean-IC, and per-seqlet coherence (`fit_seqlet_coherence`) filters, preserving genuine short motifs (4–5 bp Inr / TATA) while removing diffuse unmatchable background-composition clusters. Raise `--min-snr` (e.g. `--min-snr 0.25`) if you also want to exclude weak, low-SNR repeat elements (such as flanking Alu copies) while retaining active core motifs and transcribed elements.
- **Length-fair sequence & transition scoring (`--seq-weight 0.25 --seq-weight-cap-len 10.0 --length-neutral-transitions --prior-mode seqlet`):** bounds sequence LLR scaling on long repeats/composites (`L > 10` bp) and compensates geometric background self-transition costs across motif lengths so 40–50 bp patterns cannot outcompete crisp TF motifs on length or sequence alone.
- **Legacy mode (`--emission-model gaussian`):** retains `apply_sigma2_floor` (`--sigma2-floor-frac 1.0`) for backwards compatibility.

## Short-motif behavior

Short initiator elements (e.g. 4–5 bp Inr / CA / TA) are common and important in PRO-cap attribution maps. The semi-Markov model handles them cleanly with a few important properties:

- **No self-fragmentation or overlaps:** unlike linear competitive reconstruction (Fi-NeMo), semi-Markov Viterbi guarantees **0% overlapping hits** and penalizes splitting one long motif (e.g. TATA) into multiple shorter sub-motifs (e.g. TA) via per-hit transition costs.
- **Trim-before-filter preserves short cores:** trimming padded TF-MoDISco windows before applying `--min-snr` keeps genuine short motifs alive while still rejecting degenerate patterns.
- **Seqlet-weighted priors & hybrid scoring:** `--prior-mode seqlet` and `--attr-mode hybrid` (or `projected` for `<1/kb` shuffled-null FPR) keep short-motif precision high without overcalling quiet flanks.

## Performance & Memory

The pipeline uses chunked `.npz` streaming with **2-bit DNA byte-packing** (4 bases/byte, `AttributionBatch`), **length-bucketed OpenBLAS `float32` `SGEMM`** + **branch-and-bound lazy PWM scoring** inside `nogil` Numba kernels, single-pass Numba QC evaluation, multi-threaded `figwig` BigWig metaplots, and vector SVG motif cards.

On full-dataset K562 PRO-cap BPNet (**56,129 peaks × 1,000 bp**, 8 CPUs, `--workers 8 --chunk-size 250`):

| Task | Wall Time (8 CPUs) | Peak Tree RSS | Output |
| --- | ---: | ---: | --- |
| `hmmmph annotate` — Count head (22 motifs / 44 states) | **39.5s** (2,729 seq/s decode) | **1.36 GiB** | 432,033 hits |
| `hmmmph report` — Count head (full QC + `figwig` BigWig metaplots) | **22.3s** | **1.40 GiB** | 2.5 MB HTML + TSVs |
| `hmmmph annotate` — Profile head (38/82 filtered motifs / 76 states) | **31.5s** (2,679 seq/s decode) | **1.41 GiB** | 387,750 hits |
| `hmmmph report` — Profile head (full QC + `figwig` BigWig metaplots) | **16.8s** | **1.38 GiB** | 11 MB HTML + TSVs |

## Status

Core annotation, redesigned Bayesian/Student-t emission & two-state calibration, Fi-NeMo-style HTML QC reporting with `figwig`-backed stranded/unstranded metaplots, benchmarking (`scripts/benchmark_vs_finemo.py`), and CPU/memory optimizations are implemented and verified. See [notes/k562_benchmark_results.md](notes/k562_benchmark_results.md) for benchmark results.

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
uv sync                                         # create/update .venv from uv.lock
uv run pytest                                   # run tests
uv run ruff check src/ scripts/ tests/          # lint
uv run ruff format --check src/ scripts/ tests/ # formatting check
uv run ty check src/                            # type check
uv run python scripts/benchmark_decode_throughput.py --help
```
