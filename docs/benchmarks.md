# K562 PRO-cap BPNet Benchmarks vs. Fi-NeMo

Benchmarks on K562 (`ENCSR220XSM`) PRO-cap BPNet **count** and **profile** heads (`56,129` peak regions; central `1,000 bp` window, `crop_offset = 557` inside `2,114 bp` regions, matching TF-MoDISco seqlet coordinates).

---

## Recommended Configurations

Two configurations stand out across both K562 PRO-cap heads (both using `--emission-model gaussian_bayes --background-model two_state --active-bg-quantile 80.0 --seq-weight 0.25 --prior-mode seqlet --expected-gap 20.0 --revcomp`):

1. **Balanced general-purpose default — `gaussian_bayes:hybrid:two_state`** (`hmmmph annotate` defaults):
   - Strongest all-around balance across **both** count and profile heads and **both** projected and hypothetical attribution spaces (`95.8% / 74.5%` seqlet recall, `98.9% / 89.7%` short-motif recall, $R^2_\text{proj} = 0.646 / 0.469$, $R^2_\text{hyp} = 0.557 / 0.460$, `0%` overlap, `0.00/kb` zero-null FPR).
2. **High-precision / low-FPR pick — `gaussian_bayes:projected:two_state`** (add `--attr-mode projected`):
   - Nearly identical seqlet recall (`95.6% / 74.4%`) and `100.0%` count short-motif recall, **highest profile $R^2_\text{proj}$ (`0.493`)**, **highest CWM cosine** (`0.9984` / `0.9872`), **4.3–5.7× lower shuffled-null FPR (`0.95–0.96/kb`)**, and ~30% faster decoding. Ideal when precision is prioritized or inputs contain projected-only attributions.

---

## 1. Benchmark Fairness & Alignment

1. **Dense hypothetical attributions:** Both `ENCSR220XSM_count` and `ENCSR220XSM_profile` `.npz` files store dense 4-channel hypothetical contributions (`97–99%` non-zero on unobserved channels), matching Fi-NeMo's `regions.npz['contributions']` (`float16`, `max |diff| < 1.2e-4`).
2. **Identical motif cores & $R^2$ scoring:** All methods are evaluated on the same trimmed motif cores (`threshold=0.3` on `contrib_scores`) with `refit_alpha=True` so reconstruction $R^2$ compares motif placements fairly.
3. **Overlapping-peak projection for Fi-NeMo:** Because PRO-cap peaks frequently overlap (e.g., divergent TSSs 50–300 bp apart), Fi-NeMo's `hits_unique.tsv.gz` / `hits_filtered.tsv.gz` deduplicates genomic hits across peaks, assigning each genomic locus to a single `peak_id`. `load_finemo_hits(..., region_intervals=...)` projects every genomic Fi-NeMo hit onto **all** evaluated peak windows containing it, avoiding an artificial ~35% drop in Fi-NeMo recall on neighboring peaks.

---

## 2. 2,000-Peak Head-to-Head Results vs. Fi-NeMo

All HMMMPH models run with `--revcomp --seq-weight 0.25 --prior-mode seqlet --active-bg-quantile 80.0 --expected-gap 20.0` (8 CPUs, `refit_alpha=True`).

### K562 Count Head (`2,000` peaks × `1,000 bp`, `22/22` motifs, `2,565` seqlets)

| Method | Hits | Hits/pk | Seqlet rec | Strand rec | Short rec | $R^2_\text{proj}$ | $R^2_\text{hyp}$ | CWM cos (p) | Overlap | Zero FPR/kb | Shuf FPR/kb | Time (8 CPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gaussian_bayes:hybrid:two_state`** *(default)* | 15,627 | 7.81 | **95.8%** | 94.2% | 98.9% | **0.646** | **0.557** | 0.9973 | **0%** | **0.00** | 5.43 | **1.3s** |
| `student_t:hybrid:two_state` | 11,755 | 5.88 | 95.8% | 94.1% | 98.9% | 0.627 | 0.537 | **0.9986** | **0%** | **0.00** | 3.38 | 8.4s |
| `gaussian_bayes:projected:two_state` | 10,630 | 5.32 | 95.6% | 94.2% | **100.0%** | 0.626 | 0.530 | 0.9984 | **0%** | **0.00** | **0.96** | **1.0s** |
| `gaussian_bayes:hypothetical:two_state` | 19,972 | 9.99 | 95.7% | 93.3% | 98.6% | 0.653 | 0.572 | 0.9951 | **0%** | **0.00** | 8.88 | 1.0s |
| `student_t:hybrid:single` | 16,661 | 8.33 | 95.0% | 93.0% | 97.5% | 0.641 | 0.551 | 0.9977 | **0%** | **0.00** | 4.66 | 9.0s |
| `gaussian:hypothetical:single` *(legacy)* | 17,567 | 8.78 | 95.4% | 93.1% | 97.5% | 0.646 | 0.559 | 0.9943 | **0%** | **0.00** | 6.58 | 0.7s |
| Fi-NeMo `hits_filtered` ($\lambda=0.7$) | 38,668 | 19.33 | 96.4% | 96.1% | 99.3% | 0.679 | 0.577 | 0.9937 | 25.7% | — | — | — |
| Fi-NeMo `hits_unique` ($\lambda=0.7$) | 40,504 | 20.25 | 97.4% | 97.1% | 99.3% | 0.683 | 0.581 | 0.9926 | 26.5% | — | — | — |

### K562 Profile Head (`2,000` peaks × `1,000 bp`, `73/82` pre-IC-filter motifs, `2,403` seqlets)

| Method | Hits | Hits/pk | Seqlet rec | Strand rec | Short rec | $R^2_\text{proj}$ | $R^2_\text{hyp}$ | CWM cos (p) | Overlap | Zero FPR/kb | Shuf FPR/kb | Time (8 CPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gaussian_bayes:hybrid:two_state`** *(default)* | 12,758 | 6.38 | **74.5%** | 72.6% | **89.7%** | 0.469 | **0.460** | 0.9811 | **0%** | **0.00** | 4.06 | **4.0s** |
| `gaussian_bayes:projected:two_state` | 9,282 | 4.64 | 74.4% | **73.0%** | 89.4% | **0.493** | 0.374 | **0.9872** | **0%** | **0.00** | **0.95** | **2.7s** |
| `student_t:hybrid:two_state` | 10,017 | 5.01 | 74.0% | 71.8% | 84.4% | 0.413 | 0.366 | 0.9829 | **0%** | **0.00** | 2.42 | 26.2s |
| `gaussian_bayes:hypothetical:two_state` | 15,680 | 7.84 | 72.2% | 69.8% | 85.0% | 0.434 | 0.489 | 0.9626 | **0%** | **0.00** | 6.31 | 3.9s |
| `student_t:hybrid:single` | 15,200 | 7.60 | 73.4% | 71.2% | 82.9% | 0.432 | 0.391 | 0.9819 | **0%** | **0.00** | 2.65 | 26.2s |
| `gaussian:hypothetical:single` *(legacy)* | 4,401 | 2.20 | 61.8% | 60.7% | 67.4% | 0.343 | 0.313 | 0.9725 | **0%** | 0.13 | 0.79 | 2.5s |
| Fi-NeMo `l08_filtered` ($\lambda=0.8$) | 22,450 | 11.23 | 66.4% | 66.1% | 86.8% | 0.380 | 0.300 | 0.9948 | 33.1% | — | — | — |
| Fi-NeMo `l08_unique` ($\lambda=0.8$) | 34,174 | 17.09 | 67.3% | 67.0% | 86.8% | 0.399 | 0.315 | 0.9944 | 34.3% | — | — | — |
| Fi-NeMo `l07_filtered` ($\lambda=0.7$) | 63,054 | 31.53 | 67.0% | 66.7% | 90.6% | 0.429 | 0.341 | 0.9865 | 37.0% | — | — | — |
| Fi-NeMo `l07_unique` ($\lambda=0.7$) | 99,720 | 49.86 | 68.0% | 67.6% | 90.9% | 0.463 | 0.364 | 0.9866 | 47.6% | — | — | — |

### Key Takeaways
- **Profile head:** `gaussian_bayes:hybrid:two_state` beats all four Fi-NeMo baselines on overall seqlet recall (`74.5%` vs. `66.4–68.0%`), projected $R^2$ (`0.469` vs. `0.380–0.463`), and hypothetical $R^2$ (`0.460` vs. `0.300–0.364`), with **3.1× fewer short-motif hits** than `l08_filtered` and **0% overlapping hits** (vs. `33.1–47.6%`).
- **Count head:** `95.8%` seqlet recall, `98.9%` short-motif recall, `0.9973` CWM cosine, $R^2_\text{proj} = 0.646$, and `0%` overlap using **2.5× fewer hits** than `hits_filtered`.
- **Incremental-hit audit:** isolated Fi-NeMo-only hits not overlapping `gaussian_bayes:hybrid:two_state` have median refit $\alpha = 0.09\text{–}0.10$ and explain only `1.4–2.6%` of projected variance combined, whereas HMMMPH-only profile hits missed by Fi-NeMo have median $\alpha = 0.26$ and explain `6.7%` of projected variance.

---

## 3. Diffuse Profile-Head Pattern Mitigation

Auditing all 82 K562 profile-head TF-MoDISco patterns identified four biases favoring 35–50 bp diffuse background clusters, resolved by the current defaults:

1. **`--length-neutral-transitions`:** removes the `+3.05` nat geometric stay-cost head start enjoyed by 50 bp patterns over 8 bp motifs.
2. **`--seq-weight-cap-len 10.0`:** caps linear-$L$ sequence LLR accumulation on 40–50 bp repeats/AT-stretches.
3. **Robust IQR/MAD `fit_alpha_priors`:** prevents outlier seqlets from blowing up $\tau_m$ on diffuse clusters.
4. **`--min-mean-ic 0.4 --min-seqlet-cosine 0.4`:** drops all 44 diffuse/incoherent profile patterns (keeping `38/82` structured motifs and `22/22` count motifs, whose minimum mean IC is `0.81` and minimum seqlet cosine is `0.77`).

### Borderline Pattern Audit (`pos_pattern_37`, `pos_pattern_26`, `pos_pattern_35`)
- **Dropped composites/degenerates are cleanly absorbed by core motifs:**
  - `pos_pattern_37` (62 seqlets, spaced Inr/TATA composite, `mean_ic=0.342`): **100%** any-motif recall and **98.4% (61/62)** with *both* halves individually called, improving window $R^2_\text{proj}$ (`0.738 → 0.844`) and $R^2_\text{hyp}$ (`0.567 → 0.767`).
  - `pos_pattern_26` (239 seqlets, degenerate TATA core in 34 empty flank bases, `mean_ic=0.128`): **97.9%** core absorption by TATA/GATA/Inr, nearly doubling $R^2_\text{hyp}$ (`0.210 → 0.407`).
- **Kept repeat/transcribed elements:**
  - `pos_pattern_40` (`SNR=0.422`, `4,527` hits, strong antisense PRO-cap peak) and `pos_pattern_19` (LINE-1 5′ UTR / YY1, `SNR=3.033`, `6,945` hits, strong sense PRO-cap peak) are genuinely active transcribed elements.
  - `pos_pattern_35` (49 bp Alu repeat, `SNR=0.232`, `4,199` hits vs. Fi-NeMo's `5,113`) reflects a genuine low-amplitude flanking Alu attribution (`med_alpha=0.341`, `cos_p=0.858`) with flat local PRO-cap signal and does not steal from core TFs (`96.9%` of its spans revert to background when dropped, `<0.002` global $R^2$ change). Pass `--min-snr 0.25` to exclude low-SNR repeats.

---

## 4. Full-Dataset Runtime & Peak RSS (`56,129` Peaks × `1,000 bp`, 8 CPUs)

Measured with `--workers 8 --chunk-size 250 --crop-width 1000`, default `gaussian_bayes:hybrid:two_state`, including `figwig` stranded PRO-cap BigWig metaplots + companion TSVs:

| Task | Wall Time (8 CPUs) | Peak RSS | Output |
| --- | ---: | ---: | --- |
| `hmmmph annotate` — Count (`22/22` motifs, `44` states) | **40–46s** (`2,230–2,730 seq/s` decode) | **1.4–1.5 GiB** | `428,498` hits |
| `hmmmph report` — Count (full QC + `figwig` metaplots) | **22–23s** (`1.9–3.0s` eval, `1.1–1.8s` plots) | **1.4 GiB** | `2.5 MB` HTML + TSVs |
| `hmmmph annotate` — Profile (`38/82` motifs, `76` states) | **32–44s** (`2,130–2,680 seq/s` decode) | **1.4 GiB** | `387,750` hits |
| `hmmmph report` — Profile (full QC + `figwig` metaplots) | **17–24s** (`1.7–2.0s` eval, `2.3–2.8s` plots) | **1.4 GiB** | `7.1 MB` HTML + TSVs |

Compared to the pre-optimization `ProcessPoolExecutor` + Matplotlib-logo baseline (`58s`/`138s` annotate, `71s`/`107s` report, `~4.3 GiB` RSS, `32 MB` profile HTML), this represents a **~2–4× speedup**, **3× lower peak RAM**, and **~4.5× smaller HTML output** with exact decoding parity.

---

## Reproducing Benchmarks

Use `scripts/benchmark_vs_finemo.py` to compare HMMMPH configurations against TF-MoDISco seqlets and Fi-NeMo hits on your own dataset:

```bash
uv run python scripts/benchmark_vs_finemo.py \
  --motifs motifs.h5 --attr attr.npz --ohe ohe.npz \
  --output-dir bench_out \
  --finemo-hits finemo/hits.tsv \
  --models gaussian_bayes:hybrid:two_state gaussian_bayes:projected:two_state \
           student_t:hybrid:two_state gaussian:hypothetical:single \
  --run-null-fpr
```
