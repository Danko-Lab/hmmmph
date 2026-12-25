# Benchmarks & Cross-Assay Validation

Benchmarks across **K562 PRO-cap BPNet** ([`ENCSR220XSM`](https://www.encodeproject.org/experiments/ENCSR220XSM/); `56,129` peaks, central `1,000 bp` window, `crop_offset = 557` inside `2,114 bp` regions) and five public **ENCODE GRAMMAR** ChromBPNet / BPNet datasets spanning ATAC-seq, DNase-seq, and TF ChIP-seq.

---

## Recommended Configurations

Current `v0.2.0` `hmmmph annotate` defaults (`--emission-model gaussian_bayes --attr-mode projected --background-model two_state --active-bg-quantile 85.0 --active-bg-floor-frac 0.25 --alpha-prior half_normal --seq-weight 0.4 --prior-mode seqlet --seqlet-exponent 1.0 --expected-gap 20.0 --decode-mode viterbi --revcomp`):

1. **Default pick — `v0.2.0` fast balanced Viterbi** (`hmmmph annotate` defaults):
   - Sharpest hit-centered assay signal metaplots, high CWM cosine similarity (`0.976–0.999` across all 4 assays), `0%` overlapping hits, `0.000/kb` zero-attribution FPR, and compatible with both `.npz` arrays and scalar contribution BigWigs (`--attr-bw` + `--fasta`).
   - Upgrading `--seq-weight 0.4` and `--alpha-prior half_normal` in `v0.2.0` lifts seqlet recall (`+0.2–1.7%`), projected $R^2$ (`+0.006–0.009`), orthogonal ChIP-seq recall (`+1.8–2.0%`), and ChIP F1 (especially on moderate-amplitude TFs such as `NRF1`, `CREB1`, `YY1`, and `CTCF`) while keeping fast Viterbi throughput (`2,300–16,000 seq/s` on 4 CPUs).
   - Raising `--active-bg-quantile 85.0` with `--active-bg-floor-frac 0.25` protects sparse single-TF ChIP-seq peak windows (`CTCF`, `GATA1`, `HNF4A`) without affecting broad-active assays (`PRO-cap`, `DNase`, `ATAC counts`).
2. **Higher-precision / lowest-FPR alternative — segment MEA (`--decode-mode posterior --posterior-mode segment --posterior-threshold 0.5`)**:
   - Only calls placements whose exact marginal posterior $P(m, s \mid X, S) > 0.5$. Cuts shuffled-null FPR `-4%` to `-11%` below `v0.2.0` default (even below `v0.1.0`) while raising ChIP precision (`+0.8–2.0%`), AUPRC (`+0.003–0.014`), and CWM cosine at `~3–4.5×` Viterbi runtime. Best for variant fine-mapping, motif-pair grammar/spacing, and strict binding catalogs.
3. **Maximum-recall / split-mass alternative — occupancy MEA (`--decode-mode posterior --posterior-mode occupancy --posterior-threshold 0.4`)**:
   - Maximizes span-level any-motif occupancy $P(\text{any}_t)$, rescuing palindromic or paralog-ambiguous loci (`NRF1`, `CREB1`, `ELF1`/`GABPA`) where posterior mass splits across competing placements (`+0.4–1.0%` ChIP recall and `+0.6%` CTCF seqlet recall over `v0.2.0` default at `~3.2–5.7×` Viterbi runtime). Optionally add `--seqlet-exponent 0.5` to further rebalance moderate-count vs. dominant TFs on multi-TF chromatin assays.
4. **Dense hypothetical alternative — `gaussian_bayes:hybrid:two_state`** (add `--attr-mode hybrid` with dense 4-channel `.npz` inputs):
   - Maximizes combined projected + hypothetical $R^2$ (`0.646 / 0.557` count, `0.469 / 0.460` profile on K562 PRO-cap) at higher hit counts and shuffled-null FPR.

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
| `gaussian_bayes:hybrid:two_state` | 15,627 | 7.81 | **95.8%** | 94.2% | 98.9% | **0.646** | **0.557** | 0.9973 | **0%** | **0.00** | 5.43 | **1.3s** |
| `student_t:hybrid:two_state` | 11,755 | 5.88 | 95.8% | 94.1% | 98.9% | 0.627 | 0.537 | **0.9986** | **0%** | **0.00** | 3.38 | 8.4s |
| **`gaussian_bayes:projected:two_state`** *(default)* | 10,630 | 5.32 | 95.6% | 94.2% | **100.0%** | 0.626 | 0.530 | 0.9984 | **0%** | **0.00** | **0.96** | **1.0s** |
| `gaussian_bayes:hypothetical:two_state` | 19,972 | 9.99 | 95.7% | 93.3% | 98.6% | 0.653 | 0.572 | 0.9951 | **0%** | **0.00** | 8.88 | 1.0s |
| `student_t:hybrid:single` | 16,661 | 8.33 | 95.0% | 93.0% | 97.5% | 0.641 | 0.551 | 0.9977 | **0%** | **0.00** | 4.66 | 9.0s |
| `gaussian:hypothetical:single` *(legacy)* | 17,567 | 8.78 | 95.4% | 93.1% | 97.5% | 0.646 | 0.559 | 0.9943 | **0%** | **0.00** | 6.58 | 0.7s |
| Fi-NeMo `hits_filtered` ($\lambda=0.7$) | 38,668 | 19.33 | 96.4% | 96.1% | 99.3% | 0.679 | 0.577 | 0.9937 | 25.7% | — | — | — |
| Fi-NeMo `hits_unique` ($\lambda=0.7$) | 40,504 | 20.25 | 97.4% | 97.1% | 99.3% | 0.683 | 0.581 | 0.9926 | 26.5% | — | — | — |

### K562 Profile Head (`2,000` peaks × `1,000 bp`, `73/82` pre-IC-filter motifs, `2,403` seqlets)

| Method | Hits | Hits/pk | Seqlet rec | Strand rec | Short rec | $R^2_\text{proj}$ | $R^2_\text{hyp}$ | CWM cos (p) | Overlap | Zero FPR/kb | Shuf FPR/kb | Time (8 CPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gaussian_bayes:hybrid:two_state` | 12,758 | 6.38 | **74.5%** | 72.6% | **89.7%** | 0.469 | **0.460** | 0.9811 | **0%** | **0.00** | 4.06 | **4.0s** |
| **`gaussian_bayes:projected:two_state`** *(default)* | 9,282 | 4.64 | 74.4% | **73.0%** | 89.4% | **0.493** | 0.374 | **0.9872** | **0%** | **0.00** | **0.95** | **2.7s** |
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

## 4. Cross-Assay Validation on Public ENCODE GRAMMAR Datasets

Validated with current defaults (`projected`, `gaussian_bayes`, `two_state`, `--active-bg-quantile 85.0 --active-bg-floor-frac 0.25`) directly from ENCODE contribution BigWigs (`--attr-bw` + `--fasta`), comparing `floor_frac` `0.05 -> 0.25`:

| Dataset (head) | ENCODE Annotation ID | Source Experiment | `q85_raw / med(σ²)` | Floor active? | Hits/pk (`0.05 -> 0.25`) | CWM cos (`0.05 -> 0.25`) | Any-motif recall |
| --- | --- | --- | ---: | :---: | :---: | :---: | ---: |
| K562 CTCF ChIP-seq (counts) | [`ENCSR263BFL`](https://www.encodeproject.org/annotations/ENCSR263BFL/) | `ENCSR000DWE` | `0.014` | Yes | `2.79 -> 1.64` (-41%) | `0.9854 -> 0.9944` | `94.2%` |
| K562 CTCF ChIP-seq (profile) | [`ENCSR263BFL`](https://www.encodeproject.org/annotations/ENCSR263BFL/) | `ENCSR000DWE` | `0.054` | Yes | `3.28 -> 1.90` (-42%) | `0.9653 -> 0.9829` | `92.8%` |
| K562 GATA1 ChIP-seq (counts) | [`ENCSR411PLH`](https://www.encodeproject.org/annotations/ENCSR411PLH/) | `ENCSR000EFT` | `0.107` | Yes | `4.17 -> 3.29` (-21%) | `0.9887 -> 0.9981` | `97.1%` |
| K562 GATA1 ChIP-seq (profile) | [`ENCSR411PLH`](https://www.encodeproject.org/annotations/ENCSR411PLH/) | `ENCSR000EFT` | `0.090` | Yes | `3.94 -> 2.84` (-28%) | `0.9716 -> 0.9930` | `96.9%` |
| HepG2 HNF4A ChIP-seq (counts) | [`ENCSR468WGQ`](https://www.encodeproject.org/annotations/ENCSR468WGQ/) | `ENCSR000EEU` | `0.208` | Yes | `3.07 -> 2.90` (-6%) | `0.9893 -> 0.9902` | `97.6%` |
| HepG2 HNF4A ChIP-seq (profile) | [`ENCSR468WGQ`](https://www.encodeproject.org/annotations/ENCSR468WGQ/) | `ENCSR000EEU` | `0.421` | No | `2.22 -> 2.22` (0%) | `0.9823 -> 0.9823` | `97.2%` |
| K562 ATAC-seq (profile) | [`ENCSR893SUD`](https://www.encodeproject.org/annotations/ENCSR893SUD/) | `ENCSR868FGK` | `0.169` | Yes | `2.24 -> 1.86` (-17%) | `0.9751 -> 0.9760` | `96.6%` |
| K562 ATAC-seq (counts) | [`ENCSR893SUD`](https://www.encodeproject.org/annotations/ENCSR893SUD/) | `ENCSR868FGK` | `1.306` | No | `1.52 -> 1.52` (0%) | `0.9946 -> 0.9946` | `98.1%` |
| K562 DNase-seq (counts) | [`ENCSR281PSW`](https://www.encodeproject.org/annotations/ENCSR281PSW/) | `ENCSR000EOT` | `1.018` | No | `5.14 -> 5.14` (0%) | `0.9953 -> 0.9953` | `99.0%` |
| K562 DNase-seq (profile) | [`ENCSR281PSW`](https://www.encodeproject.org/annotations/ENCSR281PSW/) | `ENCSR000EOT` | `0.654` | No | `5.45 -> 5.45` (0%) | `0.9912 -> 0.9912` | `96.7%` |
| K562 PRO-cap (counts) | — (local BPNet) | `ENCSR220XSM` | `1.147` | No | `3.24 -> 3.24` (0%) | `0.9987 -> 0.9987` | `98.3%` |
| K562 PRO-cap (profile) | — (local BPNet) | `ENCSR220XSM` | `0.284` | No | `2.68 -> 2.68` (0%) | `0.9927 -> 0.9927` | `94.1%` |

---

## 5. Forward–Backward Posterior Filtering (`--min-posterior` vs `--min-occupancy`)

Comparing `P(hit)` (`posterior_prob`) vs `P(any)` (`motif_occupancy`) thresholds under current defaults (`projected`, `gaussian_bayes`, `two_state`, `q85`, `floor_frac=0.25`):

- **90–99%** of raw Viterbi calls already have `P(hit) >= 0.50` (and **98.5–99.5%** have `P(any) >= 0.50`), with exact seqlet medians at `1.000` across all 5 datasets.
- At matched hit counts (~80–85% kept), **`--min-occupancy` preserves +1.2–2.5% higher exact and any-motif seqlet recall** and higher projected $R^2$ on paralog-rich assays (keeping genuine strong sites with paralog/shift competition), while **`--min-posterior`** maximizes single-motif identity purity and shuffled-null FPR reduction:

| Dataset (ENCODE ID) | Filter | Hits/pk (kept) | Null/kb | Seqlet rec | Any rec | R² (proj) | CWM cos | Metaplot pk (cos) |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| K562 PRO-cap count (`ENCSR220XSM`, 10k) | raw | `3.65` (100%) | `0.726` | `96.1%` | `98.4%` | `0.614` | `0.9986` | `22.4` (`0.906`) |
| | `P(hit) >= 0.50` | `3.49` (95.7%) | `0.660` | `95.7%` | `97.9%` | `0.610` | `0.9988` | `23.0` (`0.907`) |
| | `P(hit) >= 0.80` | `2.98` (81.7%) | `0.479` | `92.9%` | `94.7%` | `0.590` | `0.9989` | `25.5` (`0.912`) |
| | `P(any) >= 0.90` | `2.98` (81.6%) | `0.547` | `95.2%` | `97.2%` | `0.597` | `0.9989` | `22.7` (`0.910`) |
| K562 PRO-cap profile (`ENCSR220XSM`, 10k) | raw | `2.96` (100%) | `0.769` | `87.3%` | `94.2%` | `0.464` | `0.9933` | `35.4` (`0.762`) |
| | `P(hit) >= 0.50` | `2.73` (92.2%) | `0.679` | `86.6%` | `93.0%` | `0.459` | `0.9934` | `34.7` (`0.767`) |
| | `P(hit) >= 0.70` | `2.39` (80.8%) | `0.532` | `83.9%` | `89.4%` | `0.445` | `0.9935` | `35.9` (`0.773`) |
| | `P(any) >= 0.90` | `2.38` (80.3%) | `0.540` | `85.1%` | `91.3%` | `0.451` | `0.9934` | `30.6` (`0.811`) |
| K562 CTCF counts (`ENCSR263BFL`) | raw | `1.71` (100%) | `0.647` | `87.6%` | `94.7%` | `0.756` | `0.9943` | `138.6` (`0.920`) |
| | `P(hit) >= 0.50` | `1.66` (97.0%) | `0.612` | `87.0%` | `94.1%` | `0.755` | `0.9944` | `142.1` (`0.922`) |
| | `P(hit) >= 0.90` | `1.43` (83.5%) | `0.427` | `84.3%` | `90.8%` | `0.752` | `0.9953` | `135.9` (`0.924`) |
| | `P(any) >= 0.90` | `1.52` (88.6%) | `0.554` | `85.8%` | `92.8%` | `0.754` | `0.9945` | `142.3` (`0.923`) |
| K562 GATA1 counts (`ENCSR411PLH`) | raw | `3.50` (100%) | `1.185` | `82.0%` | `97.0%` | `0.847` | `0.9978` | `89.5` (`0.945`) |
| | `P(hit) >= 0.50` | `3.46` (98.7%) | `1.147` | `81.9%` | `96.8%` | `0.846` | `0.9981` | `93.0` (`0.944`) |
| | `P(hit) >= 0.80` | `3.13` (89.5%) | `0.969` | `79.9%` | `93.3%` | `0.829` | `0.9989` | `90.1` (`0.945`) |
| | `P(any) >= 0.90` | `3.14` (89.6%) | `1.035` | `81.7%` | `95.1%` | `0.836` | `0.9988` | `96.9` (`0.942`) |
| K562 ATAC counts (`ENCSR893SUD`, 20k) | raw | `1.65` (100%) | `0.480` | `92.6%` | `98.3%` | `0.562` | `0.9930` | `132.8` (`0.969`) |
| | `P(hit) >= 0.50` | `1.50` (90.4%) | `0.405` | `92.1%` | `97.3%` | `0.554` | `0.9953` | `146.2` (`0.969`) |
| | `P(hit) >= 0.70` | `1.29` (78.0%) | `0.319` | `89.8%` | `94.2%` | `0.539` | `0.9969` | `146.6` (`0.984`) |
| | `P(any) >= 0.90` | `1.25` (75.7%) | `0.349` | `91.6%` | `96.6%` | `0.545` | `0.9966` | `142.0` (`0.980`) |

---

## 6. Optimized Decoding Throughput & Peak RSS (`1,000 bp` Windows, 8 CPUs)

Measured on 8 CPUs (`projected` + `gaussian_bayes` + `two_state`) with compact 2-D scalar `AttributionBatch`, `float32` Stage-0 + exact PWM-before-CDF pruning, sparsity-guarded DP/FB, and two-pass active-halo Forward–Backward:

| Dataset (ENCODE ID) | Peaks | States (K) | Decode — Viterbi | Decode — `+Posteriors` | Exact-vs-Pruned Max ΔP | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| K562 PRO-cap count (`ENCSR220XSM`) | 56,129 | 44 | **3.44s** (`16,317 seq/s`) | **14.97s** | `1.77e-6` | **0.9 GiB** |
| K562 PRO-cap profile (`ENCSR220XSM`) | 56,129 | 76 | **4.19s** (`13,396 seq/s`) | **13.24s** | `2.97e-6` | **0.9 GiB** |
| K562 CTCF counts (`ENCSR263BFL`) | 45,913 | 6 | **0.57s** (`80,549 seq/s`) | **2.00s** | `2.79e-6` | **0.8 GiB** |
| K562 ATAC counts (`ENCSR893SUD`, 25k) | 25,000 | 120 | **1.49s** (`16,779 seq/s`) | **7.44s** | `1.66e-5` | **~1.1 GiB** |

Full-dataset `hmmmph report` (QC evaluation + empirical Hit CWMs + `figwig` BigWig metaplots + vector SVG HTML + companion TSVs, 8 CPUs):
- **K562 PRO-cap (`56,129` peaks):** `17–24s`, `1.4 GiB` peak RSS (`2.5 MB` count / `7.1 MB` profile HTML).
- **K562 ATAC-seq (`ENCSR893SUD`, all `269,718` peaks):** `37–43s` report (`5.3–7.1 MB` HTML).
- **K562 DNase-seq (`ENCSR281PSW`, all `210,783` peaks):** `80–87s` report (`3.6–7.7 MB` HTML).

### Out-of-Core Streaming Annotation (`--stream-batch-size`, End-to-End CLI on 8 CPUs)

Measured on full-dataset end-to-end `hmmmph annotate` (warm OS page cache, same-node A/B on 269,718-peak ATAC; I/O + exact calibration + decoding + TSV write):

| Dataset (ENCODE ID) | Input / Mode | Setting | Wall Time | Peak RSS | Parity vs. Full |
| --- | --- | --- | ---: | ---: | :---: |
| K562 ATAC-seq counts ([`ENCSR893SUD`](https://www.encodeproject.org/annotations/ENCSR893SUD/) / `ENCSR868FGK`, 269,718 peaks) | BigWig + FASTA (`projected`) | **`--stream-batch-size 0` (default)** | **`45.05s`** | `3,174.8 MiB` | ref (`720,805` hits) |
| | | `--stream-batch-size 65536` | `58.59s` | `1,121.7 MiB` (2.83× lower) | **byte-identical** (`1.0000`) |
| | | `--stream-batch-size 32768` | `57.70s` | `779.0 MiB` (4.08× lower) | **byte-identical** (`1.0000`) |
| | | **`--stream-batch-size 16384`** | `57.37s` | **`614.2 MiB`** (**5.17× lower**) | **byte-identical** (`1.0000`) |
| K562 PRO-cap count (`ENCSR220XSM`, 56,129 peaks) | `.npz` (`hybrid`) | **`--stream-batch-size 0` (default)** | **`22.33s`** | `1,422.1 MiB` | ref (`361,964` hits) |
| | | `--stream-batch-size 16384` | `27.31s` | **`939.4 MiB`** (1.51× lower) | **byte-identical** (`1.0000`) |
| K562 PRO-cap count (`ENCSR220XSM`, 56,129 peaks) | `.npz` (`projected`) | **`--stream-batch-size 0` (default)** | **`14.48s`** | `856.8 MiB` | ref (`251,405` hits) |
| | | `--stream-batch-size 16384` | `22.93s` | **`700.4 MiB`** | **byte-identical** (`1.0000`) |

Compared to the pre-optimization `ProcessPoolExecutor` + Matplotlib-logo baseline (`58s`/`138s` annotate, `71s`/`107s` report, `~4.3 GiB` RSS, `32 MB` profile HTML), decoding is **>15× faster** with **~4.5–5× lower peak RAM** and **~4.5× smaller HTML output**.

---

## 7. Biologically-Driven Orthogonal Benchmarks vs. Fi-NeMo

To evaluate motif calls against independent experimental biology rather than model attributions alone, we benchmarked default `hmmmph annotate --posteriors --deduplicate exact` against exact-coordinate-deduplicated Fi-NeMo (`λ = 0.7`) across two orthogonal validation suites (reproducible via `scripts/download_encode_k562_chipseq.py`, `scripts/benchmark_orthogonal_chipseq.py`, `scripts/benchmark_core_promoter_grammar.py`, and `notebooks/orthogonal_benchmarks_vs_finemo.ipynb`).

### 7.1 Orthogonal K562 TF ChIP-seq Binding (`ATAC`, `DNase`, `PRO-cap` → 12 ENCODE TF ChIP-seq Tracks)

Motif calls for general TFs from K562 ATAC-seq ([`ENCSR893SUD`](https://www.encodeproject.org/annotations/ENCSR893SUD/) / `ENCSR868FGK`), K562 DNase-seq ([`ENCSR281PSW`](https://www.encodeproject.org/annotations/ENCSR281PSW/) / `ENCSR000EOT`), and K562 PRO-cap count (`ENCSR220XSM`) — plus core promoter TFs (`TBP`, `YY1`) on K562 PRO-cap profile (`ENCSR220XSM`) — were evaluated against 12 released GRCh38 ENCODE K562 TF ChIP-seq experiments (IDR narrowPeak BEDs, ±50 bp overlap, and fold-change-over-control BigWigs, ±250 bp metaplots) plus 1-bp stranded 5'-cut ChIP-seq footprints for CTCF ([`ENCSR263BFL`](https://www.encodeproject.org/annotations/ENCSR263BFL/) / `ENCSR000DWE`) and GATA1 ([`ENCSR411PLH`](https://www.encodeproject.org/annotations/ENCSR411PLH/) / `ENCSR000EFT`).

**Pinned GRCh38 ENCODE K562 TF ChIP-seq ground-truth accessions:**

| TF | ENCODE Experiment | IDR Peaks (`ENCFF`) | Fold-Change Signal (`ENCFF`) |
| --- | --- | --- | --- |
| `CREB1` | [`ENCSR000BSO`](https://www.encodeproject.org/experiments/ENCSR000BSO/) | `ENCFF193LLN` | `ENCFF517YHP` |
| `CTCF` | [`ENCSR000EGM`](https://www.encodeproject.org/experiments/ENCSR000EGM/) | `ENCFF660GHM` | `ENCFF682MFJ` |
| `ELF1` | [`ENCSR744CXJ`](https://www.encodeproject.org/experiments/ENCSR744CXJ/) | `ENCFF763MXW` | `ENCFF865RUS` |
| `GABPA` | [`ENCSR290MUH`](https://www.encodeproject.org/experiments/ENCSR290MUH/) | `ENCFF173GUD` | `ENCFF624HFG` |
| `GATA1` | [`ENCSR000EFT`](https://www.encodeproject.org/experiments/ENCSR000EFT/) | `ENCFF657CTC` | `ENCFF932GTA` |
| `JUN` | [`ENCSR946WBN`](https://www.encodeproject.org/experiments/ENCSR946WBN/) | `ENCFF865UPM` | `ENCFF612EKJ` |
| `NFYA` | [`ENCSR163VTS`](https://www.encodeproject.org/experiments/ENCSR163VTS/) | `ENCFF786CRW` | `ENCFF300EJP` |
| `NRF1` | [`ENCSR494TDU`](https://www.encodeproject.org/experiments/ENCSR494TDU/) | `ENCFF762CYI` | `ENCFF458LDQ` |
| `SP1` | [`ENCSR991ELG`](https://www.encodeproject.org/experiments/ENCSR991ELG/) | `ENCFF553GPK` | `ENCFF949TXJ` |
| `TBP` | [`ENCSR000EHA`](https://www.encodeproject.org/experiments/ENCSR000EHA/) | `ENCFF609UTS` | `ENCFF727KHF` |
| `YY1` | [`ENCSR000BMH`](https://www.encodeproject.org/experiments/ENCSR000BMH/) | `ENCFF398UQZ` | `ENCFF914XSS` |
| `ZNF143` | [`ENCSR427WZJ`](https://www.encodeproject.org/experiments/ENCSR427WZJ/) | `ENCFF596HNP` | `ENCFF594FWL` |

**Cross-assay aggregate summary (`33` general-TF pairs across count/accessibility models + `2` core-promoter TFs on PRO-cap profile):**

| Assay (ENCODE ID) | TFs | Mean ChIP Precision (`hmmmph` / `P≥0.5` vs. Fi-NeMo all) | Matched Top-N Precision (`hmmmph` vs. Fi-NeMo `coef` / `corr`) | Mean AUPRC (`hmmmph` `α` / `P(hit)` vs. Fi-NeMo `coef` / `corr`) | Mean ChIP FC Enrich. (`hmmmph` vs. Fi-NeMo) | Exclusive FC Enrich. (`h_only` vs. `f_only`) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: |
| K562 ATAC counts (`ENCSR893SUD`) | 11 | **`0.470`** / **`0.490`** vs. `0.345` (**11/11**) | **`0.470`** vs. `0.462` / `0.492` | **`0.621`** / `0.603` vs. `0.473` / `0.492` (**11/11**) | **`4.19×`** vs. `3.41×` | **`2.65×`** vs. `2.04×` |
| K562 DNase counts (`ENCSR281PSW`) | 11 | **`0.424`** / **`0.436`** vs. `0.298` (**10/11**) | **`0.424`** vs. `0.413` / `0.434` | **`0.602`** / `0.560` vs. `0.430` / `0.454` (**10/11**) | **`3.87×`** vs. `3.19×` | **`2.62×`** vs. `1.73×` |
| K562 PRO-cap count (`ENCSR220XSM`) | 11 | **`0.539`** / **`0.544`** vs. `0.363` (**11/11**) | **`0.539`** vs. `0.514` / `0.513` (**11/11**) | **`0.617`** / `0.604` vs. `0.501` / `0.504` (**10/11** `α`, **11/11** `P`) | **`3.46×`** vs. `2.20×` | **`2.61×`** vs. `1.52×` |
| K562 PRO-cap profile (`ENCSR220XSM`, core TFs: `TBP`, `YY1`) | 2 | **`0.451`** / **`0.467`** vs. `0.182` (**2/2**) | `0.451` vs. `0.515` / `0.448` | `0.510` / **`0.570`** vs. `0.364` / `0.365` (**2/2**) | **`3.67×`** vs. `1.58×` | **`1.41×`** vs. `1.21×` |

- Across the 33 general-TF `(assay, TF)` pairs (`ATAC`, `DNase`, `PRO-cap count`), `hmmmph` achieves higher all-calls ChIP-seq precision on **32/33** pairs, higher hit-level AUPRC on **31/33** (`α`) and **29/33** (`posterior_prob`) pairs, and higher exclusive-hit ChIP FC enrichment (`h_only` vs. `f_only`) across **all 4 assay groups** (including core-promoter `TBP`/`YY1` on PRO-cap profile).
- On K562 PRO-cap count, `hmmmph` outperforms Fi-NeMo on **11/11 TFs even at matched top-N** (ranked by either `hit_coefficient` or `hit_correlation`).
- On 1-bp stranded 5'-cut ChIP-seq footprints (`CTCF` `ENCSR263BFL`, `GATA1` `ENCSR411PLH`), `hmmmph`-only calls retain crisp footprint enrichment across assays (`1.5–2.0×`), exceeding Fi-NeMo-only calls on GATA1 across all 3 count/accessibility assays (`1.5–2.0×` vs. `1.3–1.4×`).

### 7.2 Core Promoter Positional & Spacing Grammar (`K562 PRO-cap ENCSR220XSM`)

Evaluated on **PRO-cap profile** for core promoter elements (`TATA`, `CA_Inr`, `TA_Inr`, `YY1`) and **PRO-cap count** for positioned promoter-proximal TFs (`SP1`, `ETS`, `NFY`, `NRF1`, `CREB`, `YY1`) against experimental 1-bp stranded PRO-cap 5'-end TSS BigWigs (`ENCSR220XSM_K562_{pl,mn}.bigWig`) and independent **GENCODE v49** annotated protein-coding/lncRNA TSSs (`336,011` unique TSSs):

| Head / Motif | Canonical Window | `hmmmph` Hits | Fi-NeMo `unique` Hits | PRO-cap Canon. (`hmmmph` vs. Fi-NeMo `uniq`/`filt`) | GENCODE v49 Canon. (`hmmmph` vs. Fi-NeMo `uniq`/`filt`) | Metaplot Peak/Flank (`hmmmph` vs. Fi-NeMo) | Excl. Peak/Flank (`h_only` vs. `f_only`) | Self-Frag `≤5 bp` (`hmmmph` vs. Fi-NeMo) |
| --- | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| Profile / `TATA` | `[-36,-24]` | `4,327` | `365,811` | **`25.3%`** vs. `3.2%` / `4.3%` | **`40.2%`** vs. `8.0%` / `8.9%` | **`284.3×`** vs. `10.1×` | **`53.3×`** vs. `1.8×` | **`19.7%`** vs. `54.7%` |
| Profile / `CA_Inr` | `[-3,+3]` | `20,638` | `293,252` | **`45.1%`** vs. `13.6%` / `14.5%` | **`50.9%`** vs. `21.3%` / `21.8%` | **`269.3×`** vs. `41.2×` | **`27.2×`** vs. `14.9×` | **`18.4%`** vs. `23.9%` |
| Profile / `TA_Inr` | `[-3,+3]` | `2,396` | `170,548` | **`21.2%`** vs. `4.4%` / `4.6%` | **`40.8%`** vs. `13.6%` / `13.8%` | **`185.5×`** vs. `15.9×` | **`42.2×`** vs. `10.9×` | **`15.6%`** vs. `23.4%` |
| Profile / `YY1` | `[-4,+10]` | `2,509` | `17,412` | **`20.2%`** vs. `8.5%` / `8.5%` | **`45.1%`** vs. `26.4%` / `26.4%` | **`116.5×`** vs. `32.6×` | **`59.2×`** vs. `6.6×` | **`2.0%`** vs. `3.1%` |
| Count / `SP1` | `[-115,-20]` | `64,969` | `187,732` | **`56.1%`** vs. `41.4%` (`@N=53.2%`) | **`47.5%`** vs. `39.4%` | **`4.7×`** vs. `3.2×` | **`10.9×`** vs. `2.2×` | **`8.1%`** vs. `25.2%` |
| Count / `ETS` | `[-50,-5]` | `42,161` | `187,001` | **`22.7%`** vs. `14.8%` (`@N=21.9%`) | **`30.0%`** vs. `21.2%` | **`6.6×`** vs. `4.0×` | **`7.2×`** vs. `2.8×` | **`4.0%`** vs. `14.3%` |
| Count / `NFY` | `[-115,-40]` | `12,541` | `40,571` | **`55.1%`** vs. `34.0%` (`@N=52.4%`) | **`48.3%`** vs. `33.5%` | **`4.9×`** vs. `4.0×` | **`18.6×`** vs. `6.9×` | **`0.9%`** vs. `4.5%` |
| Count / `NRF1` | `[-100,-10]` | `8,139` | `43,525` | **`57.5%`** vs. `36.2%` (`@N=54.6%`) | **`49.5%`** vs. `38.2%` | **`4.0×`** vs. `2.5×` | **`23.2×`** vs. `2.3×` | **`5.4%`** vs. `23.8%` |
| Count / `CREB` | `[-100,-20]` | `9,674` | `43,503` | **`50.8%`** vs. `31.5%` (`@N=47.3%`) | **`42.1%`** vs. `32.9%` | **`5.1×`** vs. `3.3×` | **`7.8×`** vs. `3.2×` | **`6.2%`** vs. `14.5%` |
| Count / `YY1` | `[-4,+10]` | `3,039` | `17,689` | **`16.7%`** vs. `9.3%` (`@N=17.0%`) | **`35.9%`** vs. `21.6%` | **`45.7×`** vs. `12.9×` | **`28.7×`** vs. `5.0×` | **`0.3%`** vs. `1.8%` |

- **`TATA → Inr` canonical spacing (`25–35 bp` among same-strand pairs `≤ 80 bp`):**
  - `TATA → CA_Inr`: **`34.6%`** (`645 / 1,864`, sharp `28 bp` peak) for `hmmmph` vs. **`18.3%`** (`15,339 / 84,041`) for Fi-NeMo `unique` and **`19.9%`** (`11,115 / 55,840`) for Fi-NeMo `filtered`.
  - `TATA → TA_Inr`: **`21.8%`** (`127 / 582`, sharp `28 bp` peak) for `hmmmph` vs. **`15.5%`** (`20,866 / 134,518`, flat distribution) for Fi-NeMo `unique` and **`15.7%`** (`9,645 / 61,329`) for Fi-NeMo `filtered`.
  - Combined `TATA → Inr` (`CA + TA`): **`31.6%`** (`772 / 2,446`) vs. **`16.6%`** (`unique`) and **`17.7%`** (`filtered`).
- **Posterior filtering (`P(hit) ≥ 0.5`)** further sharpens TATA positioning (`25.3% → 27.5%` PRO-cap canonical, `284.3× → 324.5×` metaplot peak/flank, `40.2% → 42.0%` GENCODE canonical).
- On the PRO-cap **count head**, `hmmmph` beats Fi-NeMo on **5/6 motifs even at matched top-N** (`SP1`, `ETS`, `NFY`, `NRF1`, `CREB`; tied on `YY1` `16.7%` vs. `17.0%`).

---

## 8. `v0.2.0` vs. `v0.1.0` Accuracy & MEA Posterior Decoding Benchmarks

Direct head-to-head comparison of `v0.1.0 default` (`--seq-weight 0.25 --alpha-prior seqlet`) vs. `v0.2.0 default` (`--seq-weight 0.4 --alpha-prior half_normal`, Viterbi) and the `v0.2.0` Forward–Backward MEA posterior decoding modes (`seg_0.5` = `--decode-mode posterior --posterior-mode segment --posterior-threshold 0.5`, `occ_0.4` = `--decode-mode posterior --posterior-mode occupancy --posterior-threshold 0.4`), evaluated on 4 CPUs with `0.000/kb` zero-attribution FPR across every row. Orthogonal ChIP-seq metrics average across 11 independent ENCODE K562 TF ChIP-seq IDR peak sets (`GATA1, CTCF, SP1, JUN, ELF1, GABPA, NFYA, NRF1, CREB1, ZNF143, YY1`).

### K562 ATAC-seq counts (`ENCSR893SUD`, `10,000` peaks × `1,000 bp`, `120` states)

| Config | Time (4 CPU) | Hits/pk | SeqRec | AnyRec | $R^2_\text{proj}$ | CWM cos | Shuf/kb | ChIP Prec | ChIP Rec | ChIP F1 | AUPRC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.1.0 default` | `2.94s` | 2.74 | 92.6% | 99.7% | 0.565 | 0.9939 | 1.616 | 46.1% | 40.1% | 33.8% | 0.621 |
| **`v0.2.0 default`** | `4.37s` | 3.12 | **93.0%** | 99.8% | 0.571 | 0.9935 | 1.706 | 44.5% | 41.9% | 33.9% | 0.608 |
| **`v0.2.0 + seg_0.5`** | `17.72s` | 2.91 | 92.6% | 99.1% | 0.565 | **0.9950** | **1.520** | **46.5%** | 40.8% | 33.7% | **0.622** |
| **`v0.2.0 + occ_0.4`** | `24.35s` | 3.27 | 92.8% | **99.9%** | 0.574 | 0.9930 | 1.806 | 43.8% | **42.9%** | 34.1% | 0.601 |
| `v0.2.0 + exp=0.5 + occ_0.4` | `26.41s` | 3.27 | 91.8% | **99.9%** | **0.575** | 0.9918 | 1.806 | 43.5% | 42.3% | **34.4%** | 0.602 |

### K562 PRO-cap count (`ENCSR220XSM`, `5,000` peaks × `1,000 bp`, `44` states)

| Config | Time (4 CPU) | Hits/pk | SeqRec | AnyRec | $R^2_\text{proj}$ | CWM cos | Shuf/kb | ChIP Prec | ChIP Rec | ChIP F1 | AUPRC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.1.0 default` | `1.20s` | 4.46 | 96.6% | 99.8% | 0.604 | 0.9986 | 2.766 | **55.6%** | 43.2% | 38.1% | **0.639** |
| **`v0.2.0 default`** | `1.79s` | 5.09 | **96.8%** | 99.9% | 0.613 | 0.9986 | 2.966 | 54.1% | 45.2% | 38.7% | 0.631 |
| **`v0.2.0 + seg_0.5`** | `8.08s` | 4.91 | 96.5% | 99.5% | 0.610 | **0.9987** | **2.730** | 54.9% | 44.6% | 38.3% | 0.634 |
| **`v0.2.0 + occ_0.4`** | `10.25s` | 5.20 | **96.8%** | **100.0%** | **0.615** | 0.9985 | 3.108 | 53.8% | **45.6%** | 38.8% | 0.628 |
| `v0.2.0 + exp=0.5 + occ_0.4` | `10.24s` | 5.07 | 96.6% | **100.0%** | 0.614 | 0.9983 | 3.074 | 53.2% | 45.4% | **39.0%** | 0.627 |

### K562 CTCF ChIP-seq counts (`ENCSR263BFL`, `10,000` peaks × `1,000 bp`, `6` states)

| Config | Time (4 CPU) | Hits/pk | SeqRec | AnyRec | $R^2_\text{proj}$ | CWM cos | Shuf/kb |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.1.0 default` | `0.48s` | 1.42 | 86.7% | 94.0% | 0.724 | 0.9938 | 1.050 |
| **`v0.2.0 default`** | `0.63s` | 1.48 | 88.4% | 95.5% | 0.724 | **0.9943** | 1.068 |
| **`v0.2.0 + seg_0.5`** | `2.01s` | 1.46 | 88.0% | 95.1% | 0.724 | **0.9943** | **1.028** |
| **`v0.2.0 + occ_0.4`** | `2.01s` | 1.52 | **89.0%** | **96.1%** | 0.724 | 0.9942 | 1.086 |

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

To reproduce the orthogonal K562 TF ChIP-seq and core promoter positional/spacing benchmarks (Section 7):

```bash
# 1. Download pinned GRCh38 ENCODE K562 TF ChIP-seq IDR peaks + fold-change BigWigs
uv run python scripts/download_encode_k562_chipseq.py \
  --output-dir $BENCH_DIR/chipseq_k562

# 2. Orthogonal TF ChIP-seq & 1-bp stranded 5'-cut footprint benchmark
PYTHONPATH=. uv run python scripts/benchmark_orthogonal_chipseq.py \
  --chip-manifest $BENCH_DIR/chipseq_k562/manifest.tsv \
  --hmmmph-dir $BENCH_DIR/hmmmph_hits \
  --output-dir $BENCH_DIR/results_chipseq \
  --workers 8

# 3. Core promoter positional & spacing grammar benchmark (K562 PRO-cap + GENCODE v49)
PYTHONPATH=. uv run python scripts/benchmark_core_promoter_grammar.py \
  --hmmmph-dir $BENCH_DIR/hmmmph_hits \
  --output-dir $BENCH_DIR/results_promoter \
  --workers 8
```

Visualize all figures interactively in [`notebooks/orthogonal_benchmarks_vs_finemo.ipynb`](../notebooks/orthogonal_benchmarks_vs_finemo.ipynb).
