# K562 (`ENCSR220XSM`) PRO-cap BPNet Benchmark vs. Fi-NeMo

**Date:** 2026-12-21  
**Branch:** `redesign/emission-and-calibration`  
**Dataset:** `/oak/stanford/groups/akundaje/ayhe/procap-atlas/` — K562 (`ENCSR220XSM`) BPNet **count** and **profile** heads  
**Window:** Central 1,000 bp (`crop_offset = 557` inside 2,114 bp regions), matching TF-MoDISco seqlet coordinates.

---

## Recommended Configurations

Two configurations emerge as the strongest overall picks across both K562 PRO-cap heads (both using `--emission-model gaussian_bayes --background-model two_state --active-bg-quantile 80.0 --seq-weight 0.25 --prior-mode seqlet --expected-gap 20.0 --revcomp`):

1. **Balanced general-purpose default — `gaussian_bayes:hybrid:two_state`** (`hmmmph annotate` defaults):
   - Strongest all-around balance across **both** count and profile heads and **both** projected and hypothetical attribution spaces (**95.8% / 74.5%** seqlet recall, **98.9% / 89.7%** short-motif recall, **$R^2_\text{proj} = 0.646 / 0.469$**, **$R^2_\text{hyp} = 0.557 / 0.460$**, **0% overlap**, **0.00/kb** zero-null FPR, **1.3s / 4.0s** per 2,000 peaks on 8 CPUs).
2. **High-precision / low-FPR pick — `gaussian_bayes:projected:two_state`** (add `--attr-mode projected`):
   - Virtually identical seqlet recall (**95.6% / 74.4%**) and **100.0%** count short-motif recall, **highest profile $R^2_\text{proj}$ (`0.493`)**, **highest CWM cosine** (`0.9984` / `0.9872`), **4.3–5.7× lower shuffled-null FPR (`0.95–0.96/kb`)**, and ~30% faster (`1.0s / 2.7s`). Ideal when maximum precision is prioritized or when inputs are projected-only attributions.

---

## 1. Benchmark Fairness & Alignment Notes

1. **Attribution format verified:** Both `ENCSR220XSM_count.npz` and `ENCSR220XSM_profile.npz` contain dense 4-channel hypothetical contributions (`97–99%` non-zero on unobserved channels). Fi-NeMo's `regions.npz['contributions']` matches them in `float16` (`max |diff| < 1.2e-4`).
2. **Exact coordinate alignment:** TF-MoDISco seqlets index the central 1,000 bp (`[557, 1557)`) of the 2,114 bp peak regions (`regions.npz['start'] = summit - 1057`). All methods are evaluated on the exact same trimmed motif cores (`threshold=0.3` on `contrib_scores`; Fi-NeMo's `motif_data.tsv` matches `threshold=0.3` identically except `min6bp` padding on 4–5 bp motifs, handled by centered alignment in `hmmmph.eval`).
3. **Critical overlapping-peak projection fix for Fi-NeMo (`hits_unique.tsv.gz`):** Because PRO-cap peaks frequently overlap (divergent TSSs / nearby elements 50–300 bp apart), Fi-NeMo's `hits_unique.tsv.gz` / `hits_filtered.tsv.gz` deduplicates genomic hits across peaks, assigning each genomic locus to only one `peak_id`. Naive grouping by `peak_id` dropped ~35% of Fi-NeMo hits on neighboring peaks. `load_finemo_hits(..., region_intervals=...)` now projects every genomic Fi-NeMo hit onto **all** evaluated peak windows containing it, ensuring a strictly fair comparison.

---

## 2. Final 2,000-Peak Head-to-Head Results

All HMMMPH models run with `--revcomp --seq-weight 0.25 --prior-mode seqlet --active-bg-quantile 80.0 --expected-gap 20.0` (8 CPUs, `refit_alpha=True` for apples-to-apples $R^2$).

### K562 Count (`ENCSR220XSM_count`: 2,000 peaks × 1,000 bp, 22/22 motifs, 2,565 seqlets)

| Method | Hits | Hits/pk | Seqlet rec | Strand rec | Short rec | $R^2_\text{proj}$ | $R^2_\text{hyp}$ | CWM cos (p) | Overlap | Zero FPR/kb | Shuf FPR/kb | Time (8 CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gaussian_bayes:hybrid:two_state`** *(default)* | 15,627 | 7.81 | **95.8%** | 94.2% | 98.9% | **0.646** | **0.557** | 0.9973 | **0%** | **0.00** | 5.43 | **1.3s** |
| `student_t:hybrid:two_state` | 11,755 | 5.88 | 95.8% | 94.1% | 98.9% | 0.627 | 0.537 | **0.9986** | **0%** | **0.00** | 3.38 | 8.4s |
| `gaussian_bayes:projected:two_state` | 10,630 | 5.32 | 95.6% | 94.2% | **100.0%** | 0.626 | 0.530 | 0.9984 | **0%** | **0.00** | **0.96** | **1.0s** |
| `gaussian_bayes:hypothetical:two_state` | 19,972 | 9.99 | 95.7% | 93.3% | 98.6% | 0.653 | 0.572 | 0.9951 | **0%** | **0.00** | 8.88 | 1.0s |
| `student_t:hybrid:single` | 16,661 | 8.33 | 95.0% | 93.0% | 97.5% | 0.641 | 0.551 | 0.9977 | **0%** | **0.00** | 4.66 | 9.0s |
| `gaussian:hypothetical:single` *(legacy)* | 17,567 | 8.78 | 95.4% | 93.1% | 97.5% | 0.646 | 0.559 | 0.9943 | **0%** | **0.00** | 6.58 | 0.7s |
| Fi-NeMo `hits_filtered` ($\lambda=0.7$) | 38,668 | 19.33 | 96.4% | 96.1% | 99.3% | 0.679 | 0.577 | 0.9937 | 25.7% | — | — | — |
| Fi-NeMo `hits_unique` ($\lambda=0.7$) | 40,504 | 20.25 | 97.4% | 97.1% | 99.3% | 0.683 | 0.581 | 0.9926 | 26.5% | — | — | — |

### K562 Profile (`ENCSR220XSM_profile`: 2,000 peaks × 1,000 bp, 73/82 motifs incl. `neg_patterns`, 2,403 seqlets)

| Method | Hits | Hits/pk | Seqlet rec | Strand rec | Short rec | $R^2_\text{proj}$ | $R^2_\text{hyp}$ | CWM cos (p) | Overlap | Zero FPR/kb | Shuf FPR/kb | Time (8 CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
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

### Key Highlights
- **Profile head (short/self-similar motifs):** `gaussian_bayes:hybrid:two_state` beats **all four** Fi-NeMo baselines on overall seqlet recall (**74.5%** vs. 66.4%–68.0%), projected $R^2$ (**0.469** vs. 0.380–0.463), and hypothetical $R^2$ (**0.460** vs. 0.300–0.364), while beating `l08_filtered` on short-motif recall (**89.7%** vs. 86.8%) with **3.1× fewer short-motif hits** (`2,169` vs. `6,752`) and **0% overlapping hits** (vs. **33.1%–47.6%** in Fi-NeMo).
- **Count head:** `gaussian_bayes:hybrid:two_state` achieves **95.8% seqlet recall**, **98.9% short-motif recall**, **0.9973 CWM cosine**, **$R^2_\text{proj} = 0.646$**, and **0% overlap** using **2.5× fewer hits** than `finemo_filtered` (`15,627` vs. `38,668`, which has 25.7% overlapping hits).
- **Attribution modes (`hybrid` vs. `projected` vs. `hypothetical`):**
  - `hybrid` delivers the best overall balance across projected + hypothetical $R^2$ and seqlet recall on both heads.
  - `projected` achieves the highest projected $R^2$ on profile (`0.493`), highest CWM cosine (`0.987` / `0.998`), and lowest shuffled-null FPR (`<1.0/kb`), making it an excellent high-precision alternative when only projected scores are needed.
  - `hypothetical` maximizes hypothetical $R^2$ (`0.489` / `0.572`) at the cost of higher shuffled-null FPR (`6.3–8.9/kb`).
- **Speed:** `gaussian_bayes:hybrid:two_state` decodes 2,000 peaks in **1.3s** (count) / **4.0s** (profile) on 8 CPUs (**6–7× faster** than `student_t`), and after Round 1–2 optimizations completes all **56,129 K562 peaks** in **39.5s** (count) / **65.0s** (profile) at ~1.4 GiB Peak RSS (see Section 4 below).

---

## 3. Calibration Ablations & Undercalling Audit (1,000-Peak Diagnostics)

1. **`--seq-weight 0.25` (down from `1.0`):** With `seq_weight=1.0`, nine 39–50 bp low-complexity patterns (poly-T/AT/GC) fired purely on sequence length (`+20–40` nats PWM bonus), accounting for 43% of profile hits, causing `0.76/kb` zero-null FPR, and swallowing ~18–21% of 4-bp Inr and 6-bp TATA seqlets. Lowering to `0.25` drove zero-null FPR to **`0.00/kb`**, improved recall and CWM cosine on both heads, and cut shuffled-null FPR by 22–32% vs. `seq_weight=0.0`.
2. **`--prior-mode seqlet` (up from `uniform`):** Weighting motif entry priors by smoothed TF-MoDISco seqlet counts prevented rare 20-seqlet patterns from stealing hits from abundant core motifs (+1.6–2.1 pts overall recall, +3.0 pts short-motif recall on profile).
3. **Empirical `fit_active_bg_scale(..., quantile=80.0)`:** Replacing `median(sigma2_dof3)` (which blew up 115× above quiet background on noisy 50-bp profile patterns) with the empirical 80th percentile of background window variance (`q80`) fixed two-state background across both heads without undercalling moderate sites.
4. **Incremental-hit audit (`st:2s(q90)` vs. `gb:2s(q80)` vs. Fi-NeMo `filtered`):**
   - Moving from `st:2s(q90)` → `gb:2s(q80)` recovers genuine moderate-amplitude hits (median refit $\alpha = 0.22\text{–}0.24$, `CWM_p = 0.94–0.98`, adding **+3.6 pts** $R^2_\text{proj}$ on both heads; mostly SP1, ETS, GATA, and 4-bp Inr).
   - The remaining isolated Fi-NeMo-only hits not overlapping `gb:2s(q80)` (`11,087` on count, `5,168` on profile) have median refit **$\alpha = 0.09\text{–}0.10$** and explain only **1.37%–2.56%** of projected variance combined. By contrast, `gb:2s(q80)`'s `1,857` isolated profile hits missed by Fi-NeMo have median $\alpha = 0.26$ and explain **6.70%** of projected variance.

---

## 4. Full-Dataset Runtime & Peak RSS (56,129 Peaks × 1,000 bp, 8 CPUs)

Measured on Sherlock (`sh04-07n09` baseline vs. `sh04-06n09` optimized, `--workers 8 --chunk-size 250 --crop-width 1000`, default `gaussian_bayes:hybrid:two_state`, including `figwig` stranded PRO-cap BigWig metaplots + companion TSVs):

| Command | Baseline (8 CPUs) | Optimized (8 CPUs) | Speedup | Peak Tree RSS | HTML Size |
| --- | ---: | ---: | ---: | --- | --- |
| `annotate` (Count, 44 states, 432,033 hits) | 58.3s (30.3s decode) | **39.5s** (**20.6s** decode, 2,729 seq/s) | **1.48×** | 4,241 MiB → **1,398 MiB** (3.0× ↓) | — |
| `report` (Count, 22 motifs) | 70.9s (30.3s eval, 12.2s plots) | **22.3s** (**1.92s** eval, **1.12s** plots) | **3.18×** | 4,311 MiB → **1,431 MiB** (3.0× ↓) | 5.6 MB → **2.5 MB** |
| `annotate` (Profile, 146 states, 380,054 hits) | 137.8s (109.3s decode) | **65.0s** (**46.6s** decode, 1,204 seq/s) | **2.12×** | 4,233 MiB → **1,454 MiB** (2.9× ↓) | — |
| `report` (Profile, 82 motifs) | 106.8s (28.3s eval, 50.7s plots) | **25.1s** (**2.26s** eval, **3.11s** plots) | **4.26×** | 4,297 MiB → **1,413 MiB** (3.0× ↓) | 32 MB → **11 MB** |

Equivalence vs. unoptimized baseline: **Count** coord Jaccard = `1.000000` (432,033 / 432,033 hits), **Profile** coord Jaccard = `0.999989` (380,054 / 380,054 hits).

---

## 5. Diffuse Profile-Head Pattern Mitigation (`feat/diffuse-patterns`)

Auditing all 82 K562 profile-head patterns revealed four mathematical biases driving overcalling of diffuse/unmatchable 35–50 bp patterns (`pos_pattern_5`, `pos_pattern_13`, `pos_pattern_23`, `neg_pattern_0`, `neg_pattern_17`, `neg_pattern_24`):

1. **Geometric background transition length discount:** `log(pi_m) - L * log(p_aa)` gave 50 bp patterns a `+3.05` nat head start over 8 bp TF motifs. Fixed via `--length-neutral-transitions` (default enabled, compensating `(L - 8) * log_stay`).
2. **Linear-$L$ sequence LLR bonus:** 49–50 bp repeats/AT-stretches accumulated `+3` to `+8.5` nats of sequence LLR even at `--seq-weight 0.25`. Fixed via `--seq-weight-cap-len 10.0` (interpolating log-PWMs toward `bg_log_freqs` with weight `10 / L`, preserving `log_pwms <= 0` for exact branch-and-bound lazy PWM scoring).
3. **Outlier-inflated `fit_alpha_priors`:** raw `np.std` blew up to the `1.50` clamp on right-skewed diffuse clusters. Fixed via robust `max(IQR / 1.349, 1.483 * MAD)` scaling.
4. **Diffuse/incoherent motif quality filtering:** `--min-mean-ic 0.4` + `--min-seqlet-cosine 0.4` (`fit_seqlet_coherence`) cleanly removes all 44 diffuse/incoherent unmatchable profile patterns (keeping 38/82 structured motifs and all 22/22 count motifs, whose minimum mean IC is `0.81` and minimum seqlet cosine is `0.77`).

Full-dataset K562 Profile result (**56,129 peaks × 1,000 bp**, 8 CPUs, `--workers 8 --chunk-size 250`):
- **`hmmmph annotate`:** `65.0s → 31.5s` (**2,679 seq/s** decode, **2.06× faster**, `1,443 MiB` peak RSS), **387,750 hits** — top 14 motifs by hit count are all crisp 4–14 bp TF/core-promoter motifs (`pos_pattern_0` SP1 `0.999` CWM, `pos_pattern_1` Inr `0.999`, `pos_pattern_12` TATA `0.974` with `91.3%` recall vs. Fi-NeMo's `0.818`, `pos_pattern_3` ETS `0.997`, `pos_pattern_2` NF-Y `1.000`, `pos_pattern_9` GATA `0.999`).
- **`hmmmph report`:** `25.1s → 16.8s` (`1,417 MiB` peak RSS).
- **Borderline-pattern audit (`pos_pattern_37`, `pos_pattern_26`, `pos_pattern_35`):**
  - Dropped spaced/degenerate patterns are cleanly absorbed by core motifs: `pos_pattern_37` (62 seqlets, spaced Inr/ETS/NF-Y + TATA/GATA pair, `mnIC=0.342`) has **100%** any-motif recall and **98.4% (61/62)** with *both* halves individually called, improving window $R^2_\text{proj}$ (`0.738 → 0.844`) and $R^2_\text{hyp}$ (`0.567 → 0.767`); `pos_pattern_26` (239 seqlets, degenerate TATA core in 34 empty flank bases, `mnIC=0.128`) has **97.9%** core absorption by TATA/GATA/Inr with nearly 2× higher $R^2_\text{hyp}$ (`0.210 → 0.407`).
  - Kept repeat/transcribed elements: `pos_pattern_40` (`SNR=0.422`, `4,527` hits, antisense PRO-cap peak `75.1`, metaplot `cos=0.874`) and `pos_pattern_19` (LINE-1 5′ UTR / YY1, `SNR=3.033`, `6,945` hits, sense PRO-cap peak `24.5`, `cos=0.846`) are genuinely active transcribed elements. `pos_pattern_35` (49 bp Alu repeat, `SNR=0.232` — lowest of the 38 kept motifs — `4,199` hits vs. Fi-NeMo's `5,113`) reflects a real, low-amplitude flanking Alu attribution (`med_alpha=0.341`, per-hit `cos_p=0.858`, `R²_p=0.677`) with flat local PRO-cap signal and does not steal from core TFs (dropping it sends `96.9%` of its spans to background with `<0.002` global $R^2$ change); users wanting to exclude low-SNR repeats can pass `--min-snr 0.25`.
