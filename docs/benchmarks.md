# Benchmarks

All accuracy, ablation, and runtime benchmarks below are evaluated on **100% of peaks** (no subsampling) across two pan-ENCODE cohorts:

- **ENCODE GRAMMAR (16 models, 5 Tier-1 cell lines, `2.31M` peaks, `285` orthogonal TF ChIP-seq pairs):** 10 ChromBPNet accessibility models (ATAC-seq & DNase-seq in K562, HepG2, GM12878, A549, MCF-7) and 6 BPNet TF ChIP-seq models (CTCF, GATA1, HNF4A, PAX5, FOXA1, NR3C1), validated against matched orthogonal ENCODE TF ChIP-seq IDR peaks and continuous signal BigWigs.
- **ENCODE PRO-cap (147 quality-passing datasets, 94 human biosamples, `17.25M` decoded windows):** both profile and count heads validated against each dataset's 1-bp stranded experimental PRO-cap 5'-end TSS BigWigs, GENCODE v49 TSS annotations, and orthogonal K562 TF ChIP-seq.

---

## Recommended Operating Points (`v0.4.0` `window_t`)

All operating points below use `--emission-model window_t --window-t-df 12 --alpha-prior half_normal --seqlet-exponent 0.5 --min-alpha 0.25 --seq-weight 0.25 --posteriors`, guarantee **`0%` overlapping hits** and **`0.000/kb` zero-attribution FPR**, and sit **strictly above Fi-NeMo's Precision–Recall Pareto frontier**:

| Operating Point | Flags | When to Use |
| --- | --- | --- |
| **Default — Balanced Sweet Spot** | *(default: `--active-bg-quantile 65 --expected-gap 10 --min-alpha 0.25 --seq-weight 0.25`)* | Best general-purpose balance across ATAC, DNase, ChIP-seq, and PRO-cap; beats Fi-NeMo (`λ = 0.7`) on **274/285 (96.1%)** precision, **271/285 (95.1%)** AUPRC, and **209/285 (73.3%)** F1 with **8.0× lower fragmentation**, and beats both `λ = 0.7` and `λ = 0.8` on ATAC-seq. |
| **Precision-First Alternative** | `--active-bg-quantile 75 --expected-gap 20` | Highest precision (`0.339` on ATAC ladder) and lowest fragmentation (`1.9%`, `8.5×` lower than Fi-NeMo `λ = 0.7`) while tying for best F1 (`0.262`). |
| **High-Recall Alternative** | `--active-bg-quantile 60 --expected-gap 5` | Highest recall among sparse `hmmmph` presets while maintaining best F1 (`0.262`) and staying strictly above Fi-NeMo (`λ = 0.7–0.9`). |
| **PRO-cap / Short-Motif Assays (`L ≤ 5` bp)** | `--attr-mode adaptive` | **Recommended opt-in** when 4-channel DeepLIFT/SHAP `.npz` inputs are available: uses 4-channel `hybrid` for ultra-short (`L ≤ 5` bp) motifs and `projected` for longer motifs under an exact shared projected background (auto-falls back to `projected` on BigWig inputs). |
| **Post-hoc / CLI Posterior Filter** | `P(any) >= 0.8` (`--min-occupancy 0.8`) or `P(hit) >= 0.5` (`--min-posterior 0.5`) | Filter directly on the default TSV without re-running: `P(any) >= 0.8` lifts 285-pair precision to `0.331`, AUPRC to `0.463` (**273/285 = 95.8%** wins), and cuts fragmentation `8.9×` while keeping split-mass palindromes/paralogs. |
| **Fastest Viterbi Only** | `--no-posteriors` | Skips Forward–Backward (`15.1k seq/s` on 16 CPUs for K562 ATAC; still emits `llr` and `hit_cosine`). |

---

## 1. Pan-ENCODE Orthogonal ChIP-seq Benchmarks (`v0.4.0`)

### 1.1 Five-Tier ATAC-seq Ladder (`n = 101` pairs) & Full 16-Model Cohort (`n = 285` pairs)

TF-MoDISco motifs were objectively matched to JASPAR 2026 CORE vertebrate PWMs (IC-weighted cosine `≥ 0.80`) and evaluated against orthogonal ENCODE TF ChIP-seq IDR peaks in the same cell line. **Hit AUPRC** ranks each caller's hits by fitted amplitude (`hmmmph` `alpha` vs. Fi-NeMo `coef`).

| Cohort / Method | Calls | Prec. | Rec. | F1 | Hit AUPRC | Frag. (`≤5 bp`) | Summary vs. Fi-NeMo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ***A. Five-tier ATAC-seq ladder (`n = 101` complete three-λ pairs across K562, HepG2, A549, MCF-7)*** | | | | | | | |
| 1. JASPAR 2026 PWM (seq-only) | `8.87M` | `0.165` | `0.411` | `0.207` | `0.264` | `59.1%` | low prec., heavy dup. |
| 2. Greedy CWM scan | `65.10M` | `0.152` | `0.852` | `0.244` | `0.216` | `81.4%` | `8.9×` calls, low AUPRC |
| 3. Greedy CWM+PWM scan | `52.62M` | `0.147` | `0.813` | `0.236` | `0.267` | `77.1%` | `7.2×` calls, low AUPRC |
| 4a. Fi-NeMo (`λ = 0.7`) | `7.28M` | `0.238` | `0.462` | `0.231` | `0.420` | `16.1%` | baseline |
| 4b. Fi-NeMo (`λ = 0.8`) | `3.97M` | `0.290` | `0.390` | `0.236` | `0.460` | `12.2%` | baseline |
| 4c. Fi-NeMo (`λ = 0.9`) | `1.67M` | `0.374` | `0.270` | `0.210` | `0.515` | `8.4%` | recall drops `-19%` |
| **5a. `hmmmph` High-Recall (`q60, g5`)** | `2.88M` | `0.317` | `0.377` | **`0.262`** | `0.463` | `2.4%` | beats `λ ≤ 0.8` (P, F1, AP) |
| **5b. `hmmmph` Default (`q65, g10`)** | `2.70M` | `0.327` | `0.370` | **`0.262`** | `0.471` | `2.1%` | beats `λ ≤ 0.8`, `7.7×↓` frag. |
| **5c. `hmmmph` Default + `P(any) >= 0.8`** | `2.53M` | `0.336` | `0.362` | `0.261` | `0.478` | **`1.9%`** | `+4.6 pp` P vs. `λ = 0.8` |
| **5d. `hmmmph` Precision-First (`q75, g20`)** | `2.48M` | `0.339` | `0.361` | **`0.262`** | `0.479` | **`1.9%`** | **best F1**, `8.5×↓` frag. |
| ***B. Full 16-model ENCODE GRAMMAR cohort (`2.31M` peaks, `n = 285` pairs)*** | | | | | | | |
| ChromBPNet (10 models, `n = 256`): Fi-NeMo (`λ = 0.7`) | `19.83M` | `0.218` | `0.480` | `0.228` | `0.393` | `15.8%` | baseline |
| **ChromBPNet (10 models, `n = 256`): `hmmmph` Default** | `7.36M` | **`0.313`** | `0.378` | **`0.264`** | **`0.451`** | **`1.9%`** | **250/256** P, **247/256** AUPRC |
| BPNet ChIP (6 models, `n = 29`): Fi-NeMo (`λ = 0.7`) | `0.87M` | `0.373` | `0.613` | `0.413` | `0.485` | `18.1%` | baseline |
| **BPNet ChIP (6 models, `n = 29`): `hmmmph` Default** | `0.47M` | **`0.422`** | `0.542` | **`0.425`** | **`0.503`** | **`3.4%`** | **24/29** P, **24/29** AUPRC |
| All 16 models (`n = 285`): Fi-NeMo (`λ = 0.7`) | `20.70M` | `0.234` | `0.493` | `0.246` | `0.403` | `16.0%` | baseline |
| **All 16 models (`n = 285`): `hmmmph` Default** | `7.83M` | `0.324` | `0.395` | **`0.280`** | `0.456` | `2.0%` | **274/285** P, **271/285** AUPRC |
| **All 16 models (`n = 285`): `hmmmph` `P(any) >= 0.8`** | `7.47M` | **`0.331`** | `0.386` | `0.278` | **`0.463`** | **`1.8%`** | **273/285** AUPRC, **`8.9×↓`** frag. |

Continuous K562 ATAC ChIP-seq fold-change metaplots across all 10 matched TFs (`CTCF`, `GATA1`, `NFYA`, `SP1`, `JUN`, `CREB1`, `ELF1`, `GABPA`, `YY1`, `ZNF143`) confirm these peak-overlap benchmarks without IDR cutoffs: `hmmmph` Default beats Fi-NeMo `λ = 0.7` on **9/10 TFs** (`+32%` aggregate normalized peak; `3.1–3.5×` on `ZNF143`, `+66%` on `GATA1`, `+66–80%` on `YY1`) and beats strict Fi-NeMo `λ = 0.8` on **8/10 TFs** (`+4.0%` aggregate peak; `+7.9%` at `P(any) >= 0.8`).

### 1.2 Component Ablation (`K562 ATAC` `269,718` peaks & `HepG2 ATAC` `217,283` peaks)

Every `hmmmph` `window_t` configuration guarantees exact **`0.000/kb`** zero-attribution FPR.

| Configuration | K562 Prec. | K562 Rec. | K562 F1 | K562 Frag. | K562 Shuf/kb | HepG2 Prec. | HepG2 Rec. | HepG2 F1 | HepG2 Frag. | HepG2 Shuf/kb |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-MoDISco PWM (FIMO, seq-only) | `0.138` | `0.568` | `0.203` | `62.8%` | — | `0.150` | `0.442` | `0.194` | `62.0%` | — |
| Fi-NeMo (`λ = 0.7`) | `0.218` | `0.509` | `0.245` | `13.3%` | — | `0.255` | `0.409` | `0.218` | `13.1%` | — |
| **`v0.4.0` default (`window_t`, `ν = 12`)** | `0.299` | `0.434` | **`0.286`** | **`2.3%`** | `0.93` | `0.357` | `0.312` | **`0.251`** | `1.7%` | `1.12` |
| `−` amplitude floor (`--min-alpha 0`) | `0.267` | **`0.459`** | `0.272` | `2.4%` | `0.93` | `0.318` | **`0.338`** | `0.237` | `1.7%` | `1.12` |
| `−` `window_t` (`gaussian_bayes`) | `0.250` | `0.449` | `0.264` | `3.1%` | **`5.77`** (`6.2×↑`) | `0.312` | `0.334` | `0.253` | `2.5%` | **`6.00`** (`5.4×↑`) |
| `−` two-state background (`single`) | `0.298` | `0.434` | `0.285` | **`2.3%`** | `0.94` | `0.357` | `0.312` | `0.251` | `1.7%` | `1.10` |
| `−` sequence (`--seq-weight 0`) | `0.307` | `0.425` | `0.285` | **`2.3%`** | `0.84` | `0.363` | `0.305` | `0.248` | **`1.6%`** | `0.97` |
| `−` half-normal / `γ = 0.5` | `0.312` | `0.430` | `0.287` | **`2.3%`** | `0.90` | `0.364` | `0.308` | `0.246` | **`1.6%`** | `1.05` |
| `v0.2` legacy (`q75, g15`) | `0.317` | `0.416` | `0.281` | `2.5%` | `1.81` | `0.365` | `0.310` | `0.245` | `2.0%` | `2.86` |

> **Takeaways:** Replacing `window_t` with shared-variance `gaussian_bayes` inflates shuffled-null FPR **`5.4–6.2×`** and drops ChIP precision `4.5–4.9 pp`. Enforcing `--min-alpha 0.25` lifts ChIP precision **`+3.2–3.9 pp`** and F1 **`+1.4 pp`** while speeding up CPU decoding **`2.1–2.3×`** via tighter Stage-0 bounds.

---

## 2. Pan-ENCODE PRO-cap Core Promoter Syntax (`147` Datasets, `94` Biosamples)

Across all 147 quality-passing non-perturbation ENCODE PRO-cap datasets (`8.62M` peaks × 2 heads = `17.25M` windows), unsupervised `hmmmph v0.4.0` (`--attr-mode adaptive`, `L ≤ 5`, median wall time `35.1s` profile and `35.5s` count on 16 CPUs; vs. `27.7s` / `29.7s` in default `projected` mode) was compared directly against the atlas's post-processed **Fi-NeMo filtered** calls (after dedensification and confidence filtering):

- **Canonical 28 bp `TATA → Inr` spacing (`89` datasets with `≥ 20` pairs within `80 bp`):** `adaptive` beats both Fi-NeMo filtered and `projected` `hmmmph` on **88/89 datasets (98.9%)**, raising mean canonical 25–35 bp spacing **`3.4–3.9×`** over Fi-NeMo filtered (`59.7%` default / `68.8%` at `P(any) >= 0.8` vs. `47.0%` / `55.8%` in `projected` mode and `17.6%` Fi-NeMo filtered) and sharpening the 1-bp `TATA → CA-Inr` 28 bp peak-to-background SNR **`13.0–19.8×`** (`29.9×` / `45.5×` vs. `2.3×`, with `65.4%` / `73.9%` canonical spacing).
- **K562 hit-centered metaplots (`adaptive`):** `16.2–19.9×` sharper 1-bp PRO-cap 5'-end TSS peak at `+28 bp` downstream of TATA, `4.6–5.1×` on CA-Inr, and `14.5–16.2×` on TA-Inr, paired with **`4.9–5.8×`** higher orthogonal K562 TBP ChIP-seq signal on TATA (`10.05` / `11.82` vs. `2.03` center FC) and **`4.2–4.7×`** higher YY1 ChIP-seq (`94.8` / `106.0` vs. `22.7`, exceeding matched top-`N` Fi-NeMo `91.7`).
- **Count-head promoter TFs (`SP1`, `NFY`, `NRF1`, `CREB`, `ETS`, `YY1`; `n = 799` pairs):** `adaptive` matches `projected` closely, beating Fi-NeMo filtered on **798/799 (99.9%)** pairs in both PRO-cap and GENCODE v49 TSS precision, winning **780/799 (97.6%)** at Fi-NeMo's matched top-`N` budget by `coef` (**785/799** vs. Fi-NeMo filtered), beating both Fi-NeMo filtered and matched top-`N` in K562 ChIP-seq on **6/6** count TFs, and achieving **`1.4–4.0×`** higher K562 ChIP-seq occupancy across all **8/8** tested profile and count TFs on method-exclusive calls.
- **Self-fragmentation (`≤ 5 bp`) across all 10 elements:** even after Fi-NeMo's dedicated dedensification pipeline, TATA and Inr retain `25.7–35.8%` fragmentation (`27.7–49.4%` raw), whereas unsupervised `adaptive` `hmmmph` reduces fragmentation **`2.4–6.0×`** across every element.

### Pan-ENCODE 147 Head-to-Head: `--attr-mode adaptive` vs. `projected` vs. Fi-NeMo Filtered

When 4-channel DeepLIFT/SHAP `.npz` inputs are available, opt-in `--attr-mode adaptive` (`--short-motif-max-len 5`) gives ultra-short initiator motifs (`CA-Inr`, `TA-Inr`) 4-channel hybrid counterfactual information while keeping longer motifs on `projected` scoring under a shared projected background:

| Element (`n` datasets) | Frag `≤ 5 bp` (Ad / Pr / FF) | 1-bp PRO-cap Prec. (Ad / Pr / FF) | `P(any) ≥ 0.8` (Ad / Pr) | GENCODE Prec. (Ad / Pr / FF) | Matched Top-`N` vs. `coef` (Ad wins) | Adaptive > Projected (PC / Frag) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`profile:TA-Inr`** (134) | **`5.5%`** / `19.1%` / `33.3%` | **`0.365`** / `0.201` / `0.037` | **`0.421`** / `0.226` | **`0.137`** / `0.087` / `0.010` | **`0.365` vs `0.322`** (**99/134**) | **128/134** / **126/134** |
| **`profile:CA-Inr`** (147) | **`10.8%`** / `12.8%` / `25.7%` | **`0.515`** / `0.471` / `0.139` | **`0.556`** / `0.529` | **`0.172`** / `0.158` / `0.033` | **`0.515` vs `0.512`** (**81/147**) | **143/147** / **128/147** |
| **`profile:TATA`** (89) | **`7.6%`** / `7.5%` / `35.8%` | **`0.311`** / `0.306` / `0.046` | **`0.349`** / `0.341` | **`0.094`** / `0.089` / `0.007` | `0.312` vs `0.349` (18/89) | 44/89 / 13/89 |
| **`profile:YY1`** (95) | **`1.0%`** / `1.0%` / `4.3%` | `0.188` / **`0.197`** / `0.106` | `0.202` / **`0.210`** | `0.281` / `0.283` / `0.104` | `0.189` vs `0.207` (16/95) | 7/95 / 30/95 |
| **`count:SP1`** (147) | **`10.8%`** / `10.8%` / `26.7%` | **`0.538`** / `0.538` / `0.379` | **`0.541`** / `0.541` | **`0.157`** / `0.156` / `0.101` | **`0.538` vs `0.508`** (**147/147**) | identical |
| **`count:NRF1`** (147) | **`7.1%`** / `7.1%` / `23.7%` | **`0.535`** / `0.535` / `0.363` | **`0.548`** / `0.548` | **`0.223`** / `0.223` / `0.134` | **`0.535` vs `0.516`** (**144/147**) | identical |
| **`count:CREB`** (146) | **`4.8%`** / `4.8%` / `18.0%` | **`0.439`** / `0.440` / `0.297` | **`0.441`** / `0.441` | **`0.111`** / `0.111` / `0.071` | **`0.439` vs `0.424`** (**141/146**) | identical |
| **`count:ETS`** (147) | **`4.4%`** / `4.4%` / `14.2%` | **`0.219`** / `0.219` / `0.143` | **`0.220`** / `0.220` | **`0.075`** / `0.075` / `0.041` | **`0.219` vs `0.210`** (**145/147**) | identical |
| **`count:NFY`** (147) | **`1.6%`** / `1.3%` / `4.3%` | **`0.542`** / `0.546` / `0.334` | **`0.543`** / `0.548` | **`0.168`** / `0.171` / `0.087` | **`0.542` vs `0.502`** (**147/147**) | `-0.004` |
| **`count:YY1`** (65) | **`0.7%`** / `0.7%` / `2.1%` | **`0.149`** / `0.149` / `0.096` | **`0.160`** / `0.160` | **`0.155`** / `0.155` / `0.077` | **`0.149` vs `0.143`** (**56/65**) | identical |

*(Ad = `adaptive`, Pr = `projected`, FF = Fi-NeMo filtered; total matched top-`N` wins rise from `820/1,264` [`64.9%`] in `projected` to **`994/1,264` [`78.6%`]** in `adaptive`.)*

---

## 3. End-to-End CPU Runtime & Streaming Memory (`v0.4.0` vs. Fi-NeMo on NVIDIA A100-80GB)

Measured end-to-end (including I/O, calibration, decoding, and output writing) across five full K562 datasets (`1,000 bp` windows), comparing **CPU-only `hmmmph v0.4.0`** (16 AMD EPYC 9384X cores) against **GPU-accelerated Fi-NeMo v0.42** (`extract-regions` + `call-hits` on **NVIDIA A100-SXM4-80GB**):

| Dataset (ENCODE ID, Peaks, States) | `hmmmph` 16c Viterbi | `hmmmph` 16c Default (`--posteriors`) | `hmmmph` 16c Streaming (`16384`) | `hmmmph` Peak RSS (in-mem / stream) | Fi-NeMo v0.42 A100 (extract + GPU = total) | Fi-NeMo Peak RSS | Speedup (End-to-End / vs. GPU only) |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| **K562 ATAC** (`ENCSR893SUD`, `269,718`, `K=120`) | `36.2s` | **`35.3s`** | `44.4s` | `3.21 GiB` / **`821 MiB`** | `282.6s + 858.9s = 1,141.4s` | `5.65 GiB` | **`32.3×`** / **`24.3×`** |
| **K562 DNase** (`ENCSR281PSW`, `210,783`, `K=82`) | `55.7s` | **`74.0s`** | `111.1s` | `2.66 GiB` / **`782 MiB`** | `258.3s + 597.6s = 855.9s` | `3.63 GiB` | **`11.6×`** / **`8.1×`** |
| **K562 PRO-cap count** (`ENCSR220XSM`, `56,129`, `K=44`) | `26.8s` | **`15.1s`** | `24.0s` | `863 MiB` / **`768 MiB`** | `63.4s + 153.1s = 216.6s` | `4.88 GiB` | **`14.4×`** / **`10.1×`** |
| **K562 PRO-cap profile** (`ENCSR220XSM`, `56,129`, `K=76`) | `14.5s` | **`14.0s`** | `23.6s` | `862 MiB` / **`898 MiB`** | `62.6s + 494.6s = 557.3s` | `4.88 GiB` | **`39.8×`** / **`35.3×`** |
| **K562 CTCF ChIP** (`ENCSR263BFL`, `45,913`, `K=6`) | `20.1s` | **`20.0s`** | `35.1s` | `883 MiB` / **`622 MiB`** | `114.9s + 38.0s = 152.9s` | `1.47 GiB` | **`7.6×`** / **`1.9×`** |

**Engine throughput breakdown (`K562 ATAC`, `K = 120` states, `1,000 bp` windows):**

| Engine Stage | 1 CPU Core | 16 CPU Cores | Speedup vs. 1-Core Dense |
| --- | ---: | ---: | ---: |
| Dense unfused Viterbi DP | `189 seq/s` | — | `1.0×` |
| Fused SGEMM + Stage-0 + PWM-before-CDF Viterbi | `2,378 seq/s` | **`15,144 seq/s`** | **`80.3×`** (`12.6×` single-core) |
| Dense unfused Forward–Backward | `175 seq/s` | — | `1.0×` |
| Fused Active-Halo Forward–Backward (`max \|ΔP\| ≤ 1.7e-5`) | `1,310 seq/s` | **`9,514 seq/s`** | **`54.4×`** (`7.5×` single-core) |

- **Byte-identical streaming (`--stream-batch-size 16384`):** caps peak RSS to **`622–898 MiB`** across all five datasets with **0-ULP calibration parity** and **byte-for-byte identical** annotation outputs.
- **Full-dataset `hmmmph report`** (QC evaluation + empirical Hit CWMs + `figwig` BigWig metaplots + SVG HTML + TSVs, 8 CPUs): `17–24s` (`1.4 GiB` RSS) for `56,129` PRO-cap peaks; `37–43s` for all `269,718` ATAC peaks; `80–87s` for all `210,783` DNase peaks.

---

<details>
<summary>Historical <code>v0.3.0</code> K562 35-pair orthogonal ChIP-seq &amp; <code>window_t</code> hyperparameter sweep reference</summary>

The full `v0.3.0` (`--min-alpha 0.0 --seq-weight 0.4`) 35-`(assay, TF)` K562 ChIP-seq sweep (`12` ENCODE K562 TFs across ATAC, DNase, PRO-cap count, and PRO-cap profile) established the `window_t` (`ν = 12`, `half_normal`, `seqlet-exponent 0.5`) operating points carried forward into `v0.4.0`:

| Operating Point (`v0.3.0`, `sw=0.4`, `min_alpha=0`) | Total TF Hits (35 pairs) | All-Calls Prec (`vs. Fi-NeMo 0.327`) | All-Calls AUPRC `llr` (`vs. corr 0.477`) | Mean Rec | Mean F1 | Matched Top-`N` `ΔP` (`coef` / `corr`) | Mean Shuf `/kb` |
| --- | ---: | :---: | :---: | ---: | ---: | :---: | ---: |
| `v0.2.0` (`gaussian_bayes`, `q85, g20, seqlet`) | `1,246,848` | `0.4727` (`34/35`) | `0.6073` (`33/35`) | `0.4573` | `0.3627` | `+0.0131` / `+0.0009` | `2.317` |
| `v0.3.0` Default (`q65, g10`) | `1,868,821` | `0.4296` (`32/35`) | `0.5854` (`34/35`) | `0.5071` | `0.3587` | `+0.0138` / `+0.0073` | `1.017` |
| ↳ Default + `P(any) >= 0.8` | `1,521,996` | `0.4628` (`35/35`) | `0.6056` (`34/35`) | `0.4808` | `0.3605` | `+0.0171` / `+0.0095` | `0.525` |
| Precision-First (`q75, g20`) | `1,445,771` | `0.4664` (`33/35`) | `0.6116` (`34/35`) | `0.4756` | `0.3632` | `+0.0179` / `+0.0090` | `0.568` |
| High-Recall (`q60, g5`) | `2,380,331` | `0.4015` (`27/35`) | `0.5618` (`33/35`) | `0.5340` | `0.3558` | `+0.0121` / `+0.0067` | `1.970` |

</details>

---

## 4. Reproducing

```bash
# Orthogonal ChIP-seq & core promoter grammar benchmarks vs. Fi-NeMo
uv run python scripts/download_encode_k562_chipseq.py --help
uv run python scripts/benchmark_orthogonal_chipseq.py --help
uv run python scripts/benchmark_core_promoter_grammar.py --help

# Internal QC & throughput microbenchmarks
uv run python scripts/benchmark_vs_finemo.py --help
uv run python scripts/benchmark_decode_throughput.py --help
```

Archived `v0.1.0` development ablations (2k-peak emission sweep, diffuse-pattern audit, and `active-bg-floor-frac` sweep) are in [historical_notes/](../historical_notes/README.md).
