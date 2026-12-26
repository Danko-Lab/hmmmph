# Benchmarks

All accuracy benchmarks below are evaluated on **100% of peaks** (no subsampling) across five public GRCh38 K562 datasets totaling **638,456 peaks** (`1,000 bp` windows):

- **K562 ATAC-seq counts** ([`ENCSR893SUD`](https://www.encodeproject.org/annotations/ENCSR893SUD/) / `ENCSR868FGK`, `269,718` peaks, ChromBPNet BigWig)
- **K562 DNase-seq counts** ([`ENCSR281PSW`](https://www.encodeproject.org/annotations/ENCSR281PSW/) / `ENCSR000EOT`, `210,783` peaks, ChromBPNet BigWig)
- **K562 PRO-cap count & profile** ([`ENCSR220XSM`](https://www.encodeproject.org/experiments/ENCSR220XSM/), `56,129` peaks each, BPNet `.npz`, `--crop-width 1000`)
- **K562 CTCF ChIP-seq counts** ([`ENCSR263BFL`](https://www.encodeproject.org/annotations/ENCSR263BFL/) / `ENCSR000DWE`, `45,913` peaks, BPNet BigWig)

---

## Recommended Modes

| Mode | Flags | When to Use |
| --- | --- | --- |
| **`v0.2.0` default** *(segment MEA)* | *(default: `--decode-mode posterior --posterior-mode segment --posterior-threshold 0.5 --seq-weight 0.4 --alpha-prior seqlet`)* | Best overall precision, AUPRC, core promoter grammar, and lowest shuffled-null FPR (`-3.5%` to `-8.7%` vs. `v0.1.0`); emits exact `posterior_prob` and `motif_occupancy` on every hit. |
| **Fast MAP Viterbi** | `--decode-mode viterbi` | Fastest decoding when posteriors are not needed (`~2×` faster end-to-end; higher raw recall, `+0.17–0.49%` seqlet recall over `v0.1.0`). |
| **High-recall occupancy MEA** | `--posterior-mode occupancy --posterior-threshold 0.4` | Maximum recall, F1, and $R^2$; rescues split-mass palindromes and paralogs (`NRF1`, `CREB1`, `ELF1`/`GABPA`). |
| **High-sensitivity amplitude prior** | `--alpha-prior half_normal` | Optional sensitivity boost for moderate-amplitude sites (e.g., `+1.1%` CTCF seqlet recall); trades lower ChIP precision and higher shuffled FPR. |
| **Hybrid attributions** | `--attr-mode hybrid` | Dense 4-channel hypothetical `.npz` inputs when maximizing hypothetical $R^2$ is desired. |

---

## 1. Full-Dataset `v0.2.0` vs. `v0.1.0` & Decoding Modes

### 1.1 Internal QC, Null FPR & End-to-End Runtime (All 5 Datasets)

Every row has **`0%` overlapping hits** and **`0.000/kb` zero-attribution FPR**. Wall time is full end-to-end `hmmmph annotate` on 16 CPUs (AMD EPYC 7742, warm cache; Viterbi rows run with `--posteriors` for apples-to-apples column parity).

| Dataset (Peaks) | Config | Time (16c) | Hits/pk | SeqRec | AnyRec | $R^2_\text{proj}$ | CWM cos | Shuf FPR/kb |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ATAC counts** (269,718) | `v0.1.0` (`sw=0.25, seqlet, viterbi`) | 128s | 2.67 | 92.92% | 99.72% | 0.5555 | 0.9955 | 1.817 |
| | `sw=0.40, seqlet, viterbi` | 128s | 2.84 | **93.09%** | 99.77% | 0.5585 | 0.9954 | 1.810 |
| | **`v0.2.0` default (`sw=0.40, seqlet, seg_0.5`)** | 115s | 2.68 | 92.74% | 99.11% | 0.5537 | **0.9966** | **1.658** (`-8.7%`) |
| | `sw=0.40, seqlet, occ_0.4` | 88s | 2.95 | 93.07% | **99.85%** | **0.5607** | 0.9949 | 1.894 |
| | `sw=0.40, half_normal, viterbi` | 117s | 3.03 | 93.21% | 99.82% | 0.5618 | 0.9951 | 1.907 |
| **DNase counts** (210,783) | `v0.1.0` (`sw=0.25, seqlet, viterbi`) | 163s | 3.91 | 93.22% | 99.99% | 0.6953 | 0.9935 | 2.976 |
| | `sw=0.40, seqlet, viterbi` | 169s | 4.05 | **93.55%** | 99.99% | 0.6966 | 0.9936 | 2.919 |
| | **`v0.2.0` default (`sw=0.40, seqlet, seg_0.5`)** | 137s | 3.89 | 93.50% | 99.90% | 0.6937 | **0.9942** | **2.753** (`-7.5%`) |
| | `sw=0.40, seqlet, occ_0.4` | 124s | 4.17 | **93.55%** | **99.99%** | **0.6980** | 0.9934 | 3.012 |
| | `sw=0.40, half_normal, viterbi` | 147s | 4.42 | 93.65% | 99.99% | 0.7006 | 0.9931 | 3.145 |
| **PRO-cap count** (56,129) | `v0.1.0` (`sw=0.25, seqlet, viterbi`) | 29s | 4.48 | 96.79% | 99.81% | 0.6064 | 0.9988 | 2.786 |
| | `sw=0.40, seqlet, viterbi` | 29s | 4.75 | 96.81% | 99.85% | 0.6104 | 0.9988 | 2.747 |
| | **`v0.2.0` default (`sw=0.40, seqlet, seg_0.5`)** | 30s | 4.62 | 96.55% | 99.60% | 0.6081 | **0.9989** | **2.566** (`-7.9%`) |
| | `sw=0.40, seqlet, occ_0.4` | 31s | 4.84 | **96.86%** | **99.90%** | **0.6118** | 0.9987 | 2.855 |
| | `sw=0.40, half_normal, viterbi` | 31s | 5.11 | 96.87% | 99.90% | 0.6156 | 0.9987 | 2.935 |
| **PRO-cap profile** (56,129) | `v0.1.0` (`sw=0.25, seqlet, viterbi`) | 30s | 3.53 | 89.06% | 98.57% | 0.4729 | 0.9936 | 2.660 |
| | `sw=0.40, seqlet, viterbi` | 29s | 3.70 | 88.95% | 98.73% | 0.4749 | 0.9938 | 2.700 |
| | **`v0.2.0` default (`sw=0.40, seqlet, seg_0.5`)** | 29s | 3.54 | 88.54% | 98.19% | 0.4715 | **0.9940** | **2.445** (`-8.1%`) |
| | `sw=0.40, seqlet, occ_0.4` | 31s | 3.81 | **89.19%** | **98.92%** | **0.4763** | 0.9938 | 2.843 |
| | `sw=0.40, half_normal, viterbi` | 30s | 3.93 | 89.16% | 98.94% | 0.4781 | 0.9941 | 2.860 |
| **CTCF ChIP** (45,913) | `v0.1.0` (`sw=0.25, seqlet, viterbi`) | 36s | 1.67 | 87.76% | 94.55% | 0.7555 | 0.9944 | 1.460 |
| | `sw=0.40, seqlet, viterbi` | 39s | 1.66 | 88.25% | 95.01% | 0.7553 | 0.9948 | 1.440 |
| | **`v0.2.0` default (`sw=0.40, seqlet, seg_0.5`)** | 34s | 1.63 | 88.03% | 94.74% | 0.7551 | **0.9949** | **1.409** (`-3.5%`) |
| | `sw=0.40, seqlet, occ_0.4` | 32s | 1.69 | 88.62% | 95.39% | 0.7555 | 0.9947 | 1.462 |
| | `sw=0.40, half_normal, viterbi` | 34s | 1.74 | **89.39%** | **95.94%** | **0.7558** | 0.9948 | 1.482 |

### 1.2 Orthogonal ChIP-seq Comparison Across Modes (35 `(assay, TF)` Pairs)

Evaluated against 12 independent GRCh38 ENCODE K562 TF ChIP-seq IDR peak sets (±50 bp overlap) and fold-change BigWigs (`11` general TFs on ATAC, DNase, and PRO-cap count; `TBP` & `YY1` on PRO-cap profile):

| Assay (TFs) | Config | TF Hits | Prec | Rec | F1 | AUPRC ($\alpha$) | FC Enr | `h_only` FC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ATAC** (11) | `v0.1.0` | 390,057 | 0.470 | 0.455 | 0.368 | 0.621 | 4.19× | 2.65× |
| | `sw=0.40, seqlet, viterbi` | 413,172 | 0.465 | 0.464 | 0.369 | 0.615 | 4.16× | 2.69× |
| | **`v0.2.0` default (`seg_0.5`)** | 389,444 | **0.481** | 0.456 | **0.370** | **0.625** | **4.20×** | **2.76×** |
| | `sw=0.40, seqlet, occ_0.4` | 429,495 | 0.457 | **0.470** | 0.369 | 0.609 | 4.09× | 2.66× |
| | `sw=0.40, half_normal, viterbi` | 446,200 | 0.455 | 0.473 | 0.368 | 0.608 | 4.06× | 2.73× |
| **DNase** (11) | `v0.1.0` | 568,638 | 0.424 | 0.487 | 0.356 | 0.602 | 3.87× | 2.62× |
| | `sw=0.40, seqlet, viterbi` | 589,500 | 0.424 | 0.492 | 0.356 | 0.600 | 3.85× | 2.65× |
| | **`v0.2.0` default (`seg_0.5`)** | 573,478 | **0.433** | 0.487 | **0.356** | **0.605** | **3.90×** | **2.67×** |
| | `sw=0.40, seqlet, occ_0.4` | 604,590 | 0.417 | **0.495** | 0.355 | 0.597 | 3.83× | 2.63× |
| | `sw=0.40, half_normal, viterbi` | 642,632 | 0.406 | 0.503 | 0.354 | 0.590 | 3.76× | 2.62× |
| **PRO-cap count** (11) | `v0.1.0` | 224,936 | **0.539** | 0.482 | 0.406 | **0.617** | **3.46×** | 2.61× |
| | `sw=0.40, seqlet, viterbi` | 237,629 | 0.534 | 0.490 | 0.409 | 0.614 | 3.42× | **2.67×** |
| | **`v0.2.0` default (`seg_0.5`)** | 232,025 | **0.539** | 0.485 | 0.406 | 0.616 | 3.45× | 2.65× |
| | `sw=0.40, seqlet, occ_0.4` | 242,210 | 0.531 | **0.494** | **0.410** | 0.613 | 3.41× | 2.64× |
| | `sw=0.40, half_normal, viterbi` | 255,327 | 0.527 | 0.501 | 0.411 | 0.609 | 3.37× | 2.69× |
| **PRO-cap profile** (2) | `v0.1.0` | 6,836 | 0.451 | 0.067 | 0.116 | 0.510 | 3.67× | 1.41× |
| | `sw=0.40, seqlet, viterbi` | 7,355 | 0.452 | 0.072 | 0.123 | 0.505 | 3.62× | 1.53× |
| | **`v0.2.0` default (`seg_0.5`)** | 6,610 | **0.465** | 0.068 | 0.118 | **0.514** | **3.76×** | 1.50× |
| | `sw=0.40, seqlet, occ_0.4` | 8,084 | 0.446 | **0.076** | **0.128** | 0.501 | 3.54× | **1.62×** |

---

## 2. Orthogonal Biological Benchmarks vs. Fi-NeMo (`v0.2.0` Default)

Default `hmmmph annotate --deduplicate exact` (`v0.2.0`) compared against exact-coordinate-deduplicated Fi-NeMo (`λ = 0.7`) on full peak sets.

### 2.1 Orthogonal K562 TF ChIP-seq Binding

| Assay (ENCODE ID) | TFs | Precision (`hmmmph` vs. Fi-NeMo) | Matched Top-N Prec (`hmmmph` vs. `coef` / `corr`) | AUPRC (`hmmmph` `α` vs. `coef` / `corr`) | ChIP FC Enrich. (`hmmmph` vs. Fi-NeMo) | Excl. FC Enrich. (`h_only` vs. `f_only`) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: |
| K562 ATAC counts (`ENCSR893SUD`) | 11 | **`0.481`** vs. `0.345` (**11/11**) | **`0.481`** vs. `0.468` / `0.499` | **`0.625`** vs. `0.473` / `0.492` (**11/11**) | **`4.20×`** vs. `3.41×` | **`2.76×`** vs. `2.03×` |
| K562 DNase counts (`ENCSR281PSW`) | 11 | **`0.433`** vs. `0.298` (**10/11**) | **`0.433`** vs. `0.419` / `0.439` | **`0.605`** vs. `0.430` / `0.454` (**11/11**) | **`3.90×`** vs. `3.19×` | **`2.67×`** vs. `1.73×` |
| K562 PRO-cap count (`ENCSR220XSM`) | 11 | **`0.538`** vs. `0.363` (**11/11**) | **`0.538`** vs. `0.513` / `0.511` (**11/11**) | **`0.616`** vs. `0.501` / `0.504` (**10/11**) | **`3.45×`** vs. `2.20×` | **`2.65×`** vs. `1.51×` |
| K562 PRO-cap profile (`TBP`, `YY1`) | 2 | **`0.465`** vs. `0.182` (**2/2**) | `0.465` vs. `0.517` / `0.447` | **`0.514`** (`0.575` `P`) vs. `0.364` / `0.365` (**2/2**) | **`3.76×`** vs. `1.58×` | **`1.50×`** vs. `1.19×` |

- Higher all-calls precision on **34/35** `(assay, TF)` pairs, higher hit-level AUPRC on **34/35** pairs, and higher exclusive-hit ChIP FC enrichment (`h_only` vs. `f_only`) on **all 4 assay groups**.
- On K562 PRO-cap count, `hmmmph` outperforms Fi-NeMo on **11/11 TFs at matched top-N** (ranked by either `hit_coefficient` or `hit_correlation`).

<details>
<summary>Pinned GRCh38 ENCODE K562 TF ChIP-seq ground-truth accessions (12 TFs)</summary>

| TF | Experiment | IDR Peaks | Fold-Change Signal |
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

</details>

### 2.2 Core Promoter Positional & `TATA → Inr` Spacing Grammar (`K562 PRO-cap ENCSR220XSM`)

Evaluated against 1-bp stranded PRO-cap 5'-end TSS BigWigs and independent **GENCODE v49** annotated protein-coding/lncRNA TSSs (`336,011` unique TSSs):

| Head / Motif | Window | `hmmmph` Hits | Fi-NeMo Hits | PRO-cap Canon. (`hmmmph` vs. Fi-NeMo `uniq`/`filt`) | GENCODE v49 Canon. | Peak/Flank (`h` vs. `f`) | Excl. Peak/Flank (`h_only` vs. `f_only`) | Self-Frag `≤5 bp` |
| --- | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| Profile / `TATA` | `[-36,-24]` | 4,076 | 365,811 | **`26.5%`** vs. `3.2%` / `4.3%` | **`40.9%`** vs. `8.0%` | **`302.3×`** vs. `10.1×` | **`77.9×`** vs. `1.7×` | **`17.6%`** vs. `54.7%` |
| Profile / `CA_Inr` | `[-3,+3]` | 20,978 | 293,252 | **`45.5%`** vs. `13.6%` / `14.5%` | **`50.8%`** vs. `21.3%` | **`271.2×`** vs. `41.2×` | **`24.8×`** vs. `14.8×` | **`17.9%`** vs. `23.9%` |
| Profile / `TA_Inr` | `[-3,+3]` | 2,312 | 170,548 | **`20.9%`** vs. `4.4%` / `4.6%` | **`41.5%`** vs. `13.6%` | **`182.8×`** vs. `15.9×` | **`42.6×`** vs. `11.1×` | **`15.3%`** vs. `23.4%` |
| Profile / `YY1` | `[-4,+10]` | 2,534 | 17,412 | **`20.6%`** vs. `8.5%` / `8.5%` | **`44.7%`** vs. `26.4%` | **`110.8×`** vs. `32.6×` | **`56.4×`** vs. `6.5×` | **`1.8%`** vs. `3.1%` |
| Count / `SP1` | `[-115,-20]` | 67,889 | 187,732 | **`55.8%`** vs. `41.4%` (`@N=52.8%`) | **`47.4%`** vs. `39.4%` | **`4.7×`** vs. `3.2×` | **`10.6×`** vs. `2.2×` | **`8.6%`** vs. `25.2%` |
| Count / `ETS` | `[-50,-5]` | 43,683 | 187,001 | **`22.5%`** vs. `14.8%` (`@N=21.7%`) | **`29.7%`** vs. `21.2%` | **`6.4×`** vs. `4.0×` | **`6.2×`** vs. `2.9×` | **`4.1%`** vs. `14.3%` |
| Count / `NFY` | `[-115,-40]` | 12,844 | 40,571 | **`54.5%`** vs. `34.0%` (`@N=52.1%`) | **`48.2%`** vs. `33.5%` | **`4.9×`** vs. `4.0×` | **`15.7×`** vs. `6.9×` | **`1.0%`** vs. `4.5%` |
| Count / `NRF1` | `[-100,-10]` | 7,880 | 43,525 | **`57.7%`** vs. `36.2%` (`@N=54.9%`) | **`49.4%`** vs. `38.2%` | **`4.1×`** vs. `2.5×` | **`31.2×`** vs. `2.3×` | **`5.1%`** vs. `23.8%` |
| Count / `CREB` | `[-100,-20]` | 9,683 | 43,503 | **`50.7%`** vs. `31.5%` (`@N=47.3%`) | **`42.1%`** vs. `32.9%` | **`5.3×`** vs. `3.3×` | **`8.2×`** vs. `3.2×` | **`5.7%`** vs. `14.5%` |
| Count / `YY1` | `[-4,+10]` | 3,181 | 17,689 | **`16.6%`** vs. `9.3%` (`@N=16.6%`) | **`35.8%`** vs. `21.6%` | **`44.9×`** vs. `12.9×` | **`32.5×`** vs. `5.0×` | **`0.3%`** vs. `1.8%` |

- **`TATA → Inr` canonical `25–35 bp` spacing** (same-strand pairs `≤ 80 bp`):
  - `TATA → CA_Inr`: **`35.4%`** (`615 / 1,735`) vs. `18.3%` (Fi-NeMo `unique`) and `19.9%` (`filtered`).
  - `TATA → TA_Inr`: **`22.5%`** (`119 / 528`) vs. `15.5%` (`unique`) and `15.7%` (`filtered`).
  - Combined `TATA → Inr`: **`32.4%`** (`734 / 2,263`) vs. `16.6%` (`unique`) and `17.7%` (`filtered`).

---

## 3. Decoding Throughput, Peak RSS & Out-of-Core Streaming

Measured on 8 CPUs (`projected` + `gaussian_bayes` + `two_state`, `1,000 bp` windows). Two-pass active-halo Forward–Backward matches dense exact posteriors to `max |ΔP| ≤ 1.7e-5`.

| Dataset (Peaks, States) | Decode — Viterbi | Decode — Segment MEA / `+Posteriors` | Peak RSS |
| --- | ---: | ---: | ---: |
| K562 PRO-cap count (`56,129`, `K=44`) | `3.44s` (`16.3k seq/s`) | `~15s` | `0.9 GiB` |
| K562 PRO-cap profile (`56,129`, `K=76`) | `4.19s` (`13.4k seq/s`) | `~13s` | `0.9 GiB` |
| K562 CTCF counts (`45,913`, `K=6`) | `0.57s` (`80.5k seq/s`) | `~2.0s` | `0.8 GiB` |

**Out-of-core streaming (`--stream-batch-size`, full-dataset end-to-end CLI on 8 CPUs, Viterbi):**

| Dataset (Peaks) | Input / Mode | `--stream-batch-size` | Wall Time | Peak RSS | Output Parity |
| --- | --- | ---: | ---: | ---: | :---: |
| K562 ATAC counts (`269,718`) | BigWig + FASTA | `0` (default) | `45.1s` | `3,175 MiB` | ref |
| | | `65536` | `58.6s` | `1,122 MiB` (`2.8×` lower) | **byte-identical** |
| | | `16384` | `57.4s` | **`614 MiB`** (`5.2×` lower) | **byte-identical** |
| K562 PRO-cap count (`56,129`) | `.npz` (`projected`) | `0` / `16384` | `14.5s` / `22.9s` | `857` / **`700 MiB`** | **byte-identical** |
| K562 PRO-cap count (`56,129`) | `.npz` (`hybrid`) | `0` / `16384` | `22.3s` / `27.3s` | `1,422` / **`939 MiB`** | **byte-identical** |

**Full-dataset `hmmmph report`** (QC evaluation + empirical Hit CWMs + `figwig` BigWig metaplots + SVG HTML + TSVs, 8 CPUs): `17–24s` (`1.4 GiB` RSS) for `56,129` PRO-cap peaks; `37–43s` for all `269,718` ATAC peaks; `80–87s` for all `210,783` DNase peaks.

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
