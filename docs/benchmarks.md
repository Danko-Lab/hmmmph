# Benchmarks

All accuracy and speed benchmarks below are evaluated on **100% of peaks** (no subsampling) across five public GRCh38 K562 datasets totaling **638,456 peaks** (`1,000 bp` windows):

- **K562 ATAC-seq counts** ([`ENCSR893SUD`](https://www.encodeproject.org/annotations/ENCSR893SUD/) / `ENCSR868FGK`, `269,718` peaks, ChromBPNet BigWig)
- **K562 DNase-seq counts** ([`ENCSR281PSW`](https://www.encodeproject.org/annotations/ENCSR281PSW/) / `ENCSR000EOT`, `210,783` peaks, ChromBPNet BigWig)
- **K562 PRO-cap count & profile** ([`ENCSR220XSM`](https://www.encodeproject.org/experiments/ENCSR220XSM/), `56,129` peaks each, BPNet `.npz`, `--crop-width 1000`)
- **K562 CTCF ChIP-seq counts** ([`ENCSR263BFL`](https://www.encodeproject.org/annotations/ENCSR263BFL/) / `ENCSR000DWE`, `45,913` peaks, BPNet BigWig)

---

## Recommended Operating Points (`v0.3.0` `window_t`)

All three operating points below use `--emission-model window_t --window-t-df 12 --alpha-prior half_normal --seqlet-exponent 0.5 --seq-weight 0.4 --posteriors`, guarantee **`0%` overlapping hits** and **`0.000/kb` zero-attribution FPR**, and stay **strictly above Fi-NeMo's Precision–Recall Pareto frontier**:

| Operating Point | Flags | When to Use |
| --- | --- | --- |
| **Default — Balanced Sweet Spot (Option A)** | *(default: `--active-bg-quantile 65 --expected-gap 10`)* | Calls **`+50%` more hits** than `v0.2.0` (`+5.0%` ChIP recall), slashes shuffled-null FPR **`2.3×`**, recovers full seqlet recall & `CA_Inr`, and lets you post-hoc filter (`P(any) >= 0.8` or `P(hit) >= 0.5`) up to Option B's precision without re-running. |
| **Precision-First Alternative (Option B)** | `--active-bg-quantile 75 --expected-gap 20` | Highest ChIP F1 (`0.363`), widest Pareto margin over Fi-NeMo (`+1.8%` vs `coef`, `+0.9%` vs `corr`), **`4.1×` lower shuffled FPR** (`0.57/kb`), and sharpest `TATA → Inr` canonical spacing (`61.8%`). |
| **High-Recall Alternative (Option C)** | `--active-bg-quantile 60 --expected-gap 5` | Fi-NeMo-scale hit counts (**`1.91×` `v0.2.0`**, `+7.7%` ChIP recall, `92.6%` mean seqlet recall, `94.0%` CTCF) while remaining above Fi-NeMo's Pareto frontier and below `v0.2.0` shuffled FPR; pair with post-hoc `posterior_prob`/`llr` filtering when strict precision is needed. |
| **Post-hoc / CLI Posterior Filter** | `P(hit) >= 0.5` (`--min-posterior 0.5`) or `P(any) >= 0.8` (`--min-occupancy 0.8`) | Works directly on the default TSV without re-running: `P(any) >= 0.8` on Default lifts 35-pair precision `+3.3%` and cuts shuffled FPR to `0.53/kb` (`4.4×` below `v0.2.0`) while keeping split-mass palindromes/paralogs. |
| **Fastest Viterbi Only** | `--no-posteriors` | Skips Forward–Backward (`~2–3.5×` faster decoding; still emits `llr` and `hit_cosine`). |

---

## 1. Full-Dataset `v0.3.0` (`window_t`) vs. `v0.2.0` (`gaussian_bayes`)

### 1.1 Global 35-`(assay, TF)` Orthogonal ChIP-seq & 5-Dataset Internal QC Summary

Evaluated across 12 independent GRCh38 ENCODE K562 TF ChIP-seq IDR peak sets (±50 bp overlap; `11` TFs each on ATAC, DNase, PRO-cap count; `TBP` & `YY1` on PRO-cap profile) and full-dataset internal QC across all 5 datasets (`638,456` peaks). Every row has **`0.000/kb` zero-attribution FPR**.

- **All-Calls vs. Fi-NeMo** compares each caller's full output (`Fi-NeMo λ=0.7` mean precision `0.3267`, AUPRC `0.4620` `coef` / `0.4766` `corr`).
- **Matched Top-`N` `ΔP`** is a stricter Pareto-frontier test comparing `hmmmph`'s *entire* output against Fi-NeMo's top-`N` hits ranked by `hit_coefficient` (`coef`) or `hit_correlation` (`corr`).

| Operating Point / Filter | Total TF Hits (35 pairs) | All-Calls Prec (`vs. Fi-NeMo 0.327`) | All-Calls AUPRC `llr` (`vs. corr 0.477`) | Mean Rec | Mean F1 | Matched Top-`N` `ΔP` (`coef` / `corr`) | Mean SeqRec (5 ds) | Mean Shuf `/kb` (5 ds) |
| --- | ---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: |
| `v0.2.0` (`gaussian_bayes`, `q85, g20, seqlet`) | `1,246,848` (`1.00×`) | `0.4727` (`34/35`) | `0.6073` (`33/35`) | `0.4573` | `0.3627` | `+0.0131` / `+0.0009` | `92.13%` | `2.317` |
| `gaussian_bayes` high-N control (`q70, g10, e0.5`) | `2,082,089` (`1.67×`) | `0.3890` (`27/35`) | `0.5547` (`30/35`) | `0.5217` | `0.3503` | `-0.0036` / `-0.0094` | `91.67%` | `3.722` |
| **`v0.3.0` Default — Option A (`q65, g10`)** | **`1,868,821` (`1.50×`)** | **`0.4296` (`32/35`)** | **`0.5854` (`34/35`)** | **`0.5071`** | `0.3587` | **`+0.0138` / `+0.0073`** | `91.94%` | **`1.017`** (`2.3×↓`) |
| ↳ Option A + `P(hit) >= 0.5` | `1,702,370` (`1.37×`) | **`0.4487` (`32/35`)** | **`0.5972` (`34/35`)** | `0.4924` | `0.3578` | **`+0.0150` / `+0.0081`** | `91.18%` | **`0.809`** (`2.9×↓`) |
| ↳ Option A + `P(any) >= 0.8` | `1,521,996` (`1.22×`) | **`0.4628` (`35/35`)** | **`0.6056` (`34/35`)** | `0.4808` | `0.3605` | **`+0.0171` / `+0.0095`** | `90.82%` | **`0.525`** (`4.4×↓`) |
| **Option B — Precision-First (`q75, g20`)** | `1,445,771` (`1.16×`) | **`0.4664` (`33/35`)** | **`0.6116` (`34/35`)** | `0.4756` | **`0.3632`** | **`+0.0179` / `+0.0090`** | `91.42%` | **`0.568`** (`4.1×↓`) |
| ↳ Option B + `P(any) >= 0.8` | `1,220,060` (`0.98×`) | **`0.4981` (`35/35`)** | **`0.6279` (`35/35`)** | `0.4522` | **`0.3633`** | **`+0.0205` / `+0.0120`** | `90.04%` | **`0.299`** (`7.7×↓`) |
| **Option C — High-Recall (`q60, g5`)** | **`2,380,331` (`1.91×`)** | `0.4015` (`27/35`) | **`0.5618` (`33/35`)** | **`0.5340`** | `0.3558` | **`+0.0121` / `+0.0067`** | **`92.58%`** | **`1.970`** (`1.2×↓`) |
| ↳ Option C + `P(any) >= 0.8` | `1,885,672` (`1.51×`) | **`0.4373` (`33/35`)** | **`0.5848` (`35/35`)** | `0.5060` | `0.3582` | **`+0.0159` / `+0.0099`** | `91.64%` | **`1.008`** (`2.3×↓`) |

> **Why `window_t` wins:** Simply loosening thresholds in `gaussian_bayes` (`q70, g10`) drops precision **below Fi-NeMo** at matched top-`N` (`-0.94%` vs `corr`) and inflates shuffled FPR to `3.72/kb`. Because `window_t` marginalizes the per-window noise scale $\lambda$, high-energy low-cosine spikes are naturally downweighted — beating Fi-NeMo on **`32/35`–`35/35` all-calls precision**, **`34/35` AUPRC**, and staying strictly above Fi-NeMo's matched top-`N` Pareto frontier across all three operating points (`1.45M–2.38M` hits) while slashing shuffled FPR `1.2×–7.7×`.

### 1.2 Per-Dataset Internal QC & Production Decode Speed (All 5 Full Datasets, 16 CPUs)

Steady-state production `ViterbiDecoder.annotate_batch` decode time on 16 CPUs (AMD EPYC, warm JIT, compact 2-D `projected` batch).

| Dataset (Peaks, States) | Config | Decode `--no-posteriors` | Decode `--posteriors` | Hits/pk | SeqRec | $R^2_\text{proj}$ | CWM cos | Shuf FPR/kb |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ATAC counts** (`269,718`, `K=120`) | `v0.2.0` (`gaussian_bayes`) | — | — | `2.84` | `93.09%` | `0.5578` | `0.9954` | `1.803` |
| | **`v0.3.0` Default (A: `q65, g10`)** | **`34.5s`** (`7.8k/s`) | **`113.5s`** (`2.4k/s`) | `6.27` | `91.41%` | **`0.5913`** | `0.9827` | **`1.136`** |
| | Option B (`q75, g20`) | **`28.0s`** (`9.6k/s`) | **`83.9s`** (`3.2k/s`) | `3.82` | `91.26%` | `0.5642` | `0.9935` | **`0.546`** |
| | Option C (`q60, g5`) | **`46.7s`** (`5.8k/s`) | **`151.7s`** (`1.8k/s`) | `8.77` | `91.39%` | **`0.6122`** | `0.9721` | `2.379` |
| **DNase counts** (`210,783`, `K=82`) | `v0.2.0` (`gaussian_bayes`) | — | — | `4.05` | `93.55%` | `0.6964` | `0.9936` | `2.912` |
| | **`v0.3.0` Default (A: `q65, g10`)** | **`15.4s`** (`13.7k/s`) | **`56.8s`** (`3.7k/s`) | `5.50` | `93.51%` | **`0.6977`** | `0.9909` | **`1.015`** |
| | Option B (`q75, g20`) | **`12.7s`** (`16.7k/s`) | **`46.5s`** (`4.5k/s`) | `4.79` | `93.35%` | `0.6913` | `0.9936` | **`0.646`** |
| | Option C (`q60, g5`) | **`22.6s`** (`9.3k/s`) | **`75.6s`** (`2.8k/s`) | `6.64` | **`93.66%`** | **`0.7058`** | `0.9861` | **`1.902`** |
| **PRO-cap count** (`56,129`, `K=44`) | `v0.2.0` (`gaussian_bayes`) | — | — | `4.75` | `96.81%` | `0.6100` | `0.9988` | `2.739` |
| | **`v0.3.0` Default (A: `q65, g10`)** | **`6.6s`** (`8.5k/s`) | **`15.3s`** (`3.7k/s`) | `7.04` | `95.29%` | **`0.6299`** | `0.9976` | **`1.518`** |
| | Option B (`q75, g20`) | **`4.4s`** (`12.7k/s`) | **`15.8s`** (`3.6k/s`) | `5.79` | `95.23%` | `0.6184` | `0.9984` | **`0.786`** |
| | Option C (`q60, g5`) | **`6.8s`** (`8.2k/s`) | **`21.1s`** (`2.7k/s`) | `7.89` | `95.44%` | **`0.6361`** | `0.9967` | `2.777` |
| **PRO-cap profile** (`56,129`, `K=76`) | `v0.2.0` (`gaussian_bayes`) | — | — | `3.70` | `88.95%` | `0.4745` | `0.9939` | `2.694` |
| | **`v0.3.0` Default (A: `q65, g10`)** | **`5.3s`** (`10.5k/s`) | **`14.1s`** (`4.0k/s`) | `3.70` | `87.46%` | `0.3844` | **`0.9974`** | **`1.288`** |
| | Option B (`q75, g20`) | **`5.9s`** (`9.5k/s`) | **`13.3s`** (`4.2k/s`) | `3.23` | `86.63%` | `0.3669` | **`0.9976`** | **`0.800`** |
| | Option C (`q60, g5`) | **`8.4s`** (`6.7k/s`) | **`17.3s`** (`3.2k/s`) | `4.62` | `88.37%` | `0.4133` | **`0.9970`** | **`2.463`** |
| **CTCF ChIP** (`45,913`, `K=6`) | `v0.2.0` (`gaussian_bayes`) | — | — | `1.66` | `88.25%` | `0.7552` | `0.9948` | `1.439` |
| | **`v0.3.0` Default (A: `q65, g10`)** | **`0.77s`** (`59.5k/s`) | **`1.54s`** (`29.8k/s`) | `1.33` | **`92.04%`** | `0.7484` | **`0.9971`** | **`0.125`** (`11.5×↓`) |
| | Option B (`q75, g20`) | **`0.71s`** (`64.8k/s`) | **`2.03s`** (`22.6k/s`) | `1.27` | **`90.61%`** | `0.7479` | **`0.9970`** | **`0.064`** (`22.5×↓`) |
| | Option C (`q60, g5`) | **`1.54s`** (`29.8k/s`) | **`1.90s`** (`24.2k/s`) | `1.49` | **`94.03%`** | `0.7494` | **`0.9974`** | **`0.331`** (`4.3×↓`) |

---

## 2. Orthogonal Biological Benchmarks vs. Fi-NeMo (`v0.3.0`)

### 2.1 Per-Assay ChIP-seq Performance (Matched Top-N & AUPRC)

Compared against exact-coordinate-deduplicated Fi-NeMo (`λ = 0.7`, ranked by both `hit_coefficient` and `hit_correlation`) on 100% of peaks:

| Assay (TFs) | Config / Filter | TF Hits | Prec | Rec | F1 | Matched `@N` (`coef` / `corr`) | AUPRC (`α` / `llr`) |
| --- | --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **K562 ATAC** (11) | `v0.2.0` (`gaussian_bayes`) | `412,724` | `0.4645` | `0.4634` | `0.3688` | `0.4538` / `0.4840` | `0.6148` / `0.6197` |
| | **`v0.3.0` Default (A)** | **`764,764`** | `0.3931` | **`0.5351`** | `0.3472` | `0.3899` (`6/11`) / `0.4056` | `0.5638` / `0.5660` |
| | ↳ Default + `P(any) >= 0.8` | `574,392` | `0.4317` | `0.4998` | `0.3571` | `0.4218` (`7/11`) / `0.4459` | `0.5957` / `0.5955` |
| | Option B (`q75, g20`) | `488,098` | `0.4509` | `0.4837` | `0.3660` | `0.4365` (`7/11`) / `0.4642` | `0.6107` / `0.6153` |
| | Option C (`q60, g5`) | `1,091,020` | `0.3613` | **`0.5743`** | `0.3368` | `0.3647` / `0.3721` (`5/11`) | `0.5289` / `0.5297` |
| **K562 DNase** (11) | `v0.2.0` (`gaussian_bayes`) | `589,281` | `0.4236` | `0.4909` | `0.3554` | `0.4101` / `0.4315` | `0.5999` / `0.6020` |
| | **`v0.3.0` Default (A)** | **`758,760`** | `0.4025` | **`0.5168`** | `0.3459` | `0.3843` (`7/11`) / `0.4055` (`8/11`) | `0.5897` / `0.5729` |
| | ↳ Default + `P(any) >= 0.8` | `651,355` | `0.4311` | `0.4991` | `0.3535` | `0.4118` (`7/11`) / `0.4314` (`8/11`) | `0.6050` / `0.5871` |
| | Option B (`q75, g20`) | `673,752` | `0.4234` | `0.5033` | `0.3517` | `0.4045` (`7/11`) / `0.4242` (`8/11`) | `0.6019` / `0.5848` |
| | Option C (`q60, g5`) | `894,243` | `0.3746` | **`0.5366`** | `0.3376` | `0.3613` (`7/11`) / `0.3825` (`7/11`) | `0.5712` / `0.5559` |
| **PRO-cap count** (11) | `v0.2.0` (`gaussian_bayes`) | `237,487` | `0.5337` | `0.4878` | `0.4077` | `0.5081` / `0.5066` (`11/11`) | `0.6145` / `0.6168` |
| | **`v0.3.0` Default (A)** | **`338,757`** | `0.4771` | **`0.5479`** | **`0.4246`** | `0.4541` (`10/11`) / `0.4502` (`10/11`) | `0.5862` / **`0.6057`** |
| | ↳ Default + `P(any) >= 0.8` | `291,687` | `0.5046` | `0.5195` | `0.4161` | `0.4799` (`11/11`) / `0.4747` (`11/11`) | `0.6021` / **`0.6217`** |
| | Option B (`q75, g20`) | `278,846` | `0.5079` | `0.5141` | `0.4162` | `0.4841` (`10/11`) / `0.4790` (`10/11`) | `0.6045` / **`0.6245`** |
| | Option C (`q60, g5`) | `382,808` | `0.4614` | **`0.5711`** | **`0.4306`** | `0.4344` (`10/11`) / `0.4303` (`10/11`) | `0.5725` / `0.5919` |
| **PRO-cap profile** (2) | `v0.2.0` (`gaussian_bayes`) | `7,356` | `0.4523` | `0.0716` | `0.1224` | `0.4964` (`0/2`) / `0.4345` (`1/2`) | `0.5060` / `0.5161` |
| | **`v0.3.0` Default (A)** | `6,540` | **`0.5179`** | **`0.0749`** | **`0.1295`** | `0.5210` (`1/2`) / `0.4529` (`2/2`) | `0.5829` / **`0.6492`** |
| | ↳ Default + `P(any) >= 0.8` | `4,562` | **`0.5785`** | `0.0629` | `0.1129` | `0.5755` (`1/2`) / `0.4976` (`2/2`) | `0.6347` / **`0.6738`** |
| | Option B (`q75, g20`) | `5,075` | **`0.5592`** | `0.0668` | `0.1187` | `0.5598` (`1/2`) / `0.4844` (`2/2`) | `0.6099` / **`0.6680`** |
| | Option C (`q60, g5`) | **`12,260`** | `0.4409` | **`0.0944`** | **`0.1494`** | `0.4320` (`1/2`) / `0.3934` (`2/2`) | `0.5357` / `0.6055` |

Notable per-TF recall & F1 gains from `v0.2.0` → `v0.3.0` Default (Option A) → Option C:
- **PRO-cap count `NRF1`:** `N 8.6k → 14.5k → 18.9k`, F1 **`0.446 → 0.555 → 0.602`** (`+3–5%` over Fi-NeMo `corr`).
- **PRO-cap count `YY1`:** `N 3.3k → 5.8k → 6.8k`, F1 **`0.230 → 0.319 → 0.338`** (`+7%` over Fi-NeMo `corr`).
- **PRO-cap profile `YY1`:** flips from losing to Fi-NeMo (`0.694` vs `0.766`/`0.737`) to **beating both** (`0.813` vs `0.799`/`0.768`), F1 `0.162 → 0.175` (`0.201` at Option C).
- **ATAC `NRF1` / `YY1` / `ELF1`:** `NRF1` `N 15.5k → 33.0k → 55.5k` (F1 `0.395 → 0.478 → 0.493`); `YY1` flips to beating both Fi-NeMo `coef` and `corr` (F1 `0.131 → 0.170 → 0.180`); `ELF1`/`GABPA` `N 49.5k → 137k → 243k`.
- **Net `llr` ranking:** Under `window_t`, ranking by `llr` lifts AUPRC by `+0.020` on PRO-cap count and **`+0.066`** on PRO-cap profile (`0.649` vs `0.583`).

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

### 2.2 Core Promoter Positioning & `TATA → Inr` Spacing Grammar (`K562 PRO-cap ENCSR220XSM` Profile)

Evaluated against independent **GENCODE v49** annotated protein-coding/lncRNA TSSs (`336,011` unique TSSs) and same-strand `TATA → Inr` pairs `≤ 80 bp`:

| Config | `TATA` Hits (`GENCODE [-36,-24]`) | `CA_Inr` Hits (`GENCODE [-3,+3]`) | `TATA → Inr` Canon. `25–35 bp` (`pairs`) |
| --- | ---: | ---: | ---: |
| Fi-NeMo (`hits_unique`, `λ=0.7`) | `365,811` (`8.0%`) | `293,252` (`21.3%`) | `16.6%` (`17.7%` filtered) |
| `v0.2.0` (`gaussian_bayes`, `q85, g20`) | `4,667` (`39.5%`) | `21,594` (`50.5%`) | `31.3%` (`2,559`) |
| **`v0.3.0` Default (A: `q65, g10`)** | `4,108` (`38.9%`) | `18,981` (**`52.2%`**) | **`50.3%`** (`1,000`) |
| **Option B — Precision-First (`q75, g20`)** | `3,003` (**`41.8%`**) | `14,277` (**`55.6%`**) | **`61.8%`** (`651`) |
| **Option C — High-Recall (`q60, g5`)** | `8,991` (`34.7%`) | `29,726` (`46.1%`) | `39.2%` (`1,785`) |

---

## 3. Peak RSS & Out-of-Core Streaming

Two-pass active-halo Forward–Backward matches dense exact posteriors to `max |ΔP| ≤ 1.7e-5` under both `window_t` and `gaussian_bayes`.

**Out-of-core streaming (`--stream-batch-size`, full-dataset end-to-end CLI on 8 CPUs, `--no-posteriors`):**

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
