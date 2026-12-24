# Interpreting `hmmmph report`

`hmmmph report` builds a self-contained HTML QC report (plus optional companion TSVs via `--tsv-dir`) modeled on Fi-NeMo's diagnostic workflow, with added attribution reconstruction and hit-centered signal metaplots.

---

## Overview & Global QC Cards

When `--attr` + `--ohe` (or `--attr-bw` + `--fasta` + `--regions-bed`/`--regions-npz`) are supplied, the top summary strip displays seven QC cards:

### 1. Hit Counts & Sequence Coverage
- **Total motif hits** & **hits / seq:** total annotations parsed from `--annotations` divided by total evaluated sequences.
- **Sequences with ≥1 hit:** count and percentage of evaluated sequences containing at least one called motif.
- **TF-MoDISco seqlets** & **hits / seqlets:** total seqlets in `--motifs` (across evaluated sequences) and the overall expansion ratio of called hits relative to seqlets.

### 2. Seqlet Recall (`Seqlet recall`, `Strand`, `Any`)
Computed by `evaluate_seqlet_recall` (`src/hmmmph/eval/metrics.py`). A TF-MoDISco seqlet `[s, e)` is considered overlapped by a called hit if they share at least **`50%` of the shorter interval's length** (minimum `1 bp`):

- **Seqlet recall (main value):** fraction of seqlets overlapped by a hit with the **exact same motif name** (either strand).
- **Strand:** fraction of seqlets overlapped by a hit with the **same motif name AND the same strand** (`+`/`-`). A small gap below `Seqlet recall` is normal for palindromic or near-symmetric motifs (e.g., CREB, E-box, TATA/AT-rich) where `+` and `-` score nearly identically.
- **Any:** fraction of seqlets overlapped by **any called motif hit**, regardless of motif identity or strand.

> **Sub-window TF-MoDISco seqlets (e.g., ENCODE GRAMMAR):**  
> When TF-MoDISco was run on a centered sub-window (such as 500 bp for ChromBPNet ATAC/DNase or 400 bp for BPNet TF ChIP-seq) inside 1,000 bp evaluated peaks, pass `--seqlet-window 500` / `--seqlet-window 400` (or explicit `--seqlet-offset 250` / `300`) so seqlet recall aligns natively with the full-peak annotations.

> **Why can global `Seqlet recall` be noticeably lower than `Any`?**  
> The denominator includes all seqlets from **all patterns** in `--motifs` — including any diffuse/degenerate patterns dropped by quality filters during `hmmmph annotate`. Dropped motifs have `0%` exact-motif recall by definition, while a high **Any** recall (e.g., `98.5%`) confirms that their seqlets are still absorbed by the kept core motifs. Check per-motif recall on individual motif cards to evaluate kept motifs directly.

### 3. Projected $R^2$ (`Projected R²`, `Median seq`, `Hyp R²`)
Computed by `evaluate_reconstruction` (`src/hmmmph/eval/reconstruction.py`) with `refit_alpha=True`:

- **Target:** for **Projected $R^2$**, the observed-base attribution map $Y_\text{proj} = Y_\text{hyp} \odot \text{OHE}$ (`contrib_scores`, nonzero only at the nucleotide actually present at each position). For **Hyp $R^2$**, the full 4-channel hypothetical attribution map $Y_\text{hyp}$.
- **Reconstruction ($\hat{Y}$):** at each called hit `[start, end)`, place that motif's oriented TF-MoDISco template (`contrib_scores` for projected; `mean_hyp_contrib` for hypothetical) scaled by a non-negative least-squares amplitude $c_k \ge 0$ (uncovered background positions are reconstructed as `0`). Refitting $c_k \ge 0$ puts HMMMPH and Fi-NeMo hit placements on an equal footing.
- **Formula (uncentered $R^2$):**
  $$R^2 = 1 - \frac{\sum \|Y - \hat{Y}\|_2^2}{\sum \|Y\|_2^2}$$
- **Projected $R^2$ (main value):** global (micro-averaged) fraction of total projected attribution energy explained across all sequences.
- **Median seq:** median of per-sequence $R^2_\text{proj}$.
- **Interpretation:** higher is better, though $R^2$ will not reach `1.0` because residual flanking/background attribution outside motif spans, filtered/unmodeled patterns, and per-instance deviations from average CWMs remain in the denominator.

### 4. Hit–Seqlet CWM Similarity (`Hit–Seqlet CWM sim`, `Macro`, `Hyp`)
Computed by `evaluate_cwm_similarity`:

- For each motif, averages the actual attribution windows across all called hits (oriented 5'→3') to form an **Empirical Hit CWM**, then computes cosine similarity against the **TF-MoDISco CWM** (`contrib_scores` for projected; `mean_hyp_contrib` for hypothetical).
- **Main value:** hit-count-weighted mean projected cosine similarity across called motifs.
- **Macro:** unweighted mean across all called motifs (sensitive to rare/noisy motifs).
- **Hyp:** hit-count-weighted mean hypothetical cosine similarity.
- Values near `0.95–1.00` indicate that called instances closely match the motif's canonical attribution profile.

### 5. Overlapping Hits & Median Center Offset
- **Overlapping hits:** fraction of called hits overlapping another hit on the same sequence (`0.0%` by construction for semi-Markov Viterbi; useful when comparing against Fi-NeMo or external hit sets).
- **Median offset:** median absolute distance (bp) between matched hit centers and TF-MoDISco seqlet centers (`0.0 bp` indicates exact centering).

### 6. Posterior Confidence (`Mean P(hit)`, `Mean P(any)`) *(when `--posteriors` was enabled)*
When the input `--annotations` TSV includes `posterior_prob` and `motif_occupancy` columns, the motif summary table and per-motif headers automatically display:
- **`Mean P(hit)`:** average exact segment posterior $P(\text{motif } m \text{ at } [start, end) \mid X, S)$ across all calls of motif $m$ (highlighted green at `>= 0.80`, amber at `< 0.50`).
- **`Mean P(any)`:** average per-position any-motif posterior occupancy across $[start, end)$. A motif with moderate `Mean P(hit)` but high `Mean P(any)` (e.g. `0.55` vs `0.97`) indicates strong genuine binding with paralog or shift ambiguity; low values on both indicate borderline background calls.

---

## Global Plots & Per-Motif Cards

- **Hit Count vs. TF-MoDISco Seqlet Count scatter:** log-log comparison with Pearson $r$ and Spearman $\rho$; highlights motifs that overcall or undercall relative to TF-MoDISco abundance.
- **Seqlet Recall vs. Hit–Seqlet CWM Similarity scatter:** quickly spots problematic motifs in the bottom-left quadrant (low recall or degraded empirical CWM).
- **Genome-wide Hit Density & Co-occurrence Heatmap:** per-sequence total hit distribution and pairwise motif co-occurrence matrix across peaks.
- **Per-Motif Cards:**
  - Side-by-side vector SVG **TF-MoDISco CWM** and **Empirical Hit CWM** logos (forward and reverse complement).
  - Amplitude ($\alpha$) and per-sequence hit-count histograms.
  - **Hit-centered signal metaplots** (when BigWig or `--signal-npz` tracks are provided): all hits are oriented 5'→3' in the motif's canonical direction — minus-strand hits are spatially reversed, and for stranded assays (`--signal-plus`/`--signal-minus`) the sense and antisense tracks are swapped so directional transcriptional initiation (e.g., PRO-cap sense/antisense peaks downstream of TATA/Inr) aligns cleanly.

---

## Companion TSVs (`--tsv-dir`)

- **`motif_report.tsv`:** one row per motif with `length`, `num_hits`, `num_seqlets`, `hits_per_seqlet`, `hits_per_seq`, `num_seqs_with_hit`, `strand_pos_frac`, `mean_alpha`, `median_alpha`, `alpha_p25`, `alpha_p75`, `frac_low_alpha`, `seqlet_recall`, `strand_recall`, `any_motif_recall`, `median_center_offset_bp`, `cwm_similarity_proj`, `cwm_similarity_hyp`, and `metaplot_hits_used` (plus `mean_posterior`, `median_posterior`, and `mean_occupancy` when posterior columns are present).
- **`motif_occurrences.tsv`:** sequence × motif matrix of per-sequence hit counts for downstream co-occurrence and regulatory-grammar analyses.
