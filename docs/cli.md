# CLI Reference

`hmmmph` provides two subcommands:

- `hmmmph annotate` — calibrate the semi-Markov HMM from TF-MoDISco seqlets and attribution maps, then decode non-overlapping motif instances.
- `hmmmph report` — generate a self-contained HTML QC report (plus optional companion TSVs and hit-centered BigWig/`.npz` signal metaplots).

---

## `hmmmph annotate`

### Recommended Presets

1. **Default pick** (`gaussian_bayes` + `projected` + `two_state`): best precision, sharpest assay signal metaplots, highest CWM cosine similarity, **4–6× lower shuffled-null FPR (<1 hit/kb)**, and works with both `.npz` arrays and contribution BigWigs (`--attr-bw` + `--fasta`).
   ```bash
   # From .npz attributions + OHE
   hmmmph annotate \
     --motifs motifs.h5 \
     --attr attr.npz \
     --ohe ohe.npz \
     --crop-width 1000 \
     --output hits.tsv \
     --workers 8 --chunk-size 250 --verbose

   # Directly from contribution score BigWig + FASTA + peak BED
   hmmmph annotate \
     --motifs motifs.h5 \
     --attr-bw contrib.bigWig \
     --fasta hg38.fa \
     --regions-bed peaks.narrowPeak.gz --region-width 2114 --crop-width 1000 \
     --output hits.tsv \
     --output-genomic hits_unique.tsv.gz --output-bed hits_unique.bed.gz \
     --workers 8 --chunk-size 250 --verbose
   ```
   > **Note on overlap-averaged contribution BigWigs:** On non-overlapping peaks, `--attr-bw` is bit-for-bit identical to `.npz` in `projected` mode and loads ~3.6× faster. On assays with heavily overlapping peak windows whose BigWig was built by averaging full 2,114 bp windows base-by-base, peak interiors can be diluted by neighboring outer flanks; prefer `.npz` inputs if maximum recall on dense overlapping peaks is critical.

2. **Hybrid projected + hypothetical mode** (`gaussian_bayes` + `hybrid` + `two_state`): add `--attr-mode hybrid` with dense 4-channel hypothetical `.npz` inputs to also maximize hypothetical $R^2$.
   ```bash
   hmmmph annotate \
     --motifs motifs.h5 \
     --attr attr.npz \
     --ohe ohe.npz \
     --attr-mode hybrid \
     --output hits_hybrid.tsv \
     --workers 8 --chunk-size 250 --verbose
   ```

3. **Posterior confidence scoring, filtering & MEA decoding (`--posteriors`, `--decode-mode posterior`):** compute exact semi-Markov Forward–Backward posteriors (`posterior_prob` and `motif_occupancy`) for every hit, optionally filter MAP calls (`--min-occupancy` / `--min-posterior`), or switch directly to exact Maximum Expected Accuracy posterior decoding (`--decode-mode posterior`) to rescue split-mass palindrome/paralog sites or smoothly trade precision for recall via `--posterior-threshold`:
   ```bash
   # MAP Viterbi with posterior confidence filtering
   hmmmph annotate \
     --motifs motifs.h5 \
     --attr-bw contrib.bigWig --fasta hg38.fa --regions-bed regions.bed.gz \
     --posteriors --min-occupancy 0.8 \
     --output hits_post.tsv \
     --workers 8 --verbose

   # Exact segment-MEA posterior decoding (max precision / AUPRC / lowest shuffled-null FPR)
   hmmmph annotate \
     --motifs motifs.h5 \
     --attr-bw contrib.bigWig --fasta hg38.fa --regions-bed regions.bed.gz \
     --decode-mode posterior --posterior-mode segment --posterior-threshold 0.5 \
     --output hits_mea_seg.tsv \
     --workers 8 --verbose

   # Exact occupancy-guided MEA posterior decoding + sublinear seqlet weighting (max multi-TF F1/recall)
   hmmmph annotate \
     --motifs motifs.h5 \
     --attr-bw contrib.bigWig --fasta hg38.fa --regions-bed regions.bed.gz \
     --decode-mode posterior --posterior-mode occupancy --posterior-threshold 0.4 \
     --seqlet-exponent 0.5 \
     --output hits_mea_occ.tsv \
     --workers 8 --verbose
   ```

4. **Multi-TF prior rebalancing (`--seqlet-exponent 0.5`):** dampens the transition-prior advantage of dominant high-seqlet motifs (e.g., `GATA1`, `SP1`) relative to moderate-count TFs (e.g., `NRF1`, `CREB1`, `YY1`, `CTCF` in PRO-cap), improving multi-TF ChIP-seq F1 and lowering shuffled-null FPR at zero runtime cost.

5. **Excluding low-SNR repeat elements:** raise `--min-snr` (e.g., `--min-snr 0.25`) to filter out weak, flanking repeat patterns (such as Alu copies) while retaining active core TFs and transcribed elements.

### Choosing a Decoding Mode & Key Alternatives

| Mode / Flags | Best For | Compared to `v0.2.0` Default |
| --- | --- | --- |
| **Default** (`--decode-mode viterbi`, `--seq-weight 0.4`, `--alpha-prior half_normal`) | Everyday large-scale annotation; best speed–accuracy balance (`2k–16k seq/s` on 4 CPUs). | Baseline (`0.000/kb` zero FPR; `+0.2–1.7%` seqlet recall and `+1.8–2.0%` ChIP recall over `v0.1.0`). |
| **Segment MEA** (`--decode-mode posterior --posterior-mode segment --posterior-threshold 0.5`) | **Highest precision, lowest shuffled-null FPR, clean single-motif identity** (variant fine-mapping, motif-pair grammar/spacing, noisy peaks). | Cuts shuffled-null FPR `-4%` to `-11%`, raises ChIP precision `+0.8–2.0%` & AUPRC `+0.003–0.014`, adds posterior columns (`~3–4.5×` slower; drops split-mass palindromes with individual $P \le 0.5$). |
| **Occupancy MEA** (`--decode-mode posterior --posterior-mode occupancy --posterior-threshold 0.4`) | **Maximum recall, F1, and $R^2$**, especially on **palindromic or paralog-rich libraries** (`NRF1`, `CREB1`, `ELF1`/`GABPA`). | Rescues split-mass sites (`+0.4–1.0%` ChIP recall, `+0.6%` CTCF seqlet recall, `+0.9–2.2%` `NRF1` F1), adds posterior columns (`~3.2–5.7×` slower; slightly higher null FPR `+2–6%`). |
| **Sublinear seqlet prior** (`--seqlet-exponent 0.5`) | Rebalancing dominant (`GATA1`/`SP1`) vs. moderate-count (`NRF1`/`CREB1`/`YY1`/`CTCF`) TFs on multi-TF chromatin assays. | Higher multi-TF ChIP F1 and slightly lower null FPR at `0%` runtime cost (trades ~1% exact TF-MoDISco sub-variant ID match). |
| **Density & legacy tuning** (`--expected-gap`, `--active-bg-quantile`, `--alpha-prior seqlet --seq-weight 0.25`) | Tuning overall call sparsity or reproducing `v0.1.0` calls. | Raise `--expected-gap` (e.g. `50–100`) or `--active-bg-quantile` (e.g. `90`) for sparser calls; pass `--alpha-prior seqlet --seq-weight 0.25` to match `v0.1.0` defaults. |

### Required Arguments

Provide `--motifs`, `--output`, and **either** `--attr` + `--ohe` **or** `--attr-bw` + `--fasta` + `--regions-bed`/`--regions-npz`:

| Flag | Description |
| --- | --- |
| `--motifs MOTIFS_H5` | TF-MoDISco HDF5 file (`pos_patterns`, `neg_patterns`). |
| `--attr ATTR_NPZ` | Attribution maps `.npz`, shape `(n, 4, N)` (pair with `--ohe`; dense hypothetical for `hybrid`/`hypothetical`, or projected for `projected`). |
| `--ohe OHE_NPZ` | One-hot encoded sequences `.npz`, shape `(n, 4, N)` (`A, C, G, T`; pair with `--attr`). |
| `--attr-bw ATTR_BW` | Scalar contribution score BigWig (pair with `--fasta` and `--regions-bed` or `--regions-npz`; requires `--attr-mode projected`). |
| `--fasta GENOME_FA` | Reference genome FASTA (pair with `--attr-bw`; uses `<fasta>.fai` index if present, or scans once in memory). |
| `--output OUT_TSV` | Output annotation TSV path (plain or `.tsv.gz`). |

### Dataset Slicing & Performance

| Flag | Default | Description |
| --- | --- | --- |
| `--pattern-groups GROUP [...]` | `pos_patterns neg_patterns` | HDF5 groups to load motifs from. |
| `--indices IDX [...]` | `None` | Annotate a specific subset of 0-based sequence indices. |
| `--max-sequences N` | `None` | Cap leading sequences loaded from `--attr`/`--ohe`. |
| `--crop-width W` | `None` | Central crop width (e.g., `1000` for 2,114 bp BPNet windows matching TF-MoDISco seqlets). |
| `--workers N` | `1` | Shared-memory worker threads (GIL-free Numba + single-threaded OpenBLAS per worker). |
| `--chunk-size N` | `None` (auto) | Sequences per worker task (auto-sized `32–256` when `--workers > 1` for minibatch SGEMM and load balancing). |
| `--stream-batch-size N` | `0` (disabled) | Opt-in out-of-core I/O batch size (sequences held in RAM at once while streaming `.npz` or BigWig inputs and writing `--output` incrementally with exact zero-drift calibration). Default `0` loads all sequences into memory for minimum single-pass runtime; pass e.g. `65536` (~1.1 GiB RSS) or `16384` (~0.6 GiB RSS) for genome-scale (>300k–3M regions) or memory-constrained runs. |
| `--verbose` | `False` | Print progress bar, stage timings, and peak RSS. |

### Emission, Background & Transition Model

| Flag | Default | Description |
| --- | --- | --- |
| `--emission-model` | `gaussian_bayes` | `gaussian_bayes` (shared-variance marginalized truncated-normal $\alpha > 0$), `student_t` (heavy-tailed Log-Normal $\alpha > 0$), or `gaussian` (legacy plug-in MLE). |
| `--attr-mode` | `projected` | `projected` (default: OHE-masked `contrib_scores`, compatible with `--attr-bw`), `hybrid` (projected + 4-channel `hypothetical_contribs`), or `hypothetical`. |
| `--hybrid-proj-weight W` | `0.5` | Weight on the projected channel in `--attr-mode hybrid`. |
| `--background-model` | `two_state` | `two_state` (`bg_quiet` + sticky `bg_active`) or `single`. |
| `--active-bg-quantile Q` | `85.0` | Upper quantile of background window variance calibrating `bg_active`; raise to call fewer, stronger hits. |
| `--active-bg-floor-frac FRAC` | `0.25` | Minimum `bg_active` variance floor relative to median seqlet residual variance (prevents sparse single-TF ChIP-seq flanks from collapsing active scale). |
| `--student-t-df NU` | `4.0` | Degrees of freedom for `--emission-model student_t`. |
| `--revcomp` / `--no-revcomp` | `--revcomp` | Include reverse-complement motif states. |
| `--prior-mode` | `seqlet` | `seqlet` (smoothed TF-MoDISco seqlet counts) or `uniform`. |
| `--seqlet-exponent EXP` | `1.0` | Power exponent on smoothed seqlet counts under `--prior-mode seqlet` (use e.g. `0.5` for sublinear multi-TF rebalancing). |
| `--expected-gap BP` | `20.0` | Expected background bp between motif hits (sets total transition mass `1 / expected_gap`). |
| `--length-neutral-transitions` / `--no-length-neutral-transitions` | enabled | Compensate geometric background self-transition cost across motif lengths. |
| `--seq-weight W` | `0.4` | Weight on sequence log-likelihood ratio vs. attribution log-likelihood. |
| `--seq-weight-cap-len BP` | `10.0` | Cap sequence LLR scaling for motifs longer than `BP` (`0` disables). |
| `--pwm-pseudocount C` | `1.0` | Dirichlet pseudocount for PWM smoothing. |
| `--uniform-bg-freqs` | `False` | Use uniform `0.25` base frequencies instead of empirical `--ohe` frequencies. |
| `--min-alpha A` | `0.0` | Minimum allowed amplitude enforced inside emission scoring. |
| `--keep-negative-alpha` | `False` | Allow $\alpha \le 0$ placements during decoding (disallowed by default). |
| `--sigma2-floor-frac FRAC` | `1.0` | Legacy `--emission-model gaussian` variance floor relative to `sigma2_bg`. |
| `--posteriors` / `--no-posteriors` | `--no-posteriors` | Run exact semi-Markov forward–backward inference to append `posterior_prob` and `motif_occupancy` columns to output TSVs (and summarize them in `hmmmph report`). |
| `--min-posterior PROB` | `0.0` | Retain only hits with exact `posterior_prob >= PROB` in `[0, 1]`. Values `> 0` automatically enable `--posteriors`. |
| `--min-occupancy PROB` | `0.0` | Retain only hits with mean any-motif occupancy `motif_occupancy >= PROB` in `[0, 1]` (preserves paralog/shift-ambiguous strong sites while filtering background noise). Values `> 0` automatically enable `--posteriors`. |
| `--decode-mode MODE` | `viterbi` | `viterbi` (exact semi-Markov MAP decoding) or `posterior` (exact semi-Markov Maximum Expected Accuracy decoding over Forward–Backward posteriors; automatically outputs `posterior_prob` and `motif_occupancy`). |
| `--posterior-mode MODE` | `occupancy` | MEA objective when `--decode-mode posterior`: `occupancy` (occupancy-guided MEA rescuing split-mass palindrome/paralog sites) or `segment` (exact segment-MEA maximizing $\sum (P(m, s) - \tau)$). |
| `--posterior-threshold TAU` | `0.4` | Posterior probability cutoff in `(0, 1)` for `--decode-mode posterior` (lower increases recall; higher increases precision). |
| `--alpha-prior MODE` | `half_normal` | Amplitude prior for `gaussian_bayes`: `half_normal` (default: zero-centered half-normal with RMS scale $\sqrt{\mu_m^2 + \tau_m^2}$, improving recall on moderate-amplitude sites while preserving `0/kb` zero-attribution FPR) or `seqlet` (truncated normal centered at seqlet median $\mu_m$). |

### Motif Trimming & Quality Filters

| Flag | Default | Description |
| --- | --- | --- |
| `--decode-cwm-trim-threshold FRAC` | `0.3` | Trim padded TF-MoDISco flanks to CWM/contrib support before filtering & decoding (`0.0` disables). |
| `--sigma2-cwm-trim-threshold FRAC` | `None` | Optional override for `sigma2` calibration trimming only. |
| `--min-snr VAL` | `0.05` | Drop motifs with $\|F\|_F^2 / (4 L \sigma^2)$ below threshold (raise to e.g. `0.25` to drop low-SNR repeats). |
| `--min-mean-ic BITS` | `0.4` | Drop low-IC diffuse patterns by trimmed mean PWM IC (`0` disables). |
| `--min-seqlet-cosine VAL` | `0.4` | Drop incoherent clusters by median per-seqlet cosine similarity to the motif CWM (`0` disables). |
| `--min-informative-cols N` | `0` | Require at least `N` columns above `--informative-ic-threshold`. |
| `--informative-ic-threshold BITS` | `0.5` | Column IC threshold used with `--min-informative-cols`. |

### Genomic Coordinate Export & Overlapping-Peak Deduplication

Pass `--regions-npz` or `--regions-bed` alongside `--output-genomic` and/or `--output-bed` to emit 0-based half-open genomic coordinates (plain or `.gz`), with automatic overlapping-peak deduplication:

| Flag | Default | Description |
| --- | --- | --- |
| `--regions-npz REGIONS_NPZ` | `None` | Fi-NeMo `regions.npz` providing `(chr, start)` anchors (and optional `peak_name`). |
| `--regions-bed REGIONS_BED` | `None` | BED or `narrowPeak(.gz)` providing `(chr, start)` anchors (and col 4 `peak_name`). |
| `--region-width W` | `None` | Optional width (e.g., `2114`) to center summit-based `--regions-bed` intervals around peak summits. |
| `--crop-offset BP` | auto-inferred | Offset from region start to annotation window start (inferred from `--attr` + `--crop-width` when omitted). |
| `--output-genomic PATH` | `None` | Write genomic TSV (plain or `.tsv.gz`): `chr, start, end, motif_name, strand, alpha, log_score, sequence_id, rel_start, rel_end, peak_name` (plus `posterior_prob, motif_occupancy` when posteriors are enabled). |
| `--output-bed PATH` | `None` | Write UCSC BED6 (plain or `.bed.gz`): `chr, start, end, motif_name, score (0..1000), strand`. |
| `--deduplicate MODE` | `exact` | Deduplication across overlapping peaks: `exact` (unique `(chr, start, end, motif, strand)`, Fi-NeMo `hits_unique` semantics), `same_motif`, `any_overlap` (0% genome-wide overlap), or `none`. |

### Output Format (`annotations.tsv`)

Tab-separated file (plain or `.gz`) with one row per called motif instance (sequences with zero hits are omitted):

```text
sequence_id	motif_name	strand	start	end	alpha	log_score
```

When `--posteriors`, `--min-posterior > 0`, `--min-occupancy > 0`, or `--decode-mode posterior` is enabled, two additional columns are appended:

```text
sequence_id	motif_name	strand	start	end	alpha	log_score	posterior_prob	motif_occupancy
```

- `sequence_id`: 0-based index of the sequence in `--attr`/`--ohe` (matching original indices if `--indices` was passed).
- `motif_name`: canonical TF-MoDISco pattern name (e.g., `pos_pattern_0`, `neg_pattern_1`).
- `strand`: `+` (forward) or `-` (reverse complement).
- `start`, `end`: 0-based half-open `[start, end)` coordinates within the decoded (possibly cropped) window.
- `alpha`: estimated motif amplitude ($\alpha > 0$).
- `log_score`: motif emission log-likelihood at `[start, end)`.
- `posterior_prob` *(optional)*: exact semi-Markov segment posterior $P(\text{motif } m \text{ at } [start, end) \mid X, S) \in [0, 1]$.
- `motif_occupancy` *(optional)*: mean per-position any-motif posterior occupancy across $[start, end)$ in $[\text{posterior\_prob}, 1]$.

---

## `hmmmph report`

### Usage Examples

```bash
# Minimal report (hit vs. seqlet counts, logos, alpha & hit-density histograms, co-occurrence)
hmmmph report \
  --annotations annotations.tsv \
  --motifs motifs.h5 \
  --output report.html

# Full QC report + stranded BigWig metaplots (PRO-cap / ChIP-seq / ChIP-nexus) + companion TSVs
hmmmph report \
  --annotations annotations.tsv \
  --motifs motifs.h5 \
  --attr attr.npz --ohe ohe.npz --crop-width 1000 \
  --signal-plus sample_pl.bigWig --signal-minus sample_mn.bigWig \
  --regions-npz regions.npz \
  --signal-label "PRO-cap signal" --metaplot-flank 100 \
  --tsv-dir report_tsvs/ \
  --output report_procap.html

# Full QC report + unstranded ATAC-seq/DNase-seq BigWig metaplots
hmmmph report \
  --annotations annotations.tsv \
  --motifs motifs.h5 \
  --attr attr.npz --ohe ohe.npz \
  --signal sample_atac.bigWig --regions-bed peaks.narrowPeak.gz --region-width 2114 \
  --signal-label "ATAC-seq signal" \
  --output report_atac.html
```

### Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--annotations ANNOTATIONS_TSV` | *(required)* | TSV produced by `hmmmph annotate`. |
| `--motifs MOTIFS_H5` | *(required)* | TF-MoDISco HDF5 file used during annotation. |
| `--output REPORT_HTML` | *(required)* | Output self-contained HTML report path. |
| `--attr ATTR_NPZ`, `--ohe OHE_NPZ` | `None` | Enable full attribution & seqlet QC (recall, $R^2$, empirical Hit CWMs, CWM similarity). |
| `--attr-bw ATTR_BW`, `--fasta GENOME_FA` | `None` | Alternative projected-attribution QC directly from a contribution BigWig + FASTA (requires `--regions-bed` or `--regions-npz`). |
| `--n-seqs N` | inferred | Total evaluated sequences (including sequences with 0 hits) when `--attr`/`--ohe` are omitted. |
| `--tsv-dir DIR` | `None` | Write companion `motif_report.tsv` and `motif_occurrences.tsv` tables. |
| `--signal SIGNAL_BW` | `None` | Unstranded BigWig (ATAC-seq, DNase-seq) for metaplots. |
| `--signal-plus PLUS_BW`, `--signal-minus MINUS_BW` | `None` | Stranded BigWig pair (PRO-cap, PRO-seq, CAGE, ChIP-seq, ChIP-nexus) for sense/antisense metaplots. |
| `--signal-npz SIGNAL_NPZ` (`--signal-npz-key KEY`) | `None` | Pre-extracted signal array `(n, N)` / `(n, 1, N)` (unstranded) or `(n, 2, N)` (stranded). |
| `--regions-npz REGIONS_NPZ` | `None` | Fi-NeMo `regions.npz` providing `(chr, start)` genomic anchors for BigWig metaplots. |
| `--regions-bed REGIONS_BED` (`--region-width W`) | `None` | BED / `narrowPeak(.gz)` genomic anchors (optional `--region-width` centers on peak summits). |
| `--crop-offset BP` | auto-inferred | Base-pair offset from region start to annotation window start (inferred from `--attr` + `--crop-width` when omitted). |
| `--seqlet-offset BP` | `None` | Base-pair offset added to TF-MoDISco seqlet coordinates to align with the evaluated window (e.g., `250` for 500 bp ChromBPNet seqlets in 1,000 bp peaks; mutually exclusive with `--seqlet-window`). |
| `--seqlet-window BP` | `None` | Centered TF-MoDISco seqlet window width in bp (e.g., `500` for ChromBPNet ATAC/DNase or `400` for BPNet TF ChIP-seq); sets offset to `(eval_window - seqlet_window) // 2`. |
| `--metaplot-flank BP` | `100` | Half-window flank around each hit center. |
| `--metaplot-max-hits N` | `5000` | Max hits sampled per motif for metaplot aggregation. |
| `--signal-label LABEL` | `None` | Y-axis label on metaplot figures. |
| `--workers N` | `4` | Threads used for BigWig metaplot I/O via `figwig`. |

Dataset slicing flags (`--pattern-groups`, `--indices`, `--max-sequences`, `--crop-width`, `--decode-cwm-trim-threshold`, `--verbose`) match `hmmmph annotate`.
