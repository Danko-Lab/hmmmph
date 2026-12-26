# CLI Reference

`hmmmph` provides two subcommands:

- `hmmmph annotate` — calibrate the semi-Markov HMM, decode non-overlapping Viterbi motif instances, and attach exact Forward–Backward posterior probabilities.
- `hmmmph report` — generate a self-contained HTML QC report with SVG logos, companion TSVs, and optional BigWig/`.npz` metaplots.

---

## `hmmmph annotate`

### Quick Start

```bash
# From .npz attributions + one-hot DNA (emits posterior_prob & motif_occupancy by default)
hmmmph annotate \
  --motifs motifs.h5 \
  --attr attr.npz --ohe ohe.npz --crop-width 1000 \
  --output hits.tsv --workers 8 --verbose

# Directly from a contribution BigWig + FASTA + peak BED (with genomic export)
hmmmph annotate \
  --motifs motifs.h5 \
  --attr-bw contrib.bigWig --fasta hg38.fa \
  --regions-bed peaks.narrowPeak.gz --region-width 2114 --crop-width 1000 \
  --output hits.tsv \
  --output-genomic hits_unique.tsv.gz --output-bed hits_unique.bed.gz \
  --workers 8 --verbose
```

> **Tip — Posterior Filtering:** By default, `hmmmph annotate` outputs **all** Viterbi hits (`--min-posterior 0.0`, `--min-occupancy 0.0`) with exact `posterior_prob` (`P(hit)`) and `motif_occupancy` (`P(any)`) columns so you can filter post-hoc without re-running. For most downstream analyses, filtering at **`posterior_prob >= 0.5`** (or `--min-posterior 0.5` for sharpest single-motif identity and lowest null FPR) or **`motif_occupancy >= 0.8`** (or `--min-occupancy 0.8` for highest ChIP F1 while preserving split-mass palindromes/paralogs) is recommended.

> **Tip (`--attr-bw` vs. `.npz`):** On non-overlapping peaks, `--attr-bw` matches `.npz` in `projected` mode bit-for-bit and loads ~3.6× faster. On overlap-averaged BigWigs built from wide overlapping windows, prefer `.npz` if maximum recall on dense peaks is critical.

### Common Options & Alternatives

| Goal | Flags to Add | Tradeoff vs. `v0.2.0` Default |
| --- | --- | --- |
| **Default (Viterbi + exact FB posteriors)** | *(none: `--posteriors --min-posterior 0.0 --seq-weight 0.4 --alpha-prior seqlet`)* | Emits all non-overlapping Viterbi hits with `posterior_prob` and `motif_occupancy` for flexible post-hoc filtering. |
| **Filter for precision / clean motif ID** | `--min-posterior 0.5` *(or filter post-hoc)* | Drops ambiguous/weak hits; sharpens ChIP precision (`+0.5–1.7%`) and TATA/Inr positioning (`261× → 302×`). |
| **Filter while keeping palindromes/paralogs** | `--min-occupancy 0.8` *(or filter post-hoc)* | Highest ChIP F1 on ATAC/DNase; retains split-mass sites (`NRF1`, `CREB1`, `ELF1`/`GABPA`) while dropping background noise. |
| **Fastest Viterbi only** | `--no-posteriors` | Skips Forward–Backward (`~2×` faster end-to-end; omits posterior columns). |
| **High-sensitivity amplitude prior** | `--alpha-prior half_normal` | Boosts moderate-amplitude recall (e.g., single-TF ChIP-seq); trades lower ChIP precision and higher shuffled FPR. |
| **Rebalance multi-TF priors** | `--seqlet-exponent 0.5` | Dampens dominant motifs (`GATA1`/`SP1`) relative to moderate-count TFs (`NRF1`/`CREB1`/`YY1`) at zero runtime cost. |
| **Dense hypothetical `.npz`** | `--attr-mode hybrid` | Combines projected + 4-channel hypothetical attributions to maximize hypothetical $R^2$ (requires dense `.npz`). |
| **Low-RAM genome-scale runs** | `--stream-batch-size 16384` | Byte-identical output with up to 5.2× lower peak RSS (~614 MiB on 270k × 1 kb ATAC-seq). |
| **Drop low-SNR repeats** | `--min-snr 0.25` | Excludes weak repeat elements (e.g., Alu) while keeping core TFs. |
| **Reproduce `v0.1.0` calls** | `--seq-weight 0.25 --no-posteriors` | Matches `v0.1.0` default MAP Viterbi behavior. |

### Required Inputs & Output

Provide `--motifs`, `--output`, and **either** `--attr` + `--ohe` **or** `--attr-bw` + `--fasta` + `--regions-bed`/`--regions-npz`:

| Flag | Description |
| --- | --- |
| `--motifs MOTIFS_H5` | TF-MoDISco HDF5 file (`pos_patterns`, `neg_patterns`). |
| `--attr ATTR_NPZ` | Attribution maps `.npz`, shape `(n, 4, N)` (pair with `--ohe`). |
| `--ohe OHE_NPZ` | One-hot encoded sequences `.npz`, shape `(n, 4, N)` (`A, C, G, T`; pair with `--attr`). |
| `--attr-bw ATTR_BW` | Scalar contribution BigWig (pair with `--fasta` + regions; requires `--attr-mode projected`). |
| `--fasta GENOME_FA` | Reference genome FASTA (uses `<fasta>.fai` when present). |
| `--output OUT_TSV` | Output annotation TSV (plain or `.tsv.gz`). |

### Posteriors, Filtering & Performance

| Flag | Default | Description |
| --- | --- | --- |
| `--posteriors` / `--no-posteriors` | `--posteriors` | Compute exact Forward–Backward `posterior_prob` & `motif_occupancy` (pass `--no-posteriors` to skip). |
| `--min-posterior PROB` | `0.0` | Retain hits with `posterior_prob >= PROB` (filter post-hoc or pass e.g. `0.5`; auto-enables `--posteriors`). |
| `--min-occupancy PROB` | `0.0` | Retain hits with `motif_occupancy >= PROB` (filter post-hoc or pass e.g. `0.8`; auto-enables `--posteriors`). |
| `--workers N` | `1` | Shared-memory worker threads (GIL-free Numba + 1-thread BLAS per worker). |
| `--chunk-size N` | auto | Sequences per worker task (`32–256` auto-sized when `--workers > 1`). |
| `--stream-batch-size N` | `0` | Out-of-core I/O batch size (`0` loads all in RAM; e.g. `16384`–`65536` for low RSS). |
| `--crop-width W` | `None` | Central crop width (e.g. `1000` for 2,114 bp BPNet windows). |
| `--indices IDX [...]` | `None` | Annotate specific 0-based sequence indices. |
| `--max-sequences N` | `None` | Cap leading sequences loaded. |
| `--pattern-groups [...]` | `pos_patterns neg_patterns` | TF-MoDISco HDF5 pattern groups to load. |
| `--verbose` | `False` | Print progress bar, stage timings, and peak RSS. |

### Genomic Export & Deduplication

| Flag | Default | Description |
| --- | --- | --- |
| `--regions-npz PATH` | `None` | Fi-NeMo `regions.npz` providing `(chr, start)` anchors and optional `peak_name`. |
| `--regions-bed PATH` | `None` | BED or `narrowPeak(.gz)` anchors (uses col 4 as `peak_name`). |
| `--region-width W` | `None` | Width (e.g. `2114`) to center summit-based `--regions-bed` intervals on peak summits. |
| `--crop-offset BP` | auto | Offset from region start to annotation window start. |
| `--output-genomic PATH` | `None` | Genomic TSV (`.tsv` / `.tsv.gz`): `chr, start, end, motif_name, strand, alpha, log_score, sequence_id, rel_start, rel_end, peak_name[, posterior_prob, motif_occupancy]`. |
| `--output-bed PATH` | `None` | UCSC BED6 (`.bed` / `.bed.gz`): `chr, start, end, motif_name, score (0..1000), strand`. |
| `--deduplicate MODE` | `exact` | Cross-peak dedup: `exact` (unique `(chr, start, end, motif, strand)`), `same_motif`, `any_overlap`, or `none`. |

<details>
<summary>Model, Calibration & Motif Filtering Options (advanced)</summary>

| Flag | Default | Description |
| --- | --- | --- |
| `--emission-model` | `gaussian_bayes` | `gaussian_bayes` (shared-variance marginalized $\alpha > 0$), `student_t`, or `gaussian` (legacy). |
| `--attr-mode` | `projected` | `projected` (observed-base `contrib_scores`), `hybrid` (`--hybrid-proj-weight 0.5`), or `hypothetical`. |
| `--alpha-prior` | `seqlet` | `seqlet` (truncated normal at seqlet median $\mu_m$) or `half_normal` (zero-centered RMS scale). |
| `--background-model` | `two_state` | `two_state` (`bg_quiet` + sticky `bg_active`) or `single`. |
| `--active-bg-quantile Q` | `85.0` | Background variance quantile calibrating `bg_active` (raise for sparser calls). |
| `--active-bg-floor-frac F` | `0.25` | Minimum `bg_active` variance floor relative to median seqlet residual variance. |
| `--student-t-df NU` | `4.0` | Degrees of freedom for `--emission-model student_t`. |
| `--revcomp` / `--no-revcomp` | `--revcomp` | Include reverse-complement motif states. |
| `--prior-mode` | `seqlet` | Transition prior weighting: `seqlet` or `uniform`. |
| `--seqlet-exponent EXP` | `1.0` | Exponent on smoothed seqlet counts under `--prior-mode seqlet`. |
| `--expected-gap BP` | `20.0` | Expected background bp between motif hits (sets transition mass `1 / expected_gap`). |
| `--length-neutral-transitions` | enabled | Compensate background self-transition cost across motif lengths (`--no-...` disables). |
| `--seq-weight W` | `0.4` | Weight on sequence log-likelihood ratio vs. attribution log-likelihood. |
| `--seq-weight-cap-len BP` | `10.0` | Cap sequence LLR scaling above `BP` (`0` disables). |
| `--pwm-pseudocount C` | `1.0` | Dirichlet pseudocount for PWM smoothing. |
| `--uniform-bg-freqs` | `False` | Use uniform `0.25` base frequencies instead of empirical `--ohe` frequencies. |
| `--min-alpha A` | `0.0` | Minimum allowed amplitude inside emission scoring. |
| `--keep-negative-alpha` | `False` | Allow $\alpha \le 0$ placements during decoding. |
| `--sigma2-floor-frac F` | `1.0` | Legacy `--emission-model gaussian` variance floor relative to `sigma2_bg`. |
| `--decode-cwm-trim-threshold F` | `0.3` | Trim motif flanks to CWM/contrib support before filtering & decoding (`0.0` disables). |
| `--sigma2-cwm-trim-threshold F` | `None` | Optional trim override for `sigma2` calibration only. |
| `--min-snr VAL` | `0.05` | Drop motifs with $\|F\|_F^2 / (4 L \sigma^2)$ below threshold. |
| `--min-mean-ic BITS` | `0.4` | Drop diffuse patterns below trimmed mean PWM IC (`0` disables). |
| `--min-seqlet-cosine VAL` | `0.4` | Drop incoherent clusters below median seqlet CWM cosine (`0` disables). |
| `--min-informative-cols N` | `0` | Require at least `N` columns above `--informative-ic-threshold` (default `0.5` bits). |

</details>

### Output Format

Tab-separated (`.tsv` or `.tsv.gz`), one row per hit (0-hit sequences omitted):

```text
sequence_id	motif_name	strand	start	end	alpha	log_score	posterior_prob	motif_occupancy
```

- `start`, `end`: 0-based half-open `[start, end)` within the decoded window.
- `alpha`: estimated positive motif amplitude ($\alpha > 0$).
- `log_score`: motif emission log-likelihood.
- `posterior_prob`: exact semi-Markov segment posterior $P(m \text{ at } [s, e) \mid X, S) \in [0, 1]$ *(omitted with `--no-posteriors`)*.
- `motif_occupancy`: mean per-position any-motif posterior occupancy across $[s, e)$ *(omitted with `--no-posteriors`)*.

---

## `hmmmph report`

### Usage

```bash
# Full QC report + stranded BigWig metaplots (PRO-cap / ChIP-seq / ChIP-nexus)
hmmmph report \
  --annotations hits.tsv --motifs motifs.h5 \
  --attr attr.npz --ohe ohe.npz --crop-width 1000 \
  --signal-plus pl.bigWig --signal-minus mn.bigWig --regions-npz regions.npz \
  --signal-label "PRO-cap signal" --tsv-dir report_tsvs/ --output report.html

# Unstranded assay (ATAC-seq / DNase-seq) from contribution BigWig
hmmmph report \
  --annotations hits.tsv --motifs motifs.h5 \
  --attr-bw contrib.bigWig --fasta hg38.fa \
  --signal atac.bigWig --regions-bed peaks.narrowPeak.gz --region-width 2114 \
  --seqlet-window 500 --signal-label "ATAC-seq signal" --output report_atac.html
```

Omit `--attr`/`--ohe` and signal flags for a fast count/logo-only report.

### Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--annotations PATH` | *(required)* | TSV produced by `hmmmph annotate`. |
| `--motifs MOTIFS_H5` | *(required)* | TF-MoDISco HDF5 file used during annotation. |
| `--output REPORT_HTML` | *(required)* | Output self-contained HTML report path. |
| `--attr`, `--ohe` | `None` | `.npz` attribution + OHE inputs for recall, $R^2$, and Hit–Seqlet CWM QC. |
| `--attr-bw`, `--fasta` | `None` | Contribution BigWig + FASTA alternative for projected QC (requires regions). |
| `--n-seqs N` | inferred | Total evaluated sequences (including 0-hit sequences) when inputs are omitted. |
| `--tsv-dir DIR` | `None` | Write companion `motif_report.tsv` and `motif_occurrences.tsv`. |
| `--signal BW` | `None` | Unstranded signal BigWig (ATAC-seq, DNase-seq) for metaplots. |
| `--signal-plus`, `--signal-minus` | `None` | Stranded signal BigWig pair (PRO-cap, CAGE, ChIP-nexus) for metaplots. |
| `--signal-npz PATH` | `None` | Pre-extracted signal `.npz` (`--signal-npz-key KEY`). |
| `--regions-npz` / `--regions-bed` | `None` | Genomic anchors (`--region-width W`, `--crop-offset BP`). |
| `--seqlet-window BP` / `--seqlet-offset BP` | `None` | Align centered TF-MoDISco seqlet coordinates (e.g. `500` ChromBPNet, `400` BPNet ChIP). |
| `--metaplot-flank BP` | `100` | Half-window flank around hit centers (`--metaplot-max-hits 5000`, `--signal-label`). |
| `--workers N` | `4` | Threads for BigWig metaplot I/O via `figwig`. |

Dataset slicing flags (`--pattern-groups`, `--indices`, `--max-sequences`, `--crop-width`, `--decode-cwm-trim-threshold`, `--verbose`) match `hmmmph annotate`.
