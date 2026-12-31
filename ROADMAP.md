# Roadmap

This document outlines planned and likely future additions to **hmmmph**. Items are grouped by expected horizon and are subject to change based on benchmark findings and user feedback.

---

## Shipped in `v0.4.0`

- **Amplitude-floored `window_t` defaults (`--min-alpha 0.25 --seq-weight 0.25`)**: suppresses weak sequence-driven false positives and tightens exact Stage-0 pruning, lifting orthogonal ChIP-seq precision `+3.2–3.9 pp`, F1 `+1.4 pp`, and speeding up CPU decoding `2.1–2.3×` (`7.6–39.8×` faster end-to-end on 16 CPUs than GPU-accelerated Fi-NeMo v0.42 on NVIDIA A100-80GB in `<0.9 GiB` streaming RSS).
- **Opt-in length-adaptive attribution mode (`--attr-mode adaptive`, `--short-motif-max-len 5`)**: recommended opt-in for PRO-cap and assays with ultra-short ($L_m \le 5$ bp) initiator motifs on 4-channel DeepLIFT/SHAP `.npz` inputs (4-channel `hybrid` for $L_m \le 5$ + `projected` for $L_m > 5$ under an exact shared projected background, with automatic zero-overhead fallback to `projected` on BigWig inputs).
- **Pan-ENCODE validation**: validated across all 147 quality-passing ENCODE PRO-cap datasets (94 biosamples, `17.25M` windows) and 16 ENCODE GRAMMAR ChromBPNet/BPNet models across 5 Tier-1 cell lines (`2.31M` peaks, `285` orthogonal TF ChIP-seq pairs).

---

## Shipped in `v0.3.0`

- **Multivariate window Student-t emission (`--emission-model window_t`, default)**: exact closed-form Normal–Inverse-Gamma marginal likelihood over both positive amplitude $\alpha > 0$ and per-window noise scale (`--window-t-df 12.0`), with exact `float32` Stage-0 pruning and active-halo Forward–Backward posteriors in `fused_gb.py`. Boosts hit counts `+50%` over `v0.2.0` (`+5.0%` ChIP recall) while staying strictly above Fi-NeMo's Precision–Recall Pareto frontier and cutting shuffled-null FPR `2.3×` (`0.000/kb` zero FPR).
- **Per-hit `llr` & `hit_cosine` TSV columns**: emits net log-likelihood ratio over `bg_active` (`llr`) and window-to-CWM cosine similarity (`hit_cosine`) alongside `posterior_prob` and `motif_occupancy` for flexible post-hoc ranking and filtering.
- **Pareto-validated operating points**: default Balanced Sweet Spot (`--active-bg-quantile 65 --expected-gap 10 --seqlet-exponent 0.5 --alpha-prior half_normal`), Precision-First alternative (`--active-bg-quantile 75 --expected-gap 20`), and High-Recall / Fi-NeMo-Scale alternative (`--active-bg-quantile 60 --expected-gap 5`).

---

## Shipped in `v0.2.0`

- **Exact Forward–Backward posteriors enabled by default (`--posteriors`)**: `hmmmph annotate` now computes exact semi-Markov `posterior_prob` and `motif_occupancy` on every Viterbi call by default (unfiltered `--min-posterior 0.0` so users can filter post-hoc at e.g. `P(hit) >= 0.5` or `P(any) >= 0.8`, with `--no-posteriors` for fastest Viterbi-only runs).
- **Upgraded sequence weighting & opt-in sensitivity/rebalancing controls (`--seq-weight 0.4`, `--alpha-prior half_normal`, `--seqlet-exponent`)**: raised default `--seq-weight` to `0.4` (validated on 100% of peaks across 638k K562 peaks while keeping `--alpha-prior seqlet` as default), and added opt-in `--alpha-prior half_normal` (high-recall amplitude prior) and `--seqlet-exponent` (sublinear multi-TF rebalancing).
- **Out-of-core streaming annotation (`--stream-batch-size`)** ([#16](https://github.com/Danko-Lab/hmmmph/pull/16)): zero-drift streaming from `.npz` or contribution BigWig + FASTA into the decoder with incremental TSV writing and exact calibration sampling (`5.17×` lower peak RSS on 270k ATAC peaks, byte-identical output).

---

## Shipped in `v0.1.0`

- **PyPI release (`v0.1.0`) & CI/CD**: published on [PyPI](https://pypi.org/project/hmmmph/) (`uv tool install hmmmph` / `pip install hmmmph`) with GitHub Actions CI across Python 3.11–3.14 and OIDC Trusted Publishing.
- **Core semi-Markov HMM engine & calibration**: `gaussian_bayes` shared-variance marginalized emission, sticky `two_state` background with `q85` / `floor_frac=0.25` cross-assay defaults, `projected` default + `hybrid`/`hypothetical`, and diffuse-pattern quality filters.
- **Direct contribution BigWig + FASTA inputs (`--attr-bw` / `--fasta`) & genomic coordinate export**: `--output-genomic`, `--output-bed`, and `--deduplicate {exact,same_motif,any_overlap,none}`.
- **Exact semi-Markov Forward–Backward posteriors**: `--posteriors`, `--min-posterior`, `--min-occupancy`, `ViterbiDecoder.forward_backward` / `segment_posteriors`, and report posterior summaries.
- **HTML QC reporting & sub-window seqlet alignment**: self-contained Fi-NeMo-style SVG reports, stranded/unstranded `figwig` signal metaplots, companion TSVs, and `--seqlet-offset` / `--seqlet-window` alignment for sub-window TF-MoDISco runs (e.g., 400 bp / 500 bp ENCODE GRAMMAR seqlets inside 1,000 bp peaks).
- **High-throughput CPU & memory engine**: 2-bit DNA + compact 2-D scalar projected `AttributionBatch`, bucketed OpenBLAS `float32` SGEMM, `float32` Stage-0 + exact PWM-before-CDF pruning, sparsity-guarded DP/FB, two-pass active-halo FB (`13k–80k seq/s` on 8 CPUs, `~0.9 GiB` RSS on 56k × 1 kb).
- **Cross-assay validation**: K562 PRO-cap BPNet (`ENCSR220XSM`) and public ENCODE GRAMMAR ChromBPNet (ATAC-seq `ENCSR893SUD`, DNase-seq `ENCSR281PSW`) and BPNet TF ChIP-seq (`ENCSR263BFL` CTCF, `ENCSR411PLH` GATA1, `ENCSR468WGQ` HNF4A).

---

## Near-Term (`v0.4+`)
- **Subwindow-IC motif QC for composite & gapped TF-MoDISco patterns**
  - Replace or augment full-span mean information content (`--min-ic 0.4`) with max-subwindow / core-window IC (e.g., peak 6 bp subwindow IC) so genuine composite or gapped patterns (such as 31–32 bp TATA+GC-flank/Inr PRO-cap composites whose low-IC spacer pulls full-span mean IC down to `0.28–0.31 bits/bp`) pass QC while genuinely diffuse GC noise is still rejected.
- **Broader assay & model coverage**
  - Extend cross-assay and orthogonal biological validation to additional architectures and modalities beyond PRO-cap, ATAC-seq, DNase-seq, and TF ChIP-seq — including ProCapNet, ReporterNet, Cherimoya, ChIP-nexus, and RNA-binding / splicing models.
- **Python 3.15 support**
  - Add Python 3.15 to the CI test matrix and package classifiers once upstream `h5py` ships `cp315` wheels.

---

## Medium-Term (`v0.5+`)

- **Additional motif input formats & curation/renaming**
  - Support loading curated motifs from MEME, JASPAR, PFM/CWM TSVs, and Fi-NeMo `motif_data.tsv` files in addition to TF-MoDISco HDF5.
  - Support a motif curation/mapping file to include, exclude, rename, or group motifs (e.g., attaching Tomtom database names to TF-MoDISco pattern IDs in both annotations and reports).
- **Overlapping & composite motif resolution**
  - Explore optional multi-pass residual decoding (peeling off primary Viterbi hits and decoding significant residual attribution) or explicit composite-motif annotation for genuinely overlapping TF binding sites, while preserving HMMMPH's zero-self-fragmentation guarantee by default.
- **Richer regulatory grammar diagnostics in `hmmmph report`**
  - Pairwise motif spacing & strand-orientation distribution plots for top co-occurring motif pairs (helical phasing, fixed-spacing composites, promoter syntax).
  - Interactive sortable/filterable motif summary table and optional Tomtom / motif-database match annotations on motif cards.
  - Side-by-side comparison mode for diffing two annotation runs (e.g., parameter sweeps, count vs. profile head, or HMMMPH vs. Fi-NeMo).
- **Joint multi-head / multi-task decoding**
  - Jointly score count-head and profile-head attribution tracks (or multi-condition / cell-type tracks) within a single semi-Markov decoder when multiple attribution maps are available for the same loci.
- **Refined attribution modeling**
  - Evaluate explicit 3-DOF zero-sum covariance projection for mean-centered hypothetical attributions (e.g., DeepLIFT/SHAP with per-position mean subtraction).
  - Explore recursive / sub-seqlet calibration windows (`recursive_seqlets`-style) for assays where full TF-MoDISco seqlet spans retain substantial flanking noise.

---

## Performance & Ecosystem

- **Long-context / AlphaGenome-scale decoding along sequence length (`100 kb – 1 Mb`)**
  - Add position-tiled `im2col` + SGEMM (`4–16 kb` tiles) and parallel overlapping-tile DP/FB with exact traceback-coalescence verification along $L$, enabling multi-core parallelization and `< 500 MiB` peak RSS even on single `1 Mb` loci (e.g., AlphaGenome, Borzoi, Enformer) with zero boundary drift.
  - Add exact silent-tile skipping (bypassing SGEMM on dead-flat intergenic tiles whose max $|x|$ falls below the exact Stage-0 threshold) and long-context `two_state` background defaults (`--expected-quiet-len` guidance for sparse `100 kb – 1 Mb` loci).
- **Optional PyTorch + Triton GPU acceleration (`hmmmph[gpu]`)**
  - Evaluate a batched PyTorch (cuBLAS GEMM) + fused Triton (1 thread-block per sequence semi-Markov DP/FB) backend targeted at very large motif libraries ($K > 300$) or multi-million-sequence atlases, keeping the pure-CPU Numba/OpenBLAS backend as the zero-GPU default.
