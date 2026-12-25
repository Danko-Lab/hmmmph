# Roadmap

This document outlines planned and likely future additions to **hmmmph**. Items are grouped by expected horizon and are subject to change based on benchmark findings and user feedback.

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

## Near-Term (`v0.2.0`)

- **Out-of-core streaming annotation (`--stream-batch-size`)** *(shipped on `main`, PR #16)*
  - Zero-drift streaming from `.npz` or contribution BigWig + FASTA into the decoder with incremental TSV writing and exact calibration sampling (`5.17×` lower peak RSS on 270k ATAC peaks, byte-identical output).
- **Per-sequence / local-window noise scaling**
  - Estimate active-background variance adaptively per sequence (with empirical-Bayes shrinkage toward the dataset-level scale and a quiet-flank floor) so moderate-amplitude binding sites (e.g., `NRF1`, `CREB1`, `YY1`) in quieter peaks are not suppressed by a single global `q85` scale dominated by the highest-attribution `CTCF`/`GATA1` peaks.
- **Posterior-decoded calling**
  - Emit non-overlapping motif calls directly from exact semi-Markov Forward–Backward segment and occupancy posteriors (`P(any)` / `P(m, i)`) in addition to hard MAP Viterbi, rescuing genuine sites where posterior mass splits across palindromes, 1-bp shifts, or paralogs (`ETS`/`GABPA`, `SP1`/`KLF`) while preserving zero overlapping hits.
- **Transition-prior EM & assay-class tuning guidance**
  - Building on `ViterbiDecoder.forward_backward`, add optional 1–2 round empirical-Bayes EM (Baum–Welch) refinement of motif entry probabilities (`expected_gap`, `trans_motif`) and quiet/active background run lengths so hit density adapts automatically across sparse TF ChIP-seq, intermediate ATAC/DNase, and dense PRO-cap promoters (alongside documented assay-class presets/guidance).
- **Broader assay & model coverage**
  - Extend cross-assay and orthogonal biological validation to additional architectures and modalities beyond PRO-cap, ATAC-seq, DNase-seq, and TF ChIP-seq — including ProCapNet, ReporterNet, Cherimoya, ChIP-nexus, and RNA-binding / splicing models.
- **Python 3.15 support**
  - Add Python 3.15 to the CI test matrix and package classifiers once upstream `h5py` ships `cp315` wheels.

---

## Medium-Term (v0.3+)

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
