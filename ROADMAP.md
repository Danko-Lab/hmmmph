# Roadmap

This document outlines planned and likely future additions to **hmmmph**. Items are grouped by expected horizon and are subject to change based on benchmark findings and user feedback.

---

## Near-Term (v0.1.x – v0.2)

- **Initial PyPI release (`0.1.0`) & Python 3.15 support**
  - Cut the first tagged release via GitHub Releases / PyPI Trusted Publishing.
  - Add Python 3.15 to the CI test matrix and classifiers once upstream `h5py` ships `cp315` wheels.
- **Genomic coordinate export & overlapping-peak deduplication**
  - Accept `--regions-npz` / `--regions-bed` directly in `hmmmph annotate` to emit genomic-coordinate BED / narrowPeak / Fi-NeMo-compatible TSV outputs alongside relative peak coordinates.
  - Add an optional peak-overlap deduplication mode (analogous to Fi-NeMo's `hits_unique.tsv`) for regulatory atlases with overlapping peak windows.
- **Additional motif & attribution input formats**
  - Support loading curated motifs from MEME, JASPAR, PFM/CWM TSVs, and Fi-NeMo `motif_data.tsv` files in addition to TF-MoDISco HDF5.
  - Support a motif curation/mapping file to include, exclude, rename, or group motifs (e.g., attaching Tomtom database names to TF-MoDISco pattern IDs in both annotations and reports).
- **Forward–backward posterior decoding**
  - Implement semi-Markov forward–backward inference to compute per-hit posterior probabilities and top-2 motif ambiguity ratios (soft confidence scores complementing Viterbi `log_score` and `alpha`).
  - Enable optional EM refinement of transition priors and background variance scales on unlabeled datasets without TF-MoDISco seqlet windows.
- **Cross-assay validation & calibration presets**
  - Benchmark and document recommended settings across additional sequence-to-function assays and models beyond PRO-cap BPNet — including ATAC-seq / ChromBPNet, ChIP-nexus / ChIP-seq BPNet, ProCapNet, ReporterNet, Cherimoya, DNase-seq, and RNA-binding / splicing models.

---

## Medium-Term (v0.3+)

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

- **Out-of-core streaming annotation**
  - Stream chunks directly from `.npz` / HDF5 into the decoder without holding the full dataset's `float32` attribution tensor in RAM, enabling genome-scale (>500k peaks) runs on modest memory budgets.
- **Optional GPU acceleration**
  - Evaluate batched PyTorch / Triton kernels for very large motif libraries ($K > 300$) or multi-million-sequence atlases, keeping the pure-CPU Numba/OpenBLAS backend as the zero-GPU default.
- **Python ecosystem interoperability**
  - Direct helpers accepting in-memory objects from `bpnet-lite`, `tangermeme`, and `modiscolite` without intermediate `.npz` / `.h5` serialization.
