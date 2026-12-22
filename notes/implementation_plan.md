# Implementation Notes

This document is a current architecture and maintenance note for HMMMPH. See:

- `notes/architecture_review_and_redesign.md` for the mathematical derivation and design decisions behind the redesigned emission, attribution-mode, and two-state background model;
- `notes/k562_benchmark_results.md` for K562 PRO-cap BPNet benchmarks vs. Fi-NeMo and full-dataset speed/memory measurements;
- `notes/idea_log.md` for the original design log;
- `notes/calibration_handoff.md` for the historical (superseded) legacy calibration handoff.

## Local environment

Use a repo-local uv virtual environment for all development, tests, and benchmarks. `numba` and `figwig` are required dependencies; `pytest` and `ruff` live in the PEP 735 `[dependency-groups] dev` group in `pyproject.toml`:

```bash
uv sync                          # create/sync .venv with editable package + dev tools
```

In environments where the default uv cache is not writable, keep the cache in the repo:

```bash
UV_CACHE_DIR=.uv-cache uv sync
```

Run tests, linting, and benchmarks through the local environment via `uv run`:

```bash
uv run pytest
uv run ruff check src/ scripts/ tests/
uv run ruff format --check src/ scripts/ tests/
uv run ty check src/
uv run python scripts/benchmark_decode_throughput.py --help
```

## Current architecture

HMMMPH is a semi-Markov HMM over joint `(sequence, attribution)` observations. Key modules:

- `src/hmmmph/types.py`: `Motif`, `AttributionMap`, `AttributionBatch` (2-bit DNA byte-packing: `pack_bases_2bit`, `unpack_bases_2bit`, `count_bases_2bit`), `Annotation`, `SeqletInterval`, and reverse-complement helpers (`reverse_complement_motif`, `expand_revcomp_motifs`).
- `src/hmmmph/emission.py`: emission score precomputation (`score_matrix`), `EmissionParams`, DP length-bucket packing (`_pack_length_buckets`) for batched `float32` `SGEMM`, Dirichlet PWM smoothing (`smooth_pwm`), and `gaussian_bayes` / `student_t` / `gaussian` kernels across `hybrid`, `projected`, and `hypothetical` attribution modes.
- `src/hmmmph/viterbi.py`: semi-Markov Viterbi decoder (`ViterbiDecoder`, `annotate`, `annotate_batch`, `make_decoder_params`), supporting single-state and sticky two-state (`bg_quiet` + `bg_active`) background models with `nogil` Numba + bucketed OpenBLAS `SGEMM` + exact branch-and-bound lazy PWM scoring.
- `src/hmmmph/params.py`: `HMMParams`, empirical base frequencies (`estimate_bg_freqs`), shared/active background scale fitting (`fit_student_t_scale`, `fit_active_bg_scale`), empirical seqlet alpha priors (`fit_alpha_priors`), seqlet-count or uniform transition priors (`make_trans_motif`), and legacy Gaussian calibration (`fit_sigma2`, `fit_sigma2_bg`, `apply_sigma2_floor`).
- `src/hmmmph/calibration.py`: CWM-supported `sigma2` calibration spans (`make_sigma2_calibration_inputs`).
- `src/hmmmph/io.py`: TF-MoDISco HDF5 loading (`load_motifs`, `load_seqlet_intervals`, `load_seqlet_windows`, `trim_motifs_by_contrib_scores`), concurrent chunked `.npz` streaming (`load_attribution_batch`, `load_attribution_maps`), annotation TSV I/O, Fi-NeMo hit loading (`load_finemo_hits`), and genomic region loading (`load_region_intervals`, `load_region_intervals_bed`).
- `src/hmmmph/eval.py`: single-pass Numba QC evaluation (`evaluate_annotations`, seqlet & strand recall, projected & hypothetical $R^2$, empirical Hit–Seqlet CWM cosine similarity, overlap/fragmentation, and zero/shuffled null generators).
- `src/hmmmph/metaplot.py`: stranded & unstranded hit-centered signal metaplots oriented 5'→3' via multi-threaded `figwig` BigWig I/O or `.npz` signal tracks.
- `src/hmmmph/report.py`: self-contained Fi-NeMo-style HTML report (`write_report`) with pure-Python vector SVG CWM logos, metaplots, histograms, global QC scatters, co-occurrence heatmap, and optional companion `motif_report.tsv` / `motif_occurrences.tsv`.
- `src/hmmmph/cli.py`: `hmmmph annotate` and `hmmmph report` subcommands.
- `scripts/`:
  - `scripts/benchmark_vs_finemo.py`: full benchmark harness comparing HMMMPH configurations vs. TF-MoDISco seqlets and Fi-NeMo `hits.tsv`.
  - `scripts/benchmark_decode_throughput.py`: focused emission, decoder, threading, and chunk-size throughput benchmark.
  - `scripts/sweep_calibration_profile.py`: remote-friendly calibration/filter sweeps.
  - `scripts/audit_motif_filters.py`: motif-level IC, SNR, and CWM calibration-span audit table.
  - `scripts/diagnose_decoder_calibration.py`: legacy decoder-comparison regression check.

## Data model

- `Motif` stores a PWM (`pwm`), mean hypothetical contribution template (`mean_hyp_contrib`), optional observed-base CWM (`contrib_scores`), both shaped `(4, L)`, plus `seqlet_count`, `strand` (`"+"` / `"-"`), and `canonical_name`.
- `AttributionMap` represents a single sequence (`sequence`, `attributions` shaped `(4, N)`).
- `AttributionBatch` represents a large dataset compactly in memory: `packed_bases` (2-bit DNA packed 4 bases/byte, ~14 MiB for 56k × 1 kb), `valid_mask`, and contiguous `float32` `attributions` shaped `(M, 4, N)` streamed directly in chunks from `.npz` without materializing full uncropped arrays or Python strings.
- `Annotation` stores `motif_name`, `strand`, half-open `[start, end)`, fitted `alpha`, and `log_score`.

## Emission & background model

Default configuration (`hmmmph annotate`): `--emission-model gaussian_bayes --attr-mode hybrid --background-model two_state --active-bg-quantile 80.0 --seq-weight 0.25 --prior-mode seqlet --expected-gap 20.0 --revcomp --decode-cwm-trim-threshold 0.3`.

1. **Sequence term:** Dirichlet-smoothed PWM (`--pwm-pseudocount 1.0`) vs. empirical background nucleotide frequencies from `--ohe`, scaled by `--seq-weight 0.25` (suppressing sequence-only false positives on zero-attribution windows).
2. **Attribution modes:**
   - `hybrid` (default): combines OHE-projected actual contributions (`contrib_scores`, weight `--hybrid-proj-weight 0.5`) with full 4-channel hypothetical contributions (`hypothetical_contribs`).
   - `projected`: OHE-projected actual contributions only (lowest shuffled-null FPR, ~30% faster, also works directly on projected-only `.npz` inputs).
   - `hypothetical`: full 4-channel hypothetical contributions only.
3. **Emission likelihoods:**
   - `gaussian_bayes` (default): shared variance scale across motifs and active background (eliminating per-motif variance arbitrage) with exact analytical marginalization of motif amplitude $\alpha > 0$ under an empirical truncated-normal prior fitted per motif from TF-MoDISco seqlet windows (`fit_alpha_priors`).
   - `student_t`: heavy-tailed per-position Student-t likelihood (`--student-t-df 4.0`) with Log-Normal prior on $\alpha > 0$.
   - `gaussian`: legacy plug-in MLE Gaussian with `apply_sigma2_floor` (`--sigma2-floor-frac 1.0`).
4. **Background states:**
   - `two_state` (default): sticky `bg_quiet` (robust median scale via `fit_student_t_scale`) + `bg_active` (upper empirical quantile of background variance via `fit_active_bg_scale`, default quantile `80.0`).
   - `single`: single background state.
5. **Orientation & priors:**
   - Forward and reverse-complement motif states are included by default (`--revcomp` / `--no-revcomp`).
   - Entry transitions use smoothed TF-MoDISco seqlet-count weights (`--prior-mode seqlet`) or uniform weights (`--prior-mode uniform`), normalized to `sum(pi_m) = 1 / expected_gap`.

## Decoding & performance architecture

The hot decode path in `ViterbiDecoder.decode_batch` (`annotate_batch`) is designed for high multi-core throughput and low peak RAM:

- **Shared-memory multi-threading (`--workers N`):** uses `ThreadPoolExecutor` over shared read-only `AttributionBatch` arrays with zero pickling or forked-process memory duplication (unlike the earlier `ProcessPoolExecutor` design).
- **Length-bucketed OpenBLAS `float32` `SGEMM`:** motifs are packed into contiguous length buckets (padded via DP to minimize waste), and mini-batches (`B=8`) compute attribution template correlations via `np.matmul(..., out=...)` with BLAS pinned to 1 thread per worker (`_single_thread_blas()`).
- **Fused `nogil` Numba DP + exact branch-and-bound lazy PWM scoring:** since smoothed `log_pwms <= 0`, the attribution upper bound is checked before evaluating 2-bit DNA PWM sums, skipping >90% of motif/position PWM evaluations with bit-exact Viterbi parity (within `float32` rounding).
- **Fast QC & reporting:** single-pass Numba evaluation (`_eval_batch_nonoverlap_numba`), multi-threaded `figwig` BigWig extraction, and pure-Python vector SVG logos/metaplots/histograms.

On full K562 PRO-cap BPNet (56,129 peaks × 1,000 bp, 8 CPUs, `--workers 8 --chunk-size 250`), count-head `annotate` runs in ~40s (~1.4 GiB RSS) and `report` in ~22s; profile-head `annotate` runs in ~65s (~1.4 GiB RSS) and `report` in ~25s. See `notes/k562_benchmark_results.md` (Section 4) for full benchmarks.

## CLI surface

- `hmmmph annotate`: calibrates parameters from TF-MoDISco seqlets and `--attr`/`--ohe`, decodes all sequences (with optional `--crop-width`, `--max-sequences`, `--indices`, `--workers`, `--chunk-size`), and writes TSV (`sequence_id`, `motif_name`, `strand`, `start`, `end`, `alpha`, `log_score`).
- `hmmmph report`: generates a self-contained Fi-NeMo-style HTML QC report (plus optional `--tsv-dir` companion tables `motif_report.tsv` and `motif_occurrences.tsv`) with seqlet/strand recall, projected & hypothetical $R^2$, empirical Hit vs. TF-MoDISco CWM logos, co-occurrence heatmap, and optional stranded (`--signal-plus`/`--signal-minus`) or unstranded (`--signal` or `--signal-npz`) hit-centered metaplots via `figwig`.

## Validation

Unit tests cover emission math, parameter fitting, calibration spans, 2-bit packing, Viterbi decoding (exactness between `ViterbiDecoder` fast path and `score_matrix` reference), evaluation metrics, BigWig/array metaplots, HTML reporting, I/O, and CLI end-to-end flows:

```bash
uv run pytest
uv run ruff check src/ scripts/ tests/
```

## Future / deferred ideas

- **Diffuse long patterns in profile heads:** some profile-head TF-MoDISco patterns (e.g. 35–50 bp broad nucleosome/GC-skew or multi-element patterns like `pos_pattern_5`, `pos_pattern_13`, `neg_pattern_0` in K562 PRO-cap) are trimmed aggressively or under-recalled compared to sharp TF cores. Investigating adaptive trimming, multi-scale / diffuse-pattern handling, or per-motif length normalization is the next planned modeling improvement.
- **Forward-backward posterior decoding:** computing soft per-position state posteriors for calibrated hit confidence scores or EM-style parameter refinement.
- **Recursive / shorter seqlet extraction:** exploring `recursive_seqlets`-style sub-seqlet decomposition if CWM-trimmed seqlet windows remain flank-contaminated on new assays.
- **Zero-sum 3-DOF attribution covariance:** explicitly projecting out the per-position mean across the 4 hypothetical channels if mean-centered attribution assays benefit beyond `hybrid` / `projected` modes.
