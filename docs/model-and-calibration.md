# Model & Calibration

`hmmmph` formulates motif instance calling on deep learning attribution maps as exact **semi-Markov HMM segmentation** over joint `(DNA sequence, attribution)` observations.

---

## Semi-Markov HMM Structure

- **States:**
  - **Background:** a sticky two-state chain (`--background-model two_state`, default) with `bg_quiet` (near-zero flanks) and `bg_active` (elevated diffuse signal inside regulatory peaks), or a single background state (`--background-model single`).
  - **Motifs:** for each curated motif $m$ of trimmed length $L_m$, both forward (`+`) and reverse-complement (`-`) states (`--revcomp`, default), each emitting exactly $L_m$ consecutive positions in one transition.
- **Inference:** exact length-grouped semi-Markov Viterbi decoding finds the maximum-a-posteriori non-overlapping segmentation:
  - Every motif call pays an explicit entry transition cost ($\log \pi_m$, analogous to an $L_0$ penalty), preventing self-fragmentation and overlapping duplicate hits (`0%` overlap by construction).
  - Reverse-complement motifs share the parent motif's transition mass equally (`pi_m / 2` per strand).
- **Exact Forward–Backward Posteriors (`--posteriors`, enabled by default):**
  - Computes the exact length-grouped log partition function $\log Z$ and per-hit posterior probabilities under the same semi-Markov scoring distribution whose MAP segmentation is the Viterbi path, reporting two complementary `[0, 1]` confidence metrics per hit:
    - **`posterior_prob`**: exact segment posterior $P(\text{motif } m \text{ at } [s, e) \mid X, S)$ summed over all valid segmentations containing that exact call.
    - **`motif_occupancy`**: mean per-position any-motif posterior occupancy across $[s, e)$, i.e., $1 - P(\text{bg\_quiet at } t) - P(\text{bg\_active at } t) \ge \text{posterior\_prob}$.
  - Together, the pair distinguishes **motif-family / shift ambiguity** (moderate `posterior_prob`, high `motif_occupancy`, e.g., competing paralogs or palindromes) from **borderline background noise** (both moderate). By default all Viterbi calls are emitted (`--min-posterior 0.0`, `--min-occupancy 0.0`) so users can filter post-hoc — or pass `--min-posterior 0.5` (sharpest single-motif identity / lowest null FPR) or `--min-occupancy 0.8` (highest ChIP F1 while preserving split-mass palindromes). Pass `--no-posteriors` to skip Forward–Backward for maximum raw Viterbi speed.

---

## Joint Sequence + Attribution Emission

Each candidate motif placement $(m, i)$ covering `[i, i + L_m)` scores both sequence and attribution evidence against the corresponding background span:

### 1. Sequence Term (Dirichlet-Smoothed PWM)
- Motif PWMs are smoothed toward empirical background nucleotide frequencies estimated from `--ohe` (`--pwm-pseudocount 1.0`, weighted by each motif's TF-MoDISco seqlet count).
- Sequence log-probabilities are weighted by `--seq-weight 0.25` (paired with `--min-alpha 0.25` to suppress low-amplitude sequence-driven false positives while improving ChIP F1, AUPRC, and shuffled-null FPR).
- **Length-capped sequence LLR (`--seq-weight-cap-len 10.0`):** for motifs longer than $L_\text{cap} = 10$ bp, smoothed log-PWMs are interpolated toward `bg_log_freqs` with weight $L_\text{cap} / L_m$. This bounds the sequence bonus of 40–50 bp repeats/composites while preserving $\log p_m \le 0$ for exact branch-and-bound lazy PWM scoring.

### 2. Attribution Modes (`--attr-mode`)
- **`projected` (default):** OHE-projected actual contributions only (`contrib_scores`, 1 channel per position). Matches Fi-NeMo's input representation, achieves low shuffled-null FPR (`<1 hit/kb`), sharp hit-centered assay metaplots, and works directly with both `.npz` arrays and scalar contribution BigWigs (`--attr-bw` + `--fasta`).
- **`adaptive` (recommended opt-in for PRO-cap & short-motif assays):** uses 4-channel `hybrid` attributions (`--hybrid-proj-weight 0.5`) for ultra-short trimmed motifs with $L_m \le$ `--short-motif-max-len` (default `5` bp, e.g., 4–5 bp `CA-Inr` / `TA-Inr` initiators where 1-channel projected provides only 4–5 scalar measurements) and `projected` attributions for all longer motifs ($L_m > 5$, e.g., `TATA` and standard TFs), sharing an exact `projected` background so Viterbi MAP and Forward–Backward posteriors remain exact. On 1-channel BigWig inputs (or motif sets with all $L_m > 5$, such as ATAC/DNase/TF ChIP-seq), `adaptive` automatically falls back to pure `projected` with zero overhead.
- **`hybrid`:** combines OHE-projected actual contribution scores (`contrib_scores`, weight `--hybrid-proj-weight 0.5`) with full 4-channel hypothetical contributions (`hypothetical_contribs`) across all motifs. Requires dense hypothetical `.npz` inputs and maximizes combined projected + hypothetical $R^2$.
- **`hypothetical`:** 4-channel hypothetical contributions only. Maximizes hypothetical $R^2$ at higher shuffled-null FPR.

### 3. Emission Likelihood Models (`--emission-model`)
- **`window_t` (default):**
  - Exact closed-form **multivariate window Student-t** marginal likelihood (Normal–Inverse-Gamma conjugate model over both positive motif amplitude $\alpha > 0$ and per-window noise scale $\lambda \sim \mathrm{Gamma}(\nu/2, \nu/2)$, default `--window-t-df 12.0`).
  - Unlike shared-variance `gaussian_bayes` (where window energy $\|X\|_2^2$ cancels between motif and `bg_active`, letting high-energy low-cosine spikes score high), `window_t` yields a cosine-aware log-likelihood ratio:
    $$\mathrm{LLR}_{\text{attr}}(m, s) = \frac{1}{2}\log\!\left(\frac{v_{\text{post}}}{\tau_m^2}\right) - \log\Phi\!\left(\frac{\mu_m}{\tau_m}\right) - \frac{\nu + D}{2}\log\!\left(\frac{\nu + Q_1}{\nu + Q_0}\right) + \log\Phi\!\left(\frac{\alpha_{\text{MAP}}}{s_{\text{post}}}\right)$$
    where $Q_0$ is the standardized window attribution energy, $Q_1 = \max(0, Q_0 + \mu_m^2/\tau_m^2 - \alpha_{\text{MAP}}^2 v_{\text{post}}^{-1})$ is the residual energy, $D$ is the window degrees of freedom ($L$ in `projected`, $3L$ in `hypothetical`), and $s_{\text{post}}^2 = \frac{\nu + Q_1}{\nu + D} v_{\text{post}}$.
  - Reduces bit-for-bit to `gaussian_bayes` as $\nu \to \infty$, guarantees `0.000/kb` zero-attribution FPR, slashes shuffled-null FPR `2–4×` while increasing recall `+50%` over `v0.2.0`, and uses the same $O(1)$ inner-product and prefix-sum primitives with exact Stage-0 `float32` pruning in `fused_gb.py` (no Newton–Raphson).
  - By default (`--alpha-prior half_normal`), `hmmmph annotate` uses a zero-centered half-normal prior $\mathcal{N}_+(0, \tau_{\text{rms},m}^2)$ with $\tau_{\text{rms},m} = \operatorname{clip}(\sqrt{\mu_m^2 + \tau_m^2}, 0.75, 2.0)$ fitted from TF-MoDISco seqlet windows via `fit_alpha_priors` (using robust `max(IQR / 1.349, 1.483 * MAD)` scaling); pass `--alpha-prior seqlet` for a seqlet-centered truncated-normal prior $\mathcal{N}_+(\mu_m, \tau_m^2)$.
- **`gaussian_bayes`:**
  - Shared-variance Gaussian marginal likelihood over $\alpha > 0$ (the $\nu \to \infty$ limit of `window_t`, `v0.1.0–v0.2.0` default).
- **`student_t`:** heavy-tailed per-position Student-t likelihood (`--student-t-df 4.0`) with a Log-Normal prior on $\alpha > 0$ (Laplace approximation). Useful when single-base attribution outliers dominate (~6–7× slower than `window_t` / `gaussian_bayes`).
- **`gaussian` (legacy):** plug-in MLE Gaussian with `apply_sigma2_floor` (`--sigma2-floor-frac 1.0`), retained for backwards compatibility and benchmarking.

---

## Automatic Calibration & Diffuse-Pattern Mitigation

Real attribution maps are strongly heteroscedastic: flanks are near zero while peak interiors carry diffuse elevated background, and TF-MoDISco profile-head outputs often contain low-IC 35–50 bp diffuse background clusters alongside crisp 4–14 bp TF motifs. `hmmmph annotate` handles this automatically:

1. **Two-state background calibration (`--background-model two_state`):**
   - `bg_quiet` scale is estimated from the robust median background scale (`fit_student_t_scale`).
   - `bg_active` scale is estimated from the empirical upper quantile of background attribution variance (`fit_active_bg_scale`, default `--active-bg-quantile 65.0`), floored at `--active-bg-floor-frac 0.25` × median seqlet residual variance so sparse single-TF ChIP-seq peaks (whose flanks are >90% near-zero) do not collapse the active noise scale. Raise `--active-bg-quantile` and `--expected-gap` (e.g., `--active-bg-quantile 75 --expected-gap 20`, **Precision-First alternative**) for stricter calls; lower them (e.g., `--active-bg-quantile 60 --expected-gap 5`, **High-Recall alternative**) for Fi-NeMo-scale hit counts.
2. **Trim-before-filter (`--decode-cwm-trim-threshold 0.3`):**
   - Padded TF-MoDISco flanks are cropped to each motif's `contrib_scores` support span *before* computing SNR, mean IC, and seqlet coherence. This preserves genuine short motifs (4–5 bp Inr / TATA) without letting 40+ empty flank bases dilute their metrics.
3. **Diffuse & incoherent motif filtering:**
   - `--min-snr 0.05` drops near-zero-energy patterns. Raise to e.g. `--min-snr 0.25` if you also want to exclude weak, low-SNR repeat elements (such as flanking Alu copies) while retaining active core TFs and transcribed elements.
   - `--min-mean-ic 0.4` removes flat, low-information-content background-composition clusters.
   - `--min-seqlet-cosine 0.4` (`fit_seqlet_coherence`) removes incoherent clusters whose member seqlets do not consistently resemble the cluster mean CWM.
4. **Length-neutral transitions (`--length-neutral-transitions`, default enabled):**
   - In a standard semi-Markov chain, a motif of length $L$ skips $L$ background self-transitions (`log_stay < 0`), giving 50 bp patterns a `+3` nat structural discount over 8 bp motifs. Compensating `(L - 8) * log_stay` restores length fairness across 4–50 bp motifs.
5. **Sublinear seqlet-weighted transition priors (`--prior-mode seqlet`, `--seqlet-exponent 0.5`, `--expected-gap 10.0`):**
   - Weights motif entry probabilities by `(n_m + 10) ** seqlet_exponent` (total mass `1 / expected_gap`). Default `--seqlet-exponent 0.5` rebalances dominant motifs (`GATA1`/`SP1`) relative to moderate-count TFs (`NRF1`/`CREB1`/`YY1`) on multi-TF chromatin assays while preventing rare 20-seqlet noise clusters from overtaking core TFs; pass `--seqlet-exponent 1.0` for linear seqlet counts.

---

## Short-Motif Behavior

Short core-promoter and initiator motifs (4–5 bp Inr, CA, TA) are a primary motivation for HMMMPH:

- **Zero self-fragmentation & zero overlaps:** unlike L1-regularized linear reconstruction (Fi-NeMo), semi-Markov Viterbi cannot split a single TATA box into overlapping TA copies or double-call shifted copies of self-similar motifs.
- **Preserved through trimming:** CWM-core trimming keeps 4–5 bp motifs compact and sharp during both calibration and decoding.
- **High precision & opt-in `--attr-mode adaptive`:** combining `--prior-mode seqlet`, `--seq-weight 0.25`, `--min-alpha 0.25`, `projected`, and posterior confidence filtering (`posterior_prob >= 0.5` or `motif_occupancy >= 0.8`) maintains sharp canonical promoter positioning without firing on quiet flanks. For **PRO-cap and other assays with ultra-short ($L_m \le 5$ bp) motifs** where 4-channel DeepLIFT/SHAP `.npz` attributions are available, opt-in **`--attr-mode adaptive`** is the recommended option: it gives 4–5 bp initiator motifs 4× more attribution degrees of freedom via counterfactual channels while keeping longer motifs (`TATA` and TFs) on crisp projected attributions under an exact shared background.

For the complete pre-redesign mathematical audit and rationale behind each modeling decision, see [historical_notes/architecture_review_and_redesign.md](../historical_notes/architecture_review_and_redesign.md).
