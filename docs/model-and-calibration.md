# Model & Calibration

`hmmmph` formulates motif instance calling on deep learning attribution maps as exact **semi-Markov HMM segmentation** over joint `(DNA sequence, attribution)` observations.

---

## Semi-Markov HMM Structure

- **States:**
  - **Background:** a sticky two-state chain (`--background-model two_state`, default) with `bg_quiet` (near-zero flanks) and `bg_active` (elevated diffuse signal inside regulatory peaks), or a single background state (`--background-model single`).
  - **Motifs:** for each curated motif $m$ of trimmed length $L_m$, both forward (`+`) and reverse-complement (`-`) states (`--revcomp`, default), each emitting exactly $L_m$ consecutive positions in one transition.
- **Inference:** exact length-grouped semi-Markov inference finds a non-overlapping segmentation:
  - Every motif call pays an explicit entry transition cost ($\log \pi_m$, analogous to an $L_0$ penalty), preventing self-fragmentation and overlapping duplicate hits (`0%` overlap by construction).
  - Reverse-complement motifs share the parent motif's transition mass equally (`pi_m / 2` per strand).
- **Forward–Backward Posterior Inference & MEA Decoding (`--decode-mode posterior`, default):**
  - Computes the exact length-grouped log partition function $\log Z$ and per-hit posterior probabilities under the same semi-Markov scoring distribution whose MAP segmentation is the Viterbi path, reporting two complementary `[0, 1]` confidence metrics per hit:
    - **`posterior_prob`**: exact segment posterior $P(\text{motif } m \text{ at } [s, e) \mid X, S)$ summed over all valid segmentations containing that exact call.
    - **`motif_occupancy`**: mean per-position any-motif posterior occupancy across $[s, e)$, i.e., $1 - P(\text{bg\_quiet at } t) - P(\text{bg\_active at } t) \ge \text{posterior\_prob}$.
  - Together, the pair distinguishes **motif-family / shift ambiguity** (moderate `posterior_prob`, high `motif_occupancy`, e.g., competing paralogs) from **borderline background noise** (both moderate). Optional `--min-posterior PROB` and `--min-occupancy PROB` filter calls directly on `posterior_prob` and `motif_occupancy`.
  - **Maximum Expected Accuracy (MEA) Posterior Decoding (`--decode-mode posterior`, default in `hmmmph annotate`):** runs an exact non-overlapping semi-Markov DP over the Forward–Backward posteriors:
    - **`--posterior-mode segment` (default, `--posterior-threshold 0.5`):** maximizes $\sum_{(m,s)} (P(m, s \mid X, S) - \tau)$, cutting shuffled-null FPR `-3.5%` to `-8.7%` and improving ChIP precision, AUPRC, and core promoter grammar while emitting exact `posterior_prob` and `motif_occupancy` on every hit.
    - **`--posterior-mode occupancy` (e.g., `--posterior-threshold 0.4`):** maximizes $\sum_{(m,s)} \left[\sum_{t=s}^{s+L_m-1}(P(\text{any}_t \mid X, S) - \tau) + \epsilon \log P(m, s \mid X, S)\right]$ over placements with $P(m, s) \ge 0.05$, rescuing loci where posterior mass is split across competing paralogs, palindromes, or 1-bp shifts.
  - Pass `--decode-mode viterbi` for maximum-throughput MAP Viterbi decoding (with optional `--posteriors` to score Viterbi hits).

---

## Joint Sequence + Attribution Emission

Each candidate motif placement $(m, i)$ covering `[i, i + L_m)` scores both sequence and attribution evidence against the corresponding background span:

### 1. Sequence Term (Dirichlet-Smoothed PWM)
- Motif PWMs are smoothed toward empirical background nucleotide frequencies estimated from `--ohe` (`--pwm-pseudocount 1.0`, weighted by each motif's TF-MoDISco seqlet count).
- Sequence log-probabilities are weighted by `--seq-weight 0.4` (suppressing sequence-only false positives on zero-attribution windows while improving recall, ChIP F1, and shuffled-null FPR over attribution-only or lower-weight scoring).
- **Length-capped sequence LLR (`--seq-weight-cap-len 10.0`):** for motifs longer than $L_\text{cap} = 10$ bp, smoothed log-PWMs are interpolated toward `bg_log_freqs` with weight $L_\text{cap} / L_m$. This bounds the sequence bonus of 40–50 bp repeats/composites while preserving $\log p_m \le 0$ for exact branch-and-bound lazy PWM scoring.

### 2. Attribution Modes (`--attr-mode`)
- **`projected` (default):** OHE-projected actual contributions only (`contrib_scores`, 1 channel per position). Achieves the lowest shuffled-null FPR (`<1 hit/kb`), sharpest hit-centered assay metaplots, highest CWM cosine similarity and profile projected $R^2$, and works directly with both `.npz` arrays and scalar contribution BigWigs (`--attr-bw` + `--fasta`).
- **`hybrid`:** combines OHE-projected actual contribution scores (`contrib_scores`, weight `--hybrid-proj-weight 0.5`) with full 4-channel hypothetical contributions (`hypothetical_contribs`). Requires dense hypothetical `.npz` inputs and maximizes combined projected + hypothetical $R^2$.
- **`hypothetical`:** 4-channel hypothetical contributions only. Maximizes hypothetical $R^2$ at higher shuffled-null FPR.

### 3. Emission Likelihood Models (`--emission-model`)
- **`gaussian_bayes` (default):**
  - Uses a **shared variance** $\sigma^2$ between motif states and `bg_active`, eliminating the per-motif variance arbitrage that caused degenerate patterns to win on quiet windows or high-variance motifs to act as "garbage collectors" on strong peaks.
  - Analytically marginalizes positive motif amplitude $\alpha > 0$ under an empirical positive-amplitude prior fitted per motif from TF-MoDISco seqlet windows via `fit_alpha_priors` (using robust `max(IQR / 1.349, 1.483 * MAD)` scaling). By default (`--alpha-prior seqlet`), `hmmmph annotate` uses a seqlet-centered truncated-normal prior $\mathcal{N}_+(\mu_m, \tau_m^2)$; pass `--alpha-prior half_normal` for a zero-centered half-normal prior $\mathcal{N}_+(0, \tau_{\text{rms},m}^2)$ with $\tau_{\text{rms},m} = \operatorname{clip}(\sqrt{\mu_m^2 + \tau_m^2}, 0.75, 2.0)$ to boost sensitivity on moderate-amplitude sites while preserving `0.00/kb` zero-attribution FPR.
  - Weak-amplitude and negative-$\alpha$ placements are penalized directly inside Viterbi DP rather than post-filtered after traceback.
- **`student_t`:** heavy-tailed per-position Student-t likelihood (`--student-t-df 4.0`) with a Log-Normal prior on $\alpha > 0$ (Laplace approximation). Useful when attribution maps have extreme heavy-tailed outliers (~6–7× slower than `gaussian_bayes`).
- **`gaussian` (legacy):** plug-in MLE Gaussian with `apply_sigma2_floor` (`--sigma2-floor-frac 1.0`), retained for backwards compatibility and benchmarking.

---

## Automatic Calibration & Diffuse-Pattern Mitigation

Real attribution maps are strongly heteroscedastic: flanks are near zero while peak interiors carry diffuse elevated background, and TF-MoDISco profile-head outputs often contain low-IC 35–50 bp diffuse background clusters alongside crisp 4–14 bp TF motifs. `hmmmph annotate` handles this automatically:

1. **Two-state background calibration (`--background-model two_state`):**
   - `bg_quiet` scale is estimated from the robust median background scale (`fit_student_t_scale`).
   - `bg_active` scale is estimated from the empirical upper quantile of background attribution variance (`fit_active_bg_scale`, default `--active-bg-quantile 85.0`), floored at `--active-bg-floor-frac 0.25` × median seqlet residual variance so sparse single-TF ChIP-seq peaks (whose flanks are >90% near-zero) do not collapse the active noise scale. Raise `--active-bg-quantile` (e.g., `90`) to call fewer, stronger hits; lower it to increase sensitivity.
2. **Trim-before-filter (`--decode-cwm-trim-threshold 0.3`):**
   - Padded TF-MoDISco flanks are cropped to each motif's `contrib_scores` support span *before* computing SNR, mean IC, and seqlet coherence. This preserves genuine short motifs (4–5 bp Inr / TATA) without letting 40+ empty flank bases dilute their metrics.
3. **Diffuse & incoherent motif filtering:**
   - `--min-snr 0.05` drops near-zero-energy patterns. Raise to e.g. `--min-snr 0.25` if you also want to exclude weak, low-SNR repeat elements (such as flanking Alu copies) while retaining active core TFs and transcribed elements.
   - `--min-mean-ic 0.4` removes flat, low-information-content background-composition clusters.
   - `--min-seqlet-cosine 0.4` (`fit_seqlet_coherence`) removes incoherent clusters whose member seqlets do not consistently resemble the cluster mean CWM.
4. **Length-neutral transitions (`--length-neutral-transitions`, default enabled):**
   - In a standard semi-Markov chain, a length-$L$ motif skips $L$ background self-transitions (`log_stay < 0`), giving 50 bp patterns a `+3` nat structural discount over 8 bp motifs. Compensating `(L - 8) * log_stay` restores length fairness across 4–50 bp motifs.
5. **Seqlet-weighted transition priors (`--prior-mode seqlet`, `--seqlet-exponent`):**
   - Weights motif entry probabilities by smoothed TF-MoDISco seqlet counts `(n_m + 10) ** seqlet_exponent` (total mass `1 / expected_gap`, default `--seqlet-exponent 1.0`), preventing rare 20-seqlet patterns from stealing hits from abundant core motifs. Pass `--seqlet-exponent 0.5` for sublinear weighting on multi-TF chromatin assays where moderate-count TFs (`NRF1`, `CREB1`, `YY1`) otherwise pay a multi-nat penalty relative to dominant `GATA1`/`SP1` patterns.

---

## Short-Motif Behavior

Short core-promoter and initiator motifs (4–5 bp Inr, CA, TA) are a primary motivation for HMMMPH:

- **Zero self-fragmentation & zero overlaps:** unlike $L_1$-regularized linear reconstruction (Fi-NeMo), semi-Markov Viterbi cannot split a single TATA box into overlapping TA copies or double-call shifted copies of self-similar motifs.
- **Preserved through trimming:** CWM-core trimming keeps 4–5 bp motifs compact and sharp during both calibration and decoding.
- **High precision:** combining `--prior-mode seqlet`, `--seq-weight 0.4`, `projected`, and segment-MEA posterior decoding (`--posterior-threshold 0.5`) maintains high short-motif recall and sharp canonical promoter positioning without firing on quiet flanks.

For the complete pre-redesign mathematical audit and rationale behind each modeling decision, see [historical_notes/architecture_review_and_redesign.md](../historical_notes/architecture_review_and_redesign.md).
