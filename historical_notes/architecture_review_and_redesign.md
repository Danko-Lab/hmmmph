# Architecture Review & Redesign Plan

> **Implementation status:** Phases 1–3 of this redesign have been implemented and benchmarked on K562 PRO-cap BPNet ([`docs/benchmarks.md`](../docs/benchmarks.md)). The production defaults are `--emission-model gaussian_bayes --attr-mode hybrid --background-model two_state --active-bg-quantile 80.0 --seq-weight 0.25 --prior-mode seqlet --expected-gap 20.0 --revcomp` (with `--attr-mode projected` as the high-precision / low-FPR alternative). The audit below is retained as the mathematical rationale for those changes.

This document audits the pre-redesign mathematical formulation, calibration design, and implementation of HMMMPH as an alternative to [Fi-NeMo](https://github.com/kundajelab/Fi-NeMo) for motif instance calling on deep learning attribution maps, and lays out the phased redesign plan.

For current documentation, see:
- [`docs/benchmarks.md`](../docs/benchmarks.md) — K562 PRO-cap accuracy, calibration, and full-dataset runtime/RSS benchmarks
- [`docs/architecture.md`](../docs/architecture.md) — current subpackage architecture and execution pipeline
- [`docs/model-and-calibration.md`](../docs/model-and-calibration.md) — current emission, calibration, and diffuse-pattern filters
- [`historical_notes/idea_log.md`](idea_log.md) — original modeling brainstorm
- [`historical_notes/calibration_handoff.md`](calibration_handoff.md) — historical pre-redesign overcalling observations

---

## 1. Executive Summary

The core motivation for HMMMPH remains strong: **a semi-Markov HMM has a genuine structural advantage over Fi-NeMo for short and self-similar motifs**.

- Fi-NeMo solves a continuous $L_1$-regularized linear reconstruction problem ($\min_{c \ge 0} \frac{1}{2}\|A - \sum c_{m,i} \tilde{F}_{m,i}\|_2^2 + \lambda \|c\|_1$). Because $L_1$ is linear in amplitude, splitting weight across collinear/shifted motif copies ($0.5 + 0.5 = 1.0$) incurs the same penalty as a single placement, and short unit-norm templates can steal isolated high-attribution positions.
- A semi-Markov HMM enforces **mutually exclusive (non-overlapping) placement** with an **$L_0$-like entry penalty** ($\log \pi_m$) per instance. One `TATA` pays one transition penalty, whereas fragmenting it into two or three `TA` calls pays multiple transition penalties.

However, the **current emission model, variance calibration, and preprocessing pipeline** undermine this advantage and directly produce the failure modes observed on real data (sequence-only overcalling, counts-head instability, missed reverse-strand sites, and short-motif attrition).

---

## 2. Mathematical Audit of the Current Model

### 2.1 Exact Motif-vs-Background Log-Score Decomposition

In `src/hmmmph/emission.py` and `src/hmmmph/viterbi.py`, a motif $m$ of length $L$ with variance $\sigma_m^2$ starting at position $i$ competes against $L$ consecutive background positions with variance $\sigma_\text{bg}^2$. The net Viterbi advantage of motif $m$ over background is:

$$
\Delta(m, i)
= \underbrace{\sum_{j=0}^{L-1} \log \frac{p_m(b_{i+j} \mid j)}{p_\text{bg}(b_{i+j})}}_{\text{(A) PWM log-odds}}
+ \underbrace{2L \log \frac{\sigma_\text{bg}^2}{\sigma_m^2}}_{\text{(B) Gaussian norm diff}}
+ \underbrace{\frac{1}{2}\|A_i\|_F^2 \left(\frac{1}{\sigma_\text{bg}^2} - \frac{1}{\sigma_m^2}\right)}_{\text{(C) Energy-variance diff}}
+ \underbrace{\frac{\langle A_i, F_m \rangle_F^2}{2\sigma_m^2 \|F_m\|_F^2}}_{\text{(D) Explained variance}}
+ \underbrace{\log \pi_m - L \log\!\left(1 - \sum_{k=1}^K \pi_k\right)}_{\text{(E) Transition prior}}
$$

Every major empirical failure in `notes/calibration_handoff.md` follows directly from terms (A)–(E).

---

### 2.2 Unconstrained Plug-In MLE $\hat{\alpha}$ Pathologies

In `src/hmmmph/emission.py`, the amplitude $\hat{\alpha} = \langle A_i, F_m \rangle_F / \|F_m\|_F^2$ is unconstrained in $(-\infty, \infty)$ and plugged directly into the Gaussian log-likelihood. This causes three distinct failures:

1. **Sequence-only overcalling on zero-attribution DNA (FIMO behavior):**
   Under the default `apply_sigma2_floor(..., floor_frac=1.0)` (`src/hmmmph/params.py`), $\sigma_\text{bg}^2$ is raised to $\text{median}(\sigma_m^2)$ and all motifs with $\sigma_m^2 \le \sigma_\text{bg}^2$ are floored to $\sigma_m^2 = \sigma_\text{bg}^2$. For those motifs, terms (B) and (C) vanish. On a completely quiet region ($A_i \approx 0$), setting $\hat{\alpha} = 0$ makes the motif's attribution likelihood **identical** to background—imposing zero penalty for missing attribution. Meanwhile, a conserved 8–12 bp consensus sequence match yields **+11 to +18 nats** in term (A), easily overcoming term (E) ($\approx -7$ to $-9$ nats for $K = 100, \text{expected\_gap} = 20$). Half of random near-zero noise fluctuations produce $\hat{\alpha} > 0$ and survive post-filtering. Thus, unbound genomic sequence matches fire even with essentially zero attribution.

2. **Negative-$\alpha$ and weak-$\alpha$ shadowing inside Viterbi DP:**
   Because `explained = inner**2 / f_sq_norm` squares the dot product (`src/hmmmph/emission.py`), anti-correlated windows ($\hat{\alpha} < 0$) receive the **exact same positive emission bonus** during Viterbi DP as positively correlated windows. `filter_negative_alpha` and `min_alpha` are only applied *after* traceback (`src/hmmmph/viterbi.py`). Consequently, an anti-correlated or weak-$\alpha$ motif can win a span inside Viterbi, block the true motif, and then be silently discarded post-hoc.

3. **Scale-invariant blowup of weak templates:**
   Term (D) depends only on the unit direction $F_m / \|F_m\|_F$, ignoring template magnitude $\|F_m\|_F$. A weak, noisy pattern can explain a large signal by taking an implausibly large $\hat{\alpha} \gg 1$, necessitating the heuristic `--min-snr` filter.

---

### 2.3 Variance Arbitrage ($\sigma_m^2$ vs. $\sigma_\text{bg}^2$) and Test-vs-Production Mismatch

Real attribution maps exhibit extreme spatial heteroscedasticity: as recorded in `tests/test_params_floor.py`, raw global background variance is $\sigma_\text{bg,raw}^2 \approx 3.6 \times 10^{-7}$, whereas within-peak positive-pattern seqlet residual variance is $\sigma_\text{pos}^2 \approx 2\text{–}6 \times 10^{-5}$ (~100× larger), and negative-pattern residual variance is $\sigma_\text{neg}^2 \approx 2\text{–}5 \times 10^{-7}$.

Comparing heterogeneous per-motif $\sigma_m^2$ against $\sigma_\text{bg}^2$ creates arbitrage in **both** directions:

- **$\sigma_m^2 < \sigma_\text{bg}^2$ (low-variance arbitrage):** Term (B) grants a structural normalization bonus $+2L\log(\sigma_\text{bg}^2 / \sigma_m^2) > 0$ on quiet windows, causing degenerate low-variance patterns to fire everywhere (addressed by `floor_frac=1.0`).
- **$\sigma_m^2 > \sigma_\text{bg}^2$ (high-variance "garbage collector" arbitrage — still active for the top 50% of motifs under `floor_frac=1.0`):** Term (C) is strictly positive:
  $$\frac{1}{2}\|A_i\|_F^2 \left(\frac{1}{\sigma_\text{bg}^2} - \frac{1}{\sigma_m^2}\right) > 0$$
  **even when $\langle A_i, F_m\rangle_F = 0$**. Any high-attribution window (strong enhancers, uncatalogued motifs, or reverse-complement instances) gives a massive energy bonus to whichever motif has the largest $\sigma_m^2$, simply because a wider Gaussian tolerates large $\|A_i\|^2$ more cheaply than $\sigma_\text{bg}^2$. This directly explains the counts-head observation in `notes/calibration_handoff.md` that overcalled motifs often had substantial CWM energy and moderate $\alpha$.
- **70× attribution dilution from flooring $\sigma_\text{bg}^2$:** Raising $\sigma_\text{bg}^2$ from $\sim 3.6 \times 10^{-7}$ to $\text{median}(\sigma_m^2) \approx 2.5 \times 10^{-5}$ shrinks term (D) by ~70× for moderate motifs and weaker peaks while leaving PWM term (A) unscaled, shifting the decoder toward pure sequence scanning.
- **Contradiction between synthetic tests and production calibration:** `tests/test_short_motif_assessment.py`, `src/hmmmph/emission.py` (docstring), and `README.md` all analyze an "$L$-proportional noise-rejection penalty" that only exists when $\sigma_m^2 < \sigma_\text{bg}^2$ (e.g., $\sigma_m^2 = 0.1, \sigma_\text{bg}^2 = 1.0$). Under the production default `floor_frac=1.0`, $\sigma_m^2 \ge \sigma_\text{bg}^2$ always holds, so that penalty is zero or inverted on real data.

---

### 2.4 Missing Reverse-Complement Motif States

TF-MoDISco aligns reverse-complement seqlets (`is_revcomp == True`) into a single canonical orientation per pattern (`src/hmmmph/io.py`), while raw genomic attribution maps contain binding sites on both strands.

Without reverse-complement motif states:
- ~50% of genuine asymmetric motif instances cannot be matched in their true orientation.
- Unexplained reverse-strand attribution peaks retain high $\|A_i\|_F^2$, incentivizing wrong motifs (high-$\sigma_m^2$, palindromic, or short motifs) to fire over them to avoid background's $\|A_i\|_F^2 / (2\sigma_\text{bg}^2)$ penalty. This degrades both **recall** and **precision**.

---

### 2.5 Locus-to-Locus Dynamic Range (Profile vs. Counts Heads)

A single global $\sigma^2$ assumes stationary noise across all loci. In BPNet/ChromBPNet/ProCapNet—and especially in **counts-head** attributions—peak attribution magnitudes vary by 10×–100× across sequences:
- On a 5×-stronger peak, term (D) grows by **25×**, allowing poor shape matches ($\cos\theta \approx 0.25$) to overcome the transition cost.
- On a 0.2×-weaker peak, term (D) shrinks by **25×**, causing high-cosine genuine motifs to be missed.
- Because the Gaussian likelihood is quadratic in residuals without saturation or goodness-of-fit ($R^2$/cosine) control, counts-head runs are especially prone to both overcalling on high-count peaks and undercalling on low-count peaks.

---

### 2.6 Hypothetical (`hypothetical_contribs`) vs. Projected (`contrib_scores`) Attributions

HMMMPH scores full 4-channel `hypothetical_contribs` against `mean_hyp_contrib` templates:

- **1-bp-broken / cryptic site false positives:** At a broken motif (e.g., `AATA` instead of `GATA`), actual/projected contribution (`contrib_scores = hyp * OHE`) at position 0 is near zero or negative because the motif does not bind. However, the *hypothetical* contribution for mutating `A → G` is strongly positive (creating a `GATA` site), so the 4-channel hypothetical vector still aligns positively with `mean_hyp_contrib`. Fi-NeMo defaults to projected `contrib_scores` (CWM) specifically to prevent cryptic-site calls.
- **Short-motif tradeoff:** For very short motifs ($L = 2\text{–}4$, e.g., `CA`/`TA` Inr), projected `contrib_scores` has only $L$ nonzero scalars, so hypothetical channels carry genuinely useful directional contrast against non-consensus bases. An ideal formulation supports projected mode and/or a hybrid mode that requires positive observed-base attribution agreement alongside hypothetical channels.
- **Zero-sum 3-DOF vs. 4-DOF mismatch:** Mean-centered 4-channel hypothetical attributions have 3 independent degrees of freedom per position, not 4. Dividing by $4L$ in `fit_sigma2` (`src/hmmmph/params.py`) *underestimates* $\sigma^2$ by $3/4$ (note: the docstring in `params.py` has this ratio inverted as `4/3`), and using $4L$ in the Gaussian log-likelihood overweights attributions by $4/3$ relative to PWM/transitions.
- **Sequence double-counting:** Adding unweighted PWM log-odds on top of 4-channel attributions (which already encode nucleotide preference) double-counts sequence identity and destabilizes the balance between sequence and attribution evidence whenever $\sigma^2$ shifts.

---

### 2.7 PWM Modeling Issues

- **Hard clipping at `1e-9` without pseudocounts (`src/hmmmph/emission.py`):** TF-MoDISco `sequence` matrices are raw empirical frequencies across seqlets. Any unobserved base in a smaller motif cluster gets clipped to `1e-9`, imposing a **$-20.7$ nat** log-probability cliff ($-19.3$ nats vs. uniform background) on a single-base variant. This disproportionately penalizes genuine instances of lower-seqlet motifs.
- **Hardcoded uniform background frequencies (`bg_freqs = 0.25`):** `src/hmmmph/cli.py` never estimates empirical nucleotide composition from `ohe.npz`. In GC-rich promoters and CpG islands (common in PRO-cap and ATAC-seq), GC-rich motifs receive several nats of spurious PWM bonus everywhere.

---

## 3. Implementation & Pipeline Bugs

| # | Location | Bug / Issue | Impact |
|---|---|---|---|
| 1 | `src/hmmmph/cli.py` (`_run_annotate`, L374–403)<br>`scripts/sweep_calibration_profile.py` (L484–560) | `snr` and `mean_ic` filtering run on **untrimmed** motifs (e.g., $L=30$) *before* `trim_motifs_by_contrib_scores` crops them to their core ($L=2\text{–}6$), while `sigma2` was already fitted on trimmed cores. | Dilutes short motifs' `snr` and `mean_ic` by 5×–15×, preferentially dropping short motifs. |
| 2 | `src/hmmmph/calibration.py` (`cwm_support_span`, L18)<br>`src/hmmmph/io.py` (`contribution_support_span`, L116) | `sigma2` calibration trims via `max(abs(mean_hyp_contrib))`, whereas decoding trims via `sum(abs(contrib_scores))`. | $\sigma_m^2$ is estimated over a different column span than the one scored during decoding. |
| 3 | `src/hmmmph/emission.py` (L273, L336–337) | Unchecked division by `f_sq_norm` when `f_sq_norm == 0.0`. | Can emit `NaN` scores/alphas via Python API, `--min-snr 0`, or edge-case trims. |
| 4 | `src/hmmmph/io.py` (`load_attribution_maps`, L346–401) | No validation distinguishing dense hypothetical attributions from sparse OHE-masked projected attributions. | Passing projected `attr.npz` against dense `mean_hyp_contrib` silently inflates residuals and shrinks $\hat{\alpha}$. |
| 5 | `src/hmmmph/cli.py` (`_sample_bg_windows`, L106–124)<br>`scripts/sweep_calibration_profile.py` (L54–70) | Builds a full $O(n \cdot N)$ Python list of `(am, col)` tuples in memory before subsampling 20,000 entries (contradicting its docstring). | High memory/startup overhead on large datasets (e.g., 10k × 1kb = 10M tuples). |
| 6 | `src/hmmmph/report.py` (L473–476, L511) | `n_seqs_total` is computed from the TSV, which omits 0-hit sequences (`write_annotations`), so `n_seqs_total == n_seqs_annotated` always; `motif_length` reflects untrimmed H5 width instead of decoded width. | Inflates `annotations_per_seq` and `seq_pct`; misreports decoded motif lengths. |
| 7 | `src/hmmmph/params.py` (L274) | Transition threshold docstring writes `L / expected_gap + log(K * expected_gap)`; actual threshold vs. $L$ background steps is `log(K * expected_gap) - L / expected_gap`. | Incorrect sign in calibration documentation. |
| 8 | `README.md` (L71) | Documents `--chunk-size` default as `32`; `src/hmmmph/cli.py` (L214) defaults to `1`. | Minor documentation drift. |

---

## 4. Proposed Redesign Plan

### Phase 1 — High-Impact Structural & Pipeline Fixes

These fixes are low-risk, self-contained, and eliminate clear bugs before changing the core emission likelihood.

1. **Add reverse-complement motif states & strand-aware annotations:**
   - Add `strand: str = "+"` (`"+"` or `"-"`) to `Annotation` (`src/hmmmph/types.py`) and output TSV (`src/hmmmph/io.py`).
   - Add a helper `reverse_complement_motif(motif)` that reverses columns and swaps base rows `(A↔T, C↔G)` (`idx = [3, 2, 1, 0]`) for both `pwm` and `mean_hyp_contrib` (and `contrib_scores`).
   - Expose `--revcomp` / `--no-revcomp` on `hmmmph annotate` (default `--revcomp`; use `--no-revcomp` for stranded PRO-cap motifs when patterns are already strand-specific).
   - Split per-motif prior mass across strands (so doubling states does not double total motif transition probability).

2. **Enforce $\alpha > 0$ inside emission scoring (not post-hoc):**
   - Replace `explained = inner**2 / f_sq_norm` with non-negative constrained amplitude $\hat{\alpha}_+ = \max(0, \langle A_i, F_m \rangle_F / \|F_m\|_F^2)$ (or under a positive prior in Phase 2), so anti-correlated matches cannot win Viterbi DP spans and shadow genuine hits.
   - Guard `f_sq_norm <= 0` safely (score `-inf`, `alpha = 0.0`).
   - If a minimum amplitude threshold `--min-alpha` is set, enforce it inside the emission score (masking starts with $\hat{\alpha} < \alpha_{\min}$ to `-inf`) rather than deleting hits after traceback.

3. **Unify trimming and fix trim-then-filter ordering:**
   - Trim motifs **once** up front using a single canonical support span (derived from `contrib_scores` when available, falling back to `hypothetical_contribs`), and apply those exact same spans to seqlet windows for calibration.
   - Compute `snr`, `mean_ic`, and `informative_cols` on the **trimmed** motifs so short motifs ($L=2\text{–}6$) are evaluated on their actual cores rather than 30 bp TF-MoDISco windows.

4. **Fix PWM scoring and empirical background frequencies:**
   - Apply Dirichlet pseudocounts to PWMs using seqlet counts:
     $$p_m^\text{smooth}(b \mid j) = \frac{n_m \, p_m(b \mid j) + c \, p_\text{bg}(b)}{n_m + c}$$
     (with e.g. $c \approx 1\text{–}5$, or a sensible floor when $n_m$ is unavailable), eliminating the `1e-9` cliff.
   - Estimate `bg_freqs` empirically from `ohe.npz` (with an option for uniform or per-sequence GC background).
   - Expose a configurable PWM weight $\beta_\text{seq} \ge 0$ (allowing direct ablations of $\beta_\text{seq} = 0$ attribution-only vs. mild sequence priors like $\beta_\text{seq} \in [0.1, 0.5, 1.0]$).

5. **Fix auxiliary pipeline & reporting bugs:**
   - Rewrite `_sample_bg_windows` to sample `(seq_idx, col)` directly in $O(\text{max\_windows})$ time and memory.
   - Add an attribution-representation check/warning in `load_attribution_maps` (detecting whether `attr.npz` is OHE-masked projected vs. dense hypothetical).
   - Fix `report.py` (`n_seqs_total` optional CLI arg or metadata header; report decoded trimmed lengths if available) and correct the docstrings in `params.py` and `README.md`.

---

### Phase 2 — Principled Emission & Background Model Redesign

To resolve sequence-only FIMO overcalling, variance arbitrage, and counts-head dynamic-range breakdown simultaneously, replace the current unconstrained-MLE heteroscedastic Gaussian with the following components:

#### 2.1 Empirical Positive Prior on Amplitude ($\alpha \sim \mathcal{N}_+(\mu_m, \tau_m^2)$)

Because each template $F_m$ is the mean across TF-MoDISco seqlets, true motif instances have amplitudes distributed around $\alpha \approx 1$, not $\alpha = 0$. Estimate $(\mu_m, \tau_m^2)$ directly from the motif's seqlet windows (with sensible shrinkage/bounds, e.g., $\mu_m \approx 1, \tau_m \in [0.3, 1.0]$).

Under a shared noise variance $\sigma^2$ (no variance arbitrage!) and truncated-normal prior $\alpha \sim \mathcal{N}_+(\mu_m, \tau_m^2)$, the exact marginal log-likelihood ratio against background is closed-form and $O(1)$ per position:

$$
v_\text{post} = \left(\frac{E_m}{\sigma^2} + \frac{1}{\tau_m^2}\right)^{-1},
\qquad
\hat{\alpha}_\text{MAP} = v_\text{post}\left(\frac{s}{\sigma^2} + \frac{\mu_m}{\tau_m^2}\right)
$$

$$
\log \frac{p(A_i \mid m)}{p(A_i \mid \text{bg})}
= \frac{1}{2}\log\!\left(\frac{v_\text{post}}{\tau_m^2}\right)
+ \frac{\hat{\alpha}_\text{MAP}^2}{2 v_\text{post}}
- \frac{\mu_m^2}{2 \tau_m^2}
+ \log \Phi\!\left(\frac{\hat{\alpha}_\text{MAP}}{\sqrt{v_\text{post}}}\right)
- \log \Phi\!\left(\frac{\mu_m}{\tau_m}\right)
$$

where $s = \langle A_i, F_m \rangle_F$ and $E_m = \|F_m\|_F^2$.

**Properties:**
- **Zero-attribution window ($s = 0$):** Strictly **negative** (Occam penalty $-\frac{1}{2}\log(1 + \tau_m^2 E_m / \sigma^2)$ plus missing-signal penalty), actively rejecting unbound sequence-only PWM matches.
- **Anti-correlated window ($s < 0$):** Strongly negative inside Viterbi DP; never shadows genuine motifs.
- **Weak/degenerate template ($E_m \to 0$):** Attribution LLR $\to 0$ identically; cannot blow up $\hat{\alpha}$ to steal peaks.
- **Genuine match ($s \approx E_m$):** $\hat{\alpha}_\text{MAP} \approx 1$ and full signal gain $\approx E_m / (2\sigma^2)$ is preserved.

#### 2.2 Heavy-Tailed / Scale-Robust Emission & Background Models

Eliminate per-motif $\sigma_m^2 \neq \sigma_\text{bg}^2$ variance arbitrage and handle the 100× quiet-vs-peak variance gap and locus-to-locus scale variation using one (or both) of two clean architectures:

##### Option A — Per-Position Student-$t$ Emission (Recommended First Prototype)
Use the **exact same per-position Student-$t$ density** (shared scale $s_0^2$, degrees of freedom $\nu$, effective per-position DOF $d_0 \in \{1, 3\}$) for both background and motifs:

- Background at position $i$:
  $$\log p(a_i \mid \text{bg}) = C_t - \frac{\nu + d_0}{2} \log\!\left(1 + \frac{\|a_i\|^2}{\nu s_0^2}\right)$$
- Motif $m$ on $[i, i+L)$ (with positive prior-regularized $\hat{\alpha} > 0$, computed in 1–2 fast steps or from closed-form MAP):
  $$\log p(A_i \mid m, \hat{\alpha}) = L \cdot C_t - \frac{\nu + d_0}{2} \sum_{j=0}^{L-1} \log\!\left(1 + \frac{\|a_{i+j} - \hat{\alpha} F_m[:, j]\|^2}{\nu s_0^2}\right) + \log p(\hat{\alpha})$$

**Why this fits real attribution maps:**
- Exact apples-to-apples factorization in semi-Markov Viterbi ($L \cdot C_t$ cancels identically; zero variance arbitrage).
- **Heavy-tailed robustness:** On huge outlier peaks (especially counts head), residuals grow logarithmically rather than quadratically, so a 10× peak cannot brute-force a low-cosine motif to fire.
- **Per-position fidelity:** Each position where $a_{i+j} \approx \hat{\alpha} F_m[:, j]$ drops $\log(1 + r_j^2 / (\nu s_0^2)) \to 0$, while mismatched positions or flat regions where the motif predicts signal pay a real penalty.
- **Fast:** Adds only one length-$L$ scalar log-sum loop per motif/start inside the existing Numba kernel.

##### Option B — Two-State Background HMM (`bg_quiet` + sticky `bg_active`)
Model the spatial structure of attribution maps explicitly with two background states:
- `bg_quiet`: $\mathcal{N}(0, \sigma_\text{quiet}^2)$ ($\sigma_\text{quiet}^2 \approx \text{lower quantile of } \|a_i\|^2$, capturing flat flanks outside peaks).
- `bg_active`: $\mathcal{N}(0, \sigma_\text{active}^2)$ ($\sigma_\text{active}^2 \approx \text{median}(\sigma_\text{seqlet}^2)$, sticky self-transition matching ~100–300 bp peak widths, capturing uncatalogued/flanking peak attribution).
- Motifs compete against `bg_active` at the **same** variance $\sigma_\text{active}^2$ (zero variance arbitrage), paired with the positive $\alpha$ prior from §2.1.
- Only adds a second DP track (`best_quiet[j]`, `best_active[j]`) to Viterbi—preserving $O(N \cdot K)$ complexity.

Options A and B are composable: Option A handles heavy tails and locus-to-locus dynamic range; Option B models peak-vs-flank spatial regimes.

#### 2.3 Attribution Channel Mode: Projected vs. Hypothetical vs. Hybrid

Support explicit `--attr-mode` experiments to resolve the cryptic-site vs. short-motif tradeoff empirically:
1. **`projected` (CWM / `contrib_scores` = `attr * OHE`, matching Fi-NeMo):** 1 DOF/position; immune to 1-bp-broken cryptic sites; couples base identity and attribution directly.
2. **`hypothetical` (full 4-channel `hypothetical_contribs`, 3-DOF calibrated):** Maximizes directional information for short ($L=2\text{–}4$) motifs, with proper 3-DOF scaling.
3. **`hybrid` (hypothetical + observed-base consistency):** Scores 4-channel hypothetical attributions while also penalizing negative/zero observed-base attribution at high-importance motif columns (blocking 1-bp-broken cryptic sites while preserving short-motif contrast).

#### 2.4 Motif-Specific Transition Priors

Replace the uniform `pi_m = 1 / (K * expected_gap)` with an option for empirical prevalence weighting (e.g., smoothed seqlet counts $\pi_m \propto (n_m + n_0)^\gamma$, with $\gamma \in [0, 1]$), preventing rare/noisy patterns from competing on equal footing with canonical motifs.

---

### Phase 3 — Evaluation Harness & Benchmarking Against Fi-NeMo

Aggregate `hits_per_seqlet` alone (`scripts/sweep_calibration_profile.py`) can mask simultaneous false positives and false negatives. Build a dedicated evaluation script comparing HMMMPH variants directly against TF-MoDISco seqlets and Fi-NeMo on the same datasets (both **profile** and **counts** heads):

1. **Seqlet recall & localization accuracy:** Fraction of TF-MoDISco seqlets recovered with matching motif identity, strand, and coordinate overlap.
2. **Attribution reconstruction $R^2$:** Fraction of total (and within-peak) attribution energy explained by called hits—Fi-NeMo's primary global quality metric.
3. **Called-hit CWM similarity:** Cosine/Pearson similarity between the empirical average attribution of called instances and the TF-MoDISco template for each motif.
4. **Null / zero-attribution false-positive rate:** Hit rate on shuffled/zeroed attributions (holding DNA sequence fixed) to verify sequence-only FIMO overcalling is eliminated.
5. **Short & self-similar motif stress tests:** Targeted evaluation on PRO-cap `CA`/`TA` initiators, `TATA` vs. `TA` fragmentation, and homotypic/GC-repeat motifs (`SP1`, `KLF`, `ETS`) comparing HMMMPH vs. Fi-NeMo head-to-head.
6. **Updated synthetic unit tests:** Update `tests/test_short_motif_assessment.py` to test realistic peak-vs-quiet heteroscedastic regimes (rather than only $\sigma_m^2 = 0.1 \ll \sigma_\text{bg}^2 = 1.0$) alongside zero-attribution consensus-match rejection and revcomp recovery.

---

## 5. Resolved Design Decisions

1. **Reverse-complement default:** Enable `--revcomp` by default (matching current TF-MoDISco and Fi-NeMo usage in `kundajelab/procap-atlas`), with `--no-revcomp` retained as an explicit opt-out.
2. **Attribution mode:** Support and benchmark all three modes (`projected`, `hypothetical`, and `hybrid`) via `--attr-mode`; `hybrid` is the expected frontrunner for balancing cryptic-site rejection with short-motif contrast.
3. **Emission & background model:** Prototype **per-position Student-$t$ + positive $\alpha$-prior** first in Phase 2, and also implement/benchmark the **2-state background (`bg_quiet` + sticky `bg_active`)** alongside it once the evaluation harness is in place.
4. **Overlapping motifs:** Keep strict non-overlapping Viterbi as the core invariant (paired with unified core trimming) to preserve HMMMPH's advantage on short and self-similar motifs; only revisit residual peeling if real-data benchmarks reveal significant missed heterodimers.
