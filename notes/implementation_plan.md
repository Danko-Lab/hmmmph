# Implementation Plan

> **Status: all phases complete — 220 tests passing.**
> The sections below are preserved as design notes; they reflect what was built.

A step-by-step build order for HMMMPH. Each phase should be completed and tested before moving to the next. See `idea_log.md` for the mathematical background behind the design choices here.

---

## Phase 0: Project Scaffolding

- Create `pyproject.toml` declaring the package, dependencies, and tool config:
  - Runtime: `numpy`, `scipy`, `h5py`
  - Dev: `pytest`, `ruff`
  - Optional: `numba` for Viterbi inner loop (add if profiling shows it's needed)
- Initialize environment with `uv` (`uv sync`)
- Create `src/hmmmph/__init__.py` to make it importable

---

## Phase 1: Core Data Types (`src/hmmmph/types.py`)

Define the fundamental data structures before any logic. Everything else depends on these.

**`Motif`**

- `name: str`
- `pwm: np.ndarray` -- shape `(4, L)`, rows = A/C/G/T, cols = positions, values = probabilities (sum to 1 per column)
- `mean_hyp_contrib: np.ndarray` -- shape `(4, L)`, mean hypothetical contribution seqlet from TFModisco; primary template for emission scoring (see Phase 2)

**`AttributionMap`**

- `sequence: str` -- length-N DNA string
- `attributions: np.ndarray` -- shape `(4, N)`, all four channels at every position, including hypothetical attributions for non-observed bases (see note below)

**`Annotation`**

- `motif_name: str`
- `start: int`, `end: int` -- half-open interval `[start, end)` in the input sequence
- `alpha: float` -- estimated amplitude for this instance
- `log_score: float` -- log emission score at $\hat\alpha$

Use `dataclasses.dataclass` or `typing.NamedTuple` for all three.

> **Note on hypothetical attributions:** Attribution methods like DeepLIFT and integrated gradients produce a 4xN matrix where each column contains scores for *all four bases*, not just the observed one. For position $i$ with observed base A, `attr[0,i]` is the actual attribution, while `attr[1,i]`, `attr[2,i]`, `attr[3,i]` are the *hypothetical* attributions -- counterfactual scores showing what the model importance would be if a different base were present. TFModisco uses these hypothetical attributions internally (as `mean_hyp_contrib`) to build its motif templates. The emission model should use the full 4-vector at each position rather than only the observed channel to get the most discriminative signal (see Phase 2g).

---

## Phase 2: Emission Model (`src/hmmmph/emission.py`)

Implement the joint $(b_i, \mathbf{a}_i)$ emission probability. Keep this module pure (no HMM logic) so it can be tested in isolation.

### 2a. Information content

For each motif $m$ and position $j$:

$$H_{m,j} = -\sum_{b} p_m(b \mid j) \log_2 p_m(b \mid j)$$

$$I_{m,j} = 2 - H_{m,j} \quad \in [0, 2]$$

Precompute as a length-$L$ vector per motif. Only needed for the PWM-derived fallback (2b alt).

### 2b. Expected attribution template $\mathbf{F}_m$

The template against which observed attributions are matched. This is a `(4, L)` array per motif.

**Recommended:** set $\mathbf{F}_m$ directly from TFModisco's `mean_hyp_contrib` seqlet -- the mean hypothetical contribution across all seqlets assigned to that pattern. This gives a data-driven 4-vector per position that encodes which bases drive the model's predictions and in which direction, without needing to derive it from the PWM.

**Alternative (PWM-derived):** if hypothetical attributions are unavailable, derive from the PWM and information content:

$$f_{m,j}(b) = I_{m,j} \times p_m(b \mid j)$$

where $I_{m,j} = 2 - H_{m,j}$ is the information content at position $j$. The more conservative $I_{m,j} \times \delta(b = b^\text{con})$ can also be tried.

### 2c. Log emission -- scalar mode (observed base only)

If only actual attributions are available (hypothetical not computed), use the scalar attribution $a_i = \text{attr}[b_i, i]$:

$$\log p_m(b_i \mid j) + \log \mathcal{N}\!\left(a_i \mid \alpha \cdot f_{m,j}(b_i),\ \sigma^2\right)$$

### 2d. Log emission -- vector mode (hypothetical attributions)

When hypothetical attributions are available, use the full 4-vector $\mathbf{a}_i = \text{attr}[:, i]$ and treat all four channels as jointly observed:

$$\log p_m(b_i \mid j) + \sum_{b'} \log \mathcal{N}\!\left(a_{i,b'} \mid \alpha \cdot f_{m,j}(b'),\ \sigma^2\right)$$

This uses the residual between the observed 4-channel attribution and the scaled template at *all* bases, not just the observed one. It is more discriminative and aligns with how TFModisco internally represents motifs. **Use this as the default when hypothetical attributions are present.**

### 2e. Background emission

In scalar mode: $\log p_\text{bg}(b_i) + \log \mathcal{N}(a_i \mid 0,\ \sigma^2_\text{bg})$

In vector mode: $\log p_\text{bg}(b_i) + \sum_{b'} \log \mathcal{N}(a_{i,b'} \mid 0,\ \sigma^2_\text{bg})$

Background base frequencies $p_\text{bg}(b)$: uniform to start, or empirical from the input sequence.

### 2f. MLE for $\hat\alpha$ (closed form)

**Scalar mode:** for a candidate window of motif $m$ starting at position $i$:

$$\hat\alpha = \frac{\displaystyle\sum_{j=1}^{L} a_{i+j-1} \cdot f_{m,j}(b_{i+j-1})}{\displaystyle\sum_{j=1}^{L} f_{m,j}(b_{i+j-1})^2}$$

**Vector mode:** treating the observed window as a 4xL matrix $\mathbf{A}$ and the template as $\mathbf{F}_m$, the MLE is the Frobenius inner product normalized by template energy:

$$\hat\alpha = \frac{\langle \mathbf{A},\, \mathbf{F}_m \rangle_F}{\|\mathbf{F}_m\|_F^2} = \frac{\displaystyle\sum_{j,b} a_{i+j-1,b} \cdot f_{m,j}(b)}{\displaystyle\sum_{j,b} f_{m,j}(b)^2}$$

This is numerically identical to a normalized dot product over the flattened 4L-dimensional vector -- the projection of the observed attribution patch onto the unit template direction. Then plug $\hat\alpha$ back in to get the profile log-score.

### 2g. Precomputed score matrix

Before running Viterbi, compute a score matrix of shape `(K+1, N)` where entry `[m, i]` is the best log-emission score for motif $m$ starting at position $i$ (with $\hat\alpha$ optimized out). Entry `[K, i]` is the background log-emission at position $i`. This cleanly separates emission logic from the decoder.

---

## Phase 3: Viterbi Decoder (`src/hmmmph/viterbi.py`)

The main inference algorithm. Implement as a semi-Markov Viterbi over the precomputed score matrix.

**State space:**

- Background state $B$: emits 1 position per step
- $K$ motif states $M_1, \ldots, M_K$: each emits exactly $L_m$ positions when entered

**DP recurrence** (in log-space):

At each position $i$, track the best log-probability of reaching $i$ with the chain currently in each state:

- Background at $i$:
  $$V_B(i) = \text{score}_\text{bg}(i) + \max\!\Big(V_B(i-1) + \log(1 - \textstyle\sum_m \pi_{b\to m}),\ \max_m V_{M_m}(i-1)\Big)$$

- Motif $m$ ending at $i$ (started at $i - L_m$):
  $$V_{M_m}(i) = \text{score}_m(i - L_m) + V_B(i - L_m - 1) + \log \pi_{b \to m}$$

**Traceback:** store backpointers at each step; reconstruct the annotation list from the optimal path.

**Starting point:** implement the fully-Markovian chain-of-states version first (one HMM state per motif position, forced transitions within a motif). This is compatible with standard HMM tooling and easier to debug. Refactor to the cleaner semi-Markov formulation once the emission model is validated.

> **Note: sparsity handling.**
>
> *Background regions.* The background emission `sum_b log N(attr[b,i] | 0, sigma2_bg)` is centered at zero, so near-zero attribution positions score well under background. `sigma2_bg` must be calibrated to the actual noise level. If set too large, background positions score almost as well under motif states, killing discrimination. If set too small (common in practice — see calibration collapse note below), the background normalization constant dominates over motif states, blocking genuine motif calls entirely.
>
> *Motif selectivity at non-motif positions.* At a position with near-zero attribution, `alpha_hat ≈ 0` and the Gaussian attribution term is nearly identical under motif and background states. **Discrimination comes almost entirely from the PWM term** at such positions. This is acceptable as long as the sequence doesn't coincidentally match the motif consensus.
>
> *Negative alpha is a genuine issue.* The MLE alpha is unconstrained. If a position's attribution is anti-correlated with the template, `alpha_hat < 0`, but the explained variance `<A,F>^2 / ||F||^2` is still positive, so the Gaussian term gives a *good* score regardless. **Post-filter annotations with `alpha <= 0`** — these are anti-pattern matches and biologically meaningless.
>
> *Transition probability scaling with K.* `log_stay = log(1 - sum_m pi_m)` is the main sparsity knob. With many motifs and a shared scalar `trans_motif`, the sum can easily exceed 1 — the current code clamps this but the intent breaks silently. Transition probabilities must be set per-motif and their sum validated to be < 1. A reasonable heuristic: `pi_m ≈ L_m / (K * L_mean * expected_gap_in_bp)` so total motif density stays sensible. **Raise an error if `sum(trans_motif) >= 1`** rather than clamping.
>
> *Primary discriminability lever.* The ratio `sigma2 / sigma2_bg` controls how well the model separates motif from background. Genuine motif instances have `alpha ≈ 2–5` with near-zero residual; background windows have `alpha ≈ 0`. With tightly fitted `sigma2` (from confirmed seqlet residuals) and `sigma2_bg` (from positions outside all TFModisco seqlets), the scale separation is large and the model handles sparsity well.
>
> *Calibration collapse on spatially non-uniform attribution maps.* Sequence-to-function models attribute importance sparsely — signal concentrates at binding sites while most positions are near-zero. This is a general property, not specific to any architecture or output head. As a consequence, `fit_sigma2_bg` (sampling randomly from full-length sequences) returns a very small σ²_bg dominated by quiet off-peak positions, while `fit_sigma2` estimates σ²_m from within-peak seqlet residuals which are much larger. This mismatch causes two failure modes:
>
> — **Pos patterns undercounted**: the normalization constant of a pos motif (L=30, σ²_m=3.69e-5) is +502 nats, while 30 background positions at σ²_bg=3.63e-7 contribute +779 nats. The 277-nat penalty means genuine pos hits can't beat background.
>
> — **Neg patterns overcounted**: degenerate neg patterns (||F||²_F ≈ 4.8e-6) have σ²_m ≈ σ²_bg (the weak template explains almost none of the seqlet variance). Their normalization constant matches background exactly, giving a structural +71-nat per-window advantage over background, well above the ~4.6-nat transition cost. These patterns annotate effectively every window.
>
> **Fix (implemented in `params.apply_sigma2_floor` and `cli._run_annotate`):**
> 1. Raise σ²_bg to at least `median(σ²_m)` — eliminates the normalization gap between pos motifs and background.
> 2. Floor each per-motif σ²_m to `floor_frac × σ²_bg` (default 0.1) — removes the structural normalization advantage of degenerate neg patterns.
> 3. Filter motifs with SNR = ||F||²_F / (4 · L · σ²_m) < `min_snr` (default 0.05) — skips patterns whose template is too weak to discriminate signal from noise regardless of σ² choice.

---

## Phase 4: Forward-Backward (`src/hmmmph/forward_backward.py`)

Defer until after Viterbi is working and validated. Implement the semi-Markov forward-backward to get posterior state probabilities at each position -- useful for soft assignments and uncertainty quantification. See Deferred section for details.

---

## Phase 5: Parameter Handling (`src/hmmmph/params.py`)

> **Note: zero-sum constraint and `sigma2` calibration.**
> Hypothetical contributions from mean-normalized attribution methods (DeepLIFT, integrated gradients with mean normalization) satisfy a per-position zero-sum constraint across the 4 channels: $\sum_b a_{i,b} = 0$. This means the 4-channel Gaussian emission has only 3 effective degrees of freedom per position, not 4. The current model uses 4L DOF (prefactor $-2L$), overcounting by a factor of $4/3$.
>
> This does not affect Viterbi ranking: the overcount cancels almost exactly when comparing motif vs. background log-scores over the same L positions, with a residual of $\frac{1}{2} L \log(\sigma^2_m / \sigma^2_\text{bg})$ that is small when the two variances are similar.
>
> It does affect absolute $\sigma^2$ calibration: a $\sigma^2$ fitted with the 4L model will be ~4/3 larger than the true noise variance. When implementing `fit_from_seqlets()`, either:
> - Project attributions onto the zero-sum subspace first (`attr -= attr.mean(axis=0, keepdims=True)`) and use prefactor $-1.5L$, or
> - Fit with the 4L model and document that $\sigma^2$ is an effective parameter, not a literal noise variance.
>
> Whether the zero-sum constraint holds at all depends on the user's attribution method and preprocessing. Raw gradient×input maps may not satisfy it. Consider making the projection an optional flag in `score_matrix` or `AttributionMap`.

Avoid EM for v1. Set parameters from data directly:

| Parameter                               | How to set                                                                                                                                         |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| $\sigma^2$ (motif noise)                | Estimate from residuals between observed attributions and $\hat\alpha \cdot \mathbf{F}_m$ across a reference set of high-confidence TFModisco hits |
| $\sigma^2_\text{bg}$ (background noise) | Estimate from positions in attribution maps not overlapping any TFModisco seqlet |
| $\pi_{b \to m}$ (transition prob)       | Set to reflect expected motif density, e.g., $\pi \approx L_m / 20$ for ~1 motif per 20 bp                                                         |

**Caution on σ²_bg estimation:** sampling randomly from full-length sequences is correct in principle but systematically underestimates σ²_bg relative to σ²_m on any spatially non-uniform attribution map (the norm for sequence-to-function models, where signal concentrates at binding sites). Always follow `fit_sigma2_bg` with `apply_sigma2_floor` to correct for this.

Store as a `HMMParams` dataclass. Provide a `fit_from_seqlets()` function that takes a set of known hits and estimates $\sigma^2$ empirically.

**Implemented helpers:**
- `fit_sigma2(motifs, windows)` — per-motif σ² from seqlet residuals, mean(residual²)/(4L)
- `fit_sigma2_bg(background_windows)` — σ²_bg from background column vectors
- `apply_sigma2_floor(sigma2, sigma2_bg, floor_frac=0.1)` — prevents calibration collapse by flooring σ²_bg to median(σ²_m) and each per-motif σ² to floor_frac × σ²_bg; returns (σ²_bg_floored, σ²_floored). See Phase 3 note for the failure modes this addresses.
- `make_trans_motif(motifs, expected_gap=20)` — heuristic π_m ∝ L_m / (K · expected_gap), rescaled if sum ≥ 1

---

## Phase 6: I/O (`src/hmmmph/io.py`)

- **Load motifs** from TFModisco HDF5 output (`h5py`): extract PWM and `mean_hyp_contrib` per pattern; load **both `pos_patterns` and `neg_patterns`** as separate `Motif` objects with their native (possibly negative) `mean_hyp_contrib` — do not flip the sign of neg_patterns
- **Load attribution maps** from `.npz` files: shape `(n, 4, N)` arrays. Tries key `arr_0` first (default from `np.savez`), then falls back to the first available key with a stderr warning — needed for compatibility with ChromBPNet and other tools that save with explicit key names (e.g. `attributions=`, `shap_scores=`)
- **Write annotations** to a tab-separated file with columns: `sequence_id`, `motif_name`, `start`, `end`, `alpha`, `log_score`

> **Note: neg_patterns and negative attributions.**
> The model handles negative-attributed motifs correctly provided the template sign matches the attribution sign. For a neg_pattern seqlet, `mean_hyp_contrib` has predominantly negative entries and the observed attribution is also negative; their inner product is positive, giving `alpha_hat > 0`. The post-filter `alpha > 0` therefore remains valid for both pos and neg patterns.
>
> Sign-inconsistent cases — a pos_pattern motif appearing with negative attribution (e.g., context-dependent suppression), or vice versa — will have `alpha_hat < 0` and be filtered out. This is intentional: the tool annotates where the model *attributes signal to* a pattern, not where the sequence merely matches it.
>
> Naming convention: use `"{tf}_pos"` and `"{tf}_neg"` to distinguish pattern types in `Motif.name`. Consider fitting separate `sigma2` values for pos and neg patterns (Phase 5), as their residual noise may differ.

---

## Phase 7: Validation

Build validation in parallel with code -- don't defer it to the end.

### Unit tests (`tests/`)

For each module, write pytest tests that can run without real data:

- **Emission model:** given a synthetic template and attribution array with a known motif planted at a known position, verify $\hat\alpha$ matches the planted amplitude and the profile log-score is highest at the correct position
- **Viterbi:** plant 2-3 motifs at known positions in a synthetic attribution map; verify the decoder recovers them exactly
- **I/O:** round-trip a `Motif` object through HDF5 and verify equality

### Synthetic data fixture

Write a `tests/fixtures/generate.py` script that produces small synthetic attribution maps with known annotations. Check in a few pre-generated examples to `tests/fixtures/` for fast, reproducible tests.

### Real data sanity check

Once the library runs end-to-end, run on a handful of real attribution maps. Verify:

- Viterbi hits overlap substantially with TFModisco seqlets for matching motif types
- Background regions (low absolute attribution) are assigned to the background state
- $\hat\alpha$ values are positive and roughly proportional to peak attribution magnitude

---

## Phase 8: CLI (`src/hmmmph/cli.py`)

Two subcommands implemented as a proper installed entry-point (`hmmmph`):

```bash
hmmmph annotate \
  --motifs motifs.h5 --attr attr.npz --ohe ohe.npz --output annotations.tsv \
  [--expected-gap 20] [--pattern-groups pos_patterns neg_patterns] \
  [--indices 0 1 2] [--keep-negative-alpha] \
  [--sigma2-floor-frac 0.1] [--min-snr 0.05] \
  [--workers N] [-v]

hmmmph report \
  --annotations annotations.tsv --motifs motifs.h5 --output report.html \
  [--pattern-groups pos_patterns neg_patterns] [-v]
```

`hmmmph report` generates a self-contained HTML file with per-motif CWM logos (trimmed, stacked sequence logo), alpha distributions, and a normalised co-occurrence heatmap (Jinja2 template, matplotlib figures embedded as base64 PNGs).

---

## Deferred (v2+)

### Reverse complement motif states

Each motif in v1 is treated as strand-agnostic. In v2, add explicit forward and reverse complement (RC) states. The RC PWM is computed by reversing columns and swapping bases (A<->T, C<->G); the RC template $\mathbf{F}^\text{RC}_m$ is the corresponding reversal of `mean_hyp_contrib` with complemented base rows. The Viterbi state space doubles (one forward + one RC state per motif), and the traceback records strand alongside position. This matters when attribution maps are derived from a strand-aware model or when downstream analysis needs genomic strand coordinates.

### Forward-backward / posterior decoding

Instead of the Viterbi single best path, the semi-Markov forward-backward algorithm computes $P(\text{state} = s \text{ at position } i \mid \text{all observations})$. This is useful when: (a) multiple motifs are plausible at the same location and you want soft assignments, (b) you need calibrated confidence per annotation, or (c) you want to run an E-step for EM-based parameter fitting (see below). Implementation complexity is similar to Viterbi but uses log-sum-exp in place of max, plus a backward pass. Numerical stability requires either the log-domain scaling trick or the standard HMM rescaling approach.

### EM-based parameter fitting

The v1 approach fits $\sigma^2$ and transition probabilities from labeled seqlets. EM would allow unsupervised fitting from unlabeled attribution maps: the E-step uses forward-backward to compute posterior state occupancies and expected emission statistics; the M-step updates $\sigma^2$, $\sigma^2_\text{bg}$, and $\pi_{b \to m}$ in closed form. The template $\mathbf{F}_m$ could also be updated (treating `mean_hyp_contrib` as an initialization). Main risks: can overfit with many free parameters, can get stuck in poor local optima, and is computationally expensive. Recommend adding only if the fixed-parameter approach shows systematic bias on real data.

### Multi-sequence batched inference

**Implemented.** `hmmmph annotate --workers N` uses `concurrent.futures.ProcessPoolExecutor` for inter-sequence parallelism; each sequence is independent and the module-level `_annotate_one` function is pickle-safe for the `spawn` start method on macOS. For the emission score matrix computation (the bottleneck), the $\hat\alpha$ dot products can also be vectorized across positions using `numpy` stride tricks or `scipy.signal.fftconvolve` for the inner product.

### Orientation-aware strand handling

Closely related to RC states, but concerns the output: when annotation positions need to be reported in genomic coordinates (e.g., for BED output relative to a reference genome), the library must track whether the input sequence is the forward or reverse strand and flip coordinates accordingly. This requires passing genomic metadata (chromosome, start, strand) through `AttributionMap` and `Annotation`, and adjusting the I/O layer to emit BED-format output rather than a plain TSV.
