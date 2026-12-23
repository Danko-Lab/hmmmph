# HMM Motif Finder: Design Log

A record of early design discussions about the core modeling approach for HMMMPH.

## Current implementation note

The implemented system is the redesigned semi-Markov HMM over joint (sequence, attribution) observations:

- Supports forward and reverse-complement motif states, two-state background (`bg_quiet` + sticky `bg_active`), and `hybrid` (default: projected `contrib_scores` + 4-channel `hypothetical_contribs`), `projected`, or `hypothetical` attribution modes.
- Default `--emission-model gaussian_bayes` shares variance across motifs and active background and marginalizes positive amplitude $\alpha > 0$ analytically under an empirical truncated-normal prior fitted from TF-MoDISco seqlets (with heavy-tailed `student_t` and legacy plug-in MLE `gaussian` also available).

Current architecture, CLI surface, calibration defaults, and benchmarks live in
[`docs/architecture.md`](../docs/architecture.md), [`docs/model-and-calibration.md`](../docs/model-and-calibration.md), and
[`docs/benchmarks.md`](../docs/benchmarks.md). Keep this file as early design history rather than an
operational handoff.

---

## Problem Statement

Given:
- Attribution maps from a sequence-to-function deep learning model
- A curated list of transcription factor (TF) binding motifs (via TFModisco + manual curation)

Goal: Map the curated motifs back onto the raw attribution maps — i.e., predict which motif occurs at which position, explaining each attribution map as a collection of motif instances plus background.

This is essentially a **motif instance calling** problem on continuous-valued attribution signals, analogous to sequence segmentation or pattern matching with soft evidence.

---

## Candidate Approaches (Overview)

### 1. Template Matching / Cross-Correlation

Slide each curated motif across the attribution map and score similarity at each position.

**Procedure:**
- Represent each motif as a PWM or mean attribution pattern
- Normalize motifs and maps (e.g., z-score within window)
- At each position, compute similarity via Pearson correlation, cosine similarity, or dot product
- Apply non-max suppression to select highest-scoring non-overlapping hits above a threshold

**Pros:** Simple, interpretable, gives localization and score per match
**Cons:** Requires careful normalization; sensitive to small positional shifts

---

### 2. Hidden Markov Model (HMM)

Model the attribution map as a sequence with hidden states corresponding to motif matches or background.

**Setup:**
- **States:** one per motif type + one background state
- **Emission:** each motif state has an expected attribution pattern (mean, covariance); background is modeled as noise
- **Transition:** encourage sparsity (motifs occur sparsely and independently)
- Use the **Viterbi algorithm** to find the best segmentation

**Tools:** Pyro (PyTorch probabilistic programming) or standard HMM packages with custom emissions

---

### 3. Sparse Coding / Convolutional Dictionary Learning

Treat attribution maps as a sparse linear combination of motif templates:

$$A(x) \approx \sum_i \alpha_i M_i(x - l_i) + \epsilon(x)$$

Solve for sparse coefficients $\alpha_i$ indicating motif matches.

**Tools:** scikit-learn `DictionaryLearning`, Lasso-style regression with convolution
**Pros:** Robust to noise; handles overlapping motifs

---

### 4. Bayesian / Probabilistic Matching

Place motifs at candidate positions with priors on spacing, amplitude, and shape. Infer posterior distribution over placements using MCMC or variational inference.

**Pros:** Uncertainty estimates; flexible modeling of motif shape variability

---

### 5. Deep Learning Decoder

Train a CNN or Transformer to predict motif identity and position directly from attribution maps.

**Dataset:** Synthetic examples or weak supervision from high-confidence TFModisco hits
**Output:** Sequence labeling (BIO tags) or object-detection-style predictions (start, end, class)

---

### Practical Recommendation

Start with **template matching + non-max suppression** for initial validation. For more precision, try **sparse coding**. To handle ambiguity and noise gracefully, use **HMM** or a **Bayesian** model. These approaches can be combined: use template matching to propose candidates, then score via a trained classifier or Bayesian model.

**Positional priors** (e.g., motifs tend to cluster near peaks) can be encoded in HMM transition probabilities or as Bayesian priors over placement.

---

## Deep Dive: HMM Emission Model

The HMM approach is particularly appealing as a principled framework. Two challenges must be addressed in the emission distribution:

1. **Attribution-based:** emissions must use attribution weights at each base, not just raw sequence
2. **Amplitude scaling:** different instances of the same motif may have their attribution weights uniformly scaled (same pattern, different heights)

### Semi-Markov HMM Formulation

A **semi-Markov HMM** (also called a generalized HMM, common in gene finding) handles multi-position motifs cleanly by allowing a single hidden state to emit a fixed-length block of observations:

**States:**
- One **background** state emitting individual positions
- One state per **motif type** $m$, which when entered emits exactly $L_m$ consecutive positions

**Transitions:**
- Background → motif $m$ with probability $\pi_{b \to m}$
- Motif $m$ → background immediately after $L_m$ positions

An equivalent fully-Markovian formulation: represent each motif as a chain of $L_m$ states with forced transitions ($p = 1$) through consecutive positions, and zero transitions to any other state mid-motif.

### Emission Model with Amplitude Scaling

Let $T_m = (T_m(1), \ldots, T_m(L_m))$ be the **template attribution profile** for motif $m$ (e.g., mean attribution across known instances from TFModisco).

For a motif instance starting at position $i$, with amplitude scaling parameter $\alpha$, the observed attribution at offset $j$ is modeled as:

$$A(i+j-1) \mid \alpha \sim \mathcal{N}\!\left(\alpha \, T_m(j),\ \sigma^2\right), \quad j = 1 \ldots L_m$$

The joint emission probability over the $L_m$ positions given $\alpha$ is:

$$p(A_{i:i+L_m-1} \mid \text{motif}=m, \alpha) = \prod_{j=1}^{L_m} \mathcal{N}\!\left(A(i+j-1) \mid \alpha T_m(j),\ \sigma^2\right)$$

#### Fitting $\alpha$

**Maximum-likelihood (ML):** solve in closed form:

$$\hat{\alpha} = \frac{\sum_{j=1}^{L_m} A(i+j-1)\, T_m(j)}{\sum_{j=1}^{L_m} T_m(j)^2}$$

Then plug $\hat{\alpha}$ back in to get the emission score.

**Bayesian:** place a prior on $\alpha$ (e.g., $\alpha \sim \mathcal{N}(0, \tau^2)$ or log-normal if amplitude must be positive) and integrate:

$$p(A_{i:i+L_m-1} \mid \text{motif}=m) = \int p(A \mid \alpha)\, p(\alpha)\, d\alpha$$

Both approaches reduce to a scalar emission score for each candidate motif instance.

#### Overfitting Risk with EM

If the full HMM is fit via EM and each motif occurrence gets its own $\alpha$, the parameter count explodes. Practical compromise: **learn a single global $\alpha_m$ per motif type** from a reference set of confirmed instances, then hold it fixed (or apply a hierarchical prior) during segmentation.

### Additional Considerations

| Issue                                | Notes                                                                                                                                 |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| **Positive/negative attributions**   | Template $T_m$ may have negative values; $\alpha$ may need to be unrestricted or a separate state added for "flipped" instances       |
| **Varying motif length**             | Natural in semi-Markov: each motif state occupies exactly $L_m$ positions                                                             |
| **Orientation / reverse complement** | Cleanest to define separate states for forward and reverse complement, each with its own template                                     |
| **Background duration**              | Allow variable-length background runs; keep it simple (i.i.d. noise) or semi-Markov with a duration distribution                      |
| **Heterogeneous noise**              | Per-motif $\sigma^2$ may be tighter than background noise, reflecting more consistent attribution patterns                            |
| **Inference complexity**             | Viterbi for semi-Markov HMM is $O(N \times K)$ × cost of emission evaluation; precompute $\hat{\alpha}$ or integrals at each position |

---

## Deep Dive: Joint Emission Over Base Identity and Attribution

The attribution at each position actually carries **two pieces of information**:

- $b_i \in \{A, C, G, T\}$: the DNA base
- $a_i \in \mathbb{R}$: the continuous attribution score (importance of that base)

These are not independent — positions more important for TF binding have higher attribution scores *and* stronger base conservation. The emission model should capture this jointly.

### Joint Emission Factorization

$$p\!\left((b_i, a_i) \mid S_{m,j}\right) = p_m(b_i \mid j) \times p_m(a_i \mid b_i, j)$$

- **Base term** $p_m(b_i \mid j)$: standard PWM — frequency of each base at position $j$ in motif $m$
- **Attribution term** $p_m(a_i \mid b_i, j)$: Gaussian centered on a mean that depends on both the base and the motif position

**Background state:**

$$p\!\left((b_i, a_i) \mid \text{bg}\right) = p(b_i \mid \text{bg}) \times \mathcal{N}(a_i \mid 0,\ \sigma_\text{bg}^2)$$

### Linking Attribution to Information Content

**Shannon entropy** at position $j$ in motif $m$:

$$H_{m,j} = -\sum_{b \in \{A,C,G,T\}} p_m(b \mid j)\, \log_2 p_m(b \mid j)$$

**Information content** (bits):

$$I_{m,j} = 2 - H_{m,j} \quad \in [0, 2]$$

Positions with $I_{m,j} \approx 2$ are fully conserved (critical for binding); positions with $I_{m,j} \approx 0$ are degenerate (low expected attribution).

### Proposed Emission Model

The expected attribution at motif position $j$, base $b$:

$$\mu_{m,j}(b) = \alpha_m \times f_{m,j}(b)$$

where $f_{m,j}(b)$ encodes how well base $b$ aligns with the motif at position $j$. A simple form:

$$f_{m,j}(b) = I_{m,j} \times \delta(b = b^\text{con}_{m,j})$$

where $b^\text{con}_{m,j}$ is the consensus base. A smoother version uses PWM log-odds or a continuous similarity to the consensus.

The full joint emission for one position:

$$p\!\left((b_i, a_i) \mid S_{m,j}\right) = p_m(b_i \mid j) \times \mathcal{N}\!\left(a_i \mid \alpha_m\, I_{m,j}\, \delta(b_i = b^\text{con}),\ \sigma^2\right)$$

And across the full motif window $i$ through $i + L - 1$:

$$\prod_{j=1}^{L} \left[ p_m(b_{i+j-1} \mid j) \times \mathcal{N}\!\left(a_{i+j-1} \mid \alpha_m\, f_{m,j}(b_{i+j-1}),\ \sigma^2\right) \right]$$

### Possible Enhancements

- **Heavier-tailed distributions:** Student's $t$ instead of Gaussian if attributions have outliers
- **Correlated positions:** a semi-Markov formulation emitting the full block with a covariance matrix across positions captures correlated attribution patterns
- **Vector-valued attributions:** attribution maps typically have 4 channels (A/C/G/T per position); the scalar $a_i$ could be replaced with a 4-vector, using the actual base channel as the signal
- **MLE for $\alpha$:** closed-form solution under the joint base–attribution emission model is derivable and efficient to compute

### Related Literature

- **Gene-finding HMMs:** per-codon-position states; discrete observations only
- **Phylo-HMMs:** joint modeling of sequence + continuous conservation scores — closest analogue
- **Semi-Markov motif finders** (early 2000s): de novo discovery from sequence; same structure, no attribution track
- **TSS prediction / chromatin footprinting:** multiple observation tracks in HMM/factor graph frameworks

---

## Summary of Chosen Design

| Component                | Design choice                                                                |
| ------------------------ | ---------------------------------------------------------------------------- |
| **Model class**          | Semi-Markov HMM (or fully Markovian with chained states per motif position)  |
| **Observations**         | Joint $(b_i, a_i)$ at each position                                          |
| **Base emission**        | PWM: $p_m(b_i \mid j)$                                                       |
| **Attribution emission** | $\mathcal{N}(a_i \mid \alpha_m \cdot f_{m,j}(b_i),\ \sigma^2)$               |
| **Amplitude scaling**    | Per-instance $\alpha_m$; estimated via ML (closed form) or Bayesian integral |
| **Position weighting**   | $f_{m,j}(b)$ informed by information content $I_{m,j} = 2 - H_{m,j}$         |
| **Inference**            | Viterbi (best segmentation) or forward-backward (posterior)                  |
