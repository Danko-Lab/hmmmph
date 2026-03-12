# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**HMMMPH** (Hidden Markov Model Motif Phinder) is a Python bioinformatics tool for annotating attribution maps from sequence-to-function deep learning models. Given a curated set of transcription factor (TF) binding motifs (produced via TFModisco + manual curation), the goal is to map those motifs back onto raw attribution maps — explaining each attribution map as a sparse composition of known motifs plus background.

## Development Setup

No environment is configured yet. Expected stack based on `.gitignore`:
- Python with `uv` or `pip`/`venv`
- Testing via `pytest`
- Linting/formatting via `ruff`

Once configured, typical commands will be:
```bash
pytest                    # run all tests
pytest tests/test_foo.py  # run a single test file
ruff check src/           # lint
ruff format src/          # format
```

## Architecture

The project is in early design phase. See `notes/idea_log.md` for full design discussion.

The chosen approach is a **semi-Markov HMM** (or fully Markovian with chained states per motif position):

- **States:** one background state + one state per motif type; motif states emit exactly $L_m$ consecutive positions
- **Observations:** joint $(b_i, a_i)$ — DNA base identity and continuous attribution score — at each position
- **Emission:** $p_m(b_i \mid j) \times \mathcal{N}(a_i \mid \alpha_m \cdot f_{m,j}(b_i),\ \sigma^2)$, where the base term uses a PWM and the attribution mean is scaled by a per-instance amplitude $\alpha_m$ and position-wise information content $I_{m,j} = 2 - H_{m,j}$
- **Inference:** Viterbi (best segmentation) or forward-backward (posterior)
- **Amplitude $\alpha_m$:** estimated via closed-form MLE per candidate occurrence, or integrated out with a Bayesian prior

Key data types in scope:
- **Attribution maps**: per-position, per-nucleotide importance scores (e.g., from DeepLIFT/SHAP)
- **Motifs**: curated seqlets from TFModisco, likely represented as PWMs or mean attribution patterns
- **Output**: per-map annotations of motif identity + position

Source layout:
- `src/` — library code (empty, to be populated)
- `tests/` — unit/integration tests (empty)
- `scripts/` — analysis/utility scripts (empty)
