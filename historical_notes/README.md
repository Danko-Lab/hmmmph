# Historical Design Notes

This directory preserves early design discussions and pre-redesign audits for historical context. **For current user and developer documentation, see [`docs/`](../docs/):**

- [CLI Reference](../docs/cli.md)
- [Model & Calibration](../docs/model-and-calibration.md)
- [Report QC Guide](../docs/report-guide.md)
- [K562 Benchmarks vs. Fi-NeMo](../docs/benchmarks.md)
- [Architecture & Performance](../docs/architecture.md)

## Archive Index

- [`architecture_review_and_redesign.md`](architecture_review_and_redesign.md) — Mathematical audit of the original plug-in MLE Gaussian model (variance arbitrage, negative-$\alpha$ shadowing, sequence-only overcalling) and phased redesign plan implemented in PR #2.
- [`idea_log.md`](idea_log.md) — Initial brainstorming log comparing template matching, HMMs, sparse coding, and Bayesian matching.
- [`calibration_handoff.md`](calibration_handoff.md) — Pre-redesign overcalling observations and legacy `apply_sigma2_floor` handoff notes (superseded by the `gaussian_bayes` + `two_state` redesign).
