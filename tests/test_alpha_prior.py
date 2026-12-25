"""Tests for half-normal alpha prior and CLI posterior + half-normal streaming parity."""

from __future__ import annotations

import csv
from pathlib import Path

import h5py
import numpy as np
import pytest

from hmmmph.cli import _build_parser, _run_annotate
from hmmmph.params import fit_alpha_priors, make_trans_motif
from hmmmph.types import AttributionBatch, Motif, expand_revcomp_motifs
from hmmmph.viterbi import ViterbiDecoder


def _make_motif(name: str, consensus: str, scale: float = 1.0) -> Motif:
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    L = len(consensus)
    pwm = np.full((4, L), 0.02, dtype=np.float64)
    cwm = np.full((4, L), -0.05 * scale, dtype=np.float64)
    for j, ch in enumerate(consensus):
        b = base_map[ch]
        pwm[b, j] = 0.94
        cwm[b, j] = 1.0 * scale
    return Motif(
        name=name,
        pwm=pwm,
        mean_hyp_contrib=cwm,
        strand="+",
        n_seqlets=100,
        contrib_scores=pwm * cwm,
    )


def _make_planted_batch(
    motifs: list[Motif],
    n_seqs: int,
    seq_len: int,
    n_planted_per_seq: int,
    seed: int,
) -> AttributionBatch:
    rng = np.random.default_rng(seed)
    base_idx = rng.integers(0, 4, size=(n_seqs, seq_len), dtype=np.uint8)
    attrs = rng.normal(0.0, 0.10, size=(n_seqs, 4, seq_len)).astype(np.float32)

    for i in range(n_seqs):
        lo, hi = 10, seq_len - 10
        spacing = max(12, (hi - lo) // max(1, n_planted_per_seq))
        for j in range(n_planted_per_seq):
            pos = lo + j * spacing
            m = motifs[(i + j) % len(motifs)]
            if pos + m.length >= hi:
                break
            cons = np.argmax(m.pwm, axis=0).astype(np.uint8)
            base_idx[i, pos : pos + m.length] = cons
            attrs[i, :, pos : pos + m.length] += (1.1 * m.mean_hyp_contrib).astype(np.float32)

    return AttributionBatch(attributions=attrs, base_indices=base_idx)


def test_half_normal_alpha_prior_values_and_zero_invariance() -> None:
    """fit_alpha_priors(mode='half_normal') sets mu=0, sigma=RMS, and preserves 0 zero/kb."""
    m1 = _make_motif("M1", "GATAAG")
    m2 = _make_motif("M2", "CACGTG")
    rng = np.random.default_rng(1)
    windows = [(m1, (0.95 + 0.1 * rng.normal()) * m1.mean_hyp_contrib) for _ in range(30)] + [
        (m2, (1.4 + 0.3 * rng.normal()) * m2.mean_hyp_contrib) for _ in range(30)
    ]

    mu_n, sig_n = fit_alpha_priors([m1, m2], windows, mode="normal")
    mu_hn, sig_hn = fit_alpha_priors([m1, m2], windows, mode="half_normal")

    np.testing.assert_array_equal(mu_hn, np.zeros(2))
    expected_rms = np.clip(np.hypot(mu_n, sig_n), 0.75, 2.0)
    np.testing.assert_allclose(sig_hn, expected_rms, rtol=1e-12)

    # Empty windows fall back cleanly
    mu_e, sig_e = fit_alpha_priors([m1], [], mode="half_normal")
    assert mu_e[0] == 0.0 and sig_e[0] == 1.0

    # Invalid mode rejected
    with pytest.raises(ValueError, match="half_normal"):
        fit_alpha_priors([m1], windows, mode="invalid")

    # Zero-attribution invariance with half-normal prior
    motifs_rc = expand_revcomp_motifs([m1, m2])
    tm = make_trans_motif(motifs_rc, expected_gap=20.0)
    dec = ViterbiDecoder(
        motifs_rc, tm, background_model="two_state", length_neutral_transitions=True
    )
    zero_batch = AttributionBatch(
        attributions=np.zeros((10, 200), dtype=np.float32),
        base_indices=rng.integers(0, 4, size=(10, 200), dtype=np.uint8),
    )
    res = dec.annotate_batch(
        zero_batch,
        sigma2=0.05,
        sigma2_bg=0.05,
        sigma2_bg_proj=0.05,
        sigma2_bg_quiet=0.01,
        sigma2_bg_quiet_proj=0.01,
        seq_weight=0.25,
        emission_model="gaussian_bayes",
        attr_mode="projected",
        alpha_mu=np.repeat(mu_hn, 2),
        alpha_sigma=np.repeat(sig_hn, 2),
    )
    assert sum(len(a) for _, a in res) == 0


def _write_synthetic_cli_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    motifs = [_make_motif("pattern_0", "GATAAG"), _make_motif("pattern_1", "CACGTG")]
    h5_path = tmp_path / "motifs.h5"
    rng = np.random.default_rng(7)
    with h5py.File(h5_path, "w") as f:
        pos = f.create_group("pos_patterns")
        for m in motifs:
            g = pos.create_group(m.name)
            g.create_dataset("sequence", data=m.pwm.T)
            g.create_dataset("hypothetical_contribs", data=m.mean_hyp_contrib.T)
            g.create_dataset("contrib_scores", data=m.cwm_contrib.T)
            sq = g.create_group("seqlets")
            n_sq = 20
            sq.create_dataset("n_seqlets", data=np.array([n_sq]))
            arr = np.stack(
                [(0.9 + 0.15 * rng.normal()) * m.mean_hyp_contrib.T for _ in range(n_sq)]
            )
            sq.create_dataset("hypothetical_contribs", data=arr)
            sq.create_dataset("contrib_scores", data=arr * m.pwm.T[None, :, :])

    batch = _make_planted_batch(
        expand_revcomp_motifs(motifs), n_seqs=10, seq_len=120, n_planted_per_seq=3, seed=42
    )
    attr_path = tmp_path / "attr.npz"
    ohe_path = tmp_path / "ohe.npz"
    np.savez(attr_path, arr_0=batch.attributions)
    ohe = np.zeros((batch.n_sequences, 4, batch.seq_len), dtype=np.float32)
    bi = batch.base_indices
    ohe[np.arange(batch.n_sequences)[:, None], bi, np.arange(batch.seq_len)[None, :]] = 1.0
    np.savez(ohe_path, arr_0=ohe)
    return h5_path, attr_path, ohe_path


def test_cli_posterior_half_normal_streaming_byte_identical(tmp_path: Path) -> None:
    """CLI with posterior + half_normal produces byte-identical streaming output."""
    h5_path, attr_path, ohe_path = _write_synthetic_cli_inputs(tmp_path)
    out_mem = tmp_path / "mem.tsv"
    out_stream = tmp_path / "stream.tsv"

    parser = _build_parser()
    common = [
        "annotate",
        "--motifs",
        str(h5_path),
        "--attr",
        str(attr_path),
        "--ohe",
        str(ohe_path),
        "--decode-mode",
        "posterior",
        "--posterior-mode",
        "occupancy",
        "--posterior-threshold",
        "0.35",
        "--alpha-prior",
        "half_normal",
        "--workers",
        "2",
    ]
    _run_annotate(
        parser.parse_args([*common, "--stream-batch-size", "0", "--output", str(out_mem)])
    )
    _run_annotate(
        parser.parse_args([*common, "--stream-batch-size", "3", "--output", str(out_stream)])
    )

    mem_text = out_mem.read_text()
    stream_text = out_stream.read_text()
    assert mem_text == stream_text

    with out_mem.open() as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) > 0
    assert "posterior_prob" in rows[0] and "motif_occupancy" in rows[0]
    for r in rows:
        p = float(r["posterior_prob"])
        occ = float(r["motif_occupancy"])
        assert 0.0 <= p <= occ <= 1.0
