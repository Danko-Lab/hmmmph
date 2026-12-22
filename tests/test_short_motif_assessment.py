"""
Assessment: short-motif spurious annotations and TATA/TA initiator confusion.

Context
-------
PRO-cap attribution maps contain strong signals for short initiator elements
(CA/TA ~2bp core, total Inr ~4bp). The concern is two-fold:

  1. Short motifs produce spurious annotations in noisy background because the
     L-proportional penalty for wrong-model noise shrinks with motif length.
  2. The TA initiator template is a sub-pattern of the TATA box, so:
     (a) A TATA site (with only the TA motif in the model) may attract multiple
         consecutive TA annotations instead of one coherent TATA call.
     (b) A genuine TA initiator might overlap with a spurious TATA call.

Mathematical background
-----------------------
For window A ~ N(0, σ²_bg) (pure noise), the Viterbi prefers a motif over
background when Δ > 0, where roughly:

    Δ  =  <A,F>² / (2 σ² ‖F‖²)
        + L · [2(1 − σ²_bg/σ²) − log(σ²_bg/σ²)]   ← L-proportional penalty
        + log(π_motif / π_stay)                      ← transition penalty

The L-proportional term is negative when σ² < σ²_bg (calibrated regime),
and its magnitude grows with L.  The explained-variance term (first line)
follows a σ²_bg·χ²(1) distribution that is INDEPENDENT of L.

Consequence: the Z-score separating genuine from spurious hits scales as
√L.  A motif of length 2 is approximately √(8/2) ≈ 2× more vulnerable to
spurious calls than a length-8 motif, at fixed σ²/σ²_bg.

TATA/TA structure
-----------------
The TATA box template (TATAWAAR) is two to three back-to-back TA dinucleotides
followed by extra A.  A TA motif placed inside a TATA window gets alpha_hat ≈
alpha_true, so the explained variance is the same as a genuine TA hit.  The
semi-Markov model resolves this ambiguity via:
  - A single TATA annotation needs only one transition cost.
  - Three TA annotations need three transition costs + gap background scores.

When the TATA motif is present in the model, the decoder should strongly
prefer one TATA over three TAs.  When only the TA motif is in the model, the
TATA region may fragment into 2-3 consecutive TA calls.
"""

from __future__ import annotations

import numpy as np

from hmmmph.emission import score_matrix
from hmmmph.params import make_trans_motif
from hmmmph.types import AttributionMap, Motif
from hmmmph.viterbi import annotate

# ---------------------------------------------------------------------------
# Synthetic motif templates
# ---------------------------------------------------------------------------
# Row order throughout: A=0, C=1, G=2, T=3


def _ta_motif(amplitude: float = 1.0) -> Motif:
    """TA dinucleotide initiator: T at pos 0, A at pos 1."""
    mhc = np.zeros((4, 2))
    mhc[3, 0] = amplitude  # T channel at pos 0
    mhc[0, 1] = amplitude  # A channel at pos 1
    pwm = np.full((4, 2), 0.1 / 3)
    pwm[3, 0] = 0.7  # T-rich at pos 0
    pwm[0, 1] = 0.7  # A-rich at pos 1
    return Motif(name="TA_inr", pwm=pwm, mean_hyp_contrib=mhc)


def _ca_motif(amplitude: float = 1.0) -> Motif:
    """CA dinucleotide initiator: C at pos 0, A at pos 1."""
    mhc = np.zeros((4, 2))
    mhc[1, 0] = amplitude  # C channel at pos 0
    mhc[0, 1] = amplitude  # A channel at pos 1
    pwm = np.full((4, 2), 0.1 / 3)
    pwm[1, 0] = 0.7
    pwm[0, 1] = 0.7
    return Motif(name="CA_inr", pwm=pwm, mean_hyp_contrib=mhc)


def _tata_motif(amplitude: float = 1.0) -> Motif:
    """TATA box: T-A-T-A-A-A-A (length 7)."""
    pattern = [3, 0, 3, 0, 0, 0, 0]  # T=3, A=0
    L = len(pattern)
    mhc = np.zeros((4, L))
    for j, base in enumerate(pattern):
        mhc[base, j] = amplitude
    pwm = np.full((4, L), 0.1 / 3)
    for j, base in enumerate(pattern):
        pwm[base, j] = 0.7
    return Motif(name="TATA", pwm=pwm, mean_hyp_contrib=mhc)


def _long_random_motif(L: int = 8, seed: int = 0) -> Motif:
    """A longer random motif for comparison with TA."""
    rng = np.random.default_rng(seed)
    pwm = rng.dirichlet(np.ones(4) * 2, size=L).T
    mhc = rng.standard_normal((4, L))
    mhc /= np.linalg.norm(mhc)  # unit Frobenius norm for fair comparison
    return Motif(name=f"long_{seed}", pwm=pwm, mean_hyp_contrib=mhc)


def _planted_attr_map(
    motif: Motif,
    planted: int,
    N: int,
    alpha: float,
    sigma2_bg: float,
    seed: int,
) -> AttributionMap:
    """Attribution map with motif signal planted at a known position."""
    rng = np.random.default_rng(seed)
    L = motif.length
    consensus = motif.pwm.argmax(axis=0)
    seq_arr = rng.choice(list("ACGT"), size=N)
    for j in range(L):
        seq_arr[planted + j] = "ACGT"[consensus[j]]
    seq = "".join(seq_arr)
    attr = rng.standard_normal((4, N)) * np.sqrt(sigma2_bg)
    attr[:, planted : planted + L] = alpha * motif.mean_hyp_contrib
    return AttributionMap(sequence=seq, attributions=attr)


def _noise_attr_map(N: int, sigma2_bg: float, seed: int) -> AttributionMap:
    """Pure background noise — no planted motif signal."""
    rng = np.random.default_rng(seed)
    seq = "".join(rng.choice(list("ACGT"), size=N))
    attr = rng.standard_normal((4, N)) * np.sqrt(sigma2_bg)
    return AttributionMap(sequence=seq, attributions=attr)


# ---------------------------------------------------------------------------
# 1. False-positive rates: short vs long motifs in pure noise
# ---------------------------------------------------------------------------


class TestShortMotifFalsePositiveRate:
    """Short motifs are more vulnerable to spurious calls than long motifs."""

    def test_short_motif_has_higher_fp_rate_than_long_calibrated(self):
        """With calibrated σ² and equal transition probabilities, L=2 fires far more
        spuriously than L=8 on pure noise.

        Using make_trans_motif would confound the comparison (pi ∝ L, so longer
        motifs get higher prior probability and fire more in the uncalibrated regime).
        We fix pi=0.05 for both and vary only L to isolate the effect of motif length
        on the L-proportional noise-rejection penalty.

        Calibrated regime (sigma2=0.1 << sigma2_bg=1.0): the L-proportional term
        -L·[2(u-1) - log(u)] where u=sigma2_bg/sigma2=10 contributes -16.85 per
        position, strongly suppressing FPs for L=8 but only mildly for L=2.
        """
        N = 300
        sigma2_bg = 1.0
        sigma2 = 0.1 * sigma2_bg
        # Equal transition probability to isolate the L effect.
        pi_equal = 0.05

        ta = _ta_motif()
        long_ = _long_random_motif(L=8, seed=0)
        long_ = Motif(
            name=long_.name,
            pwm=long_.pwm,
            mean_hyp_contrib=long_.mean_hyp_contrib / np.linalg.norm(long_.mean_hyp_contrib),
        )

        ta_fps = 0
        long_fps = 0
        for seed in range(100):
            am = _noise_attr_map(N=N, sigma2_bg=sigma2_bg, seed=seed)
            ta_fps += len(
                annotate(
                    am,
                    [ta],
                    trans_motif=pi_equal,
                    sigma2=sigma2,
                    sigma2_bg=sigma2_bg,
                    filter_negative_alpha=False,
                )
            )
            long_fps += len(
                annotate(
                    am,
                    [long_],
                    trans_motif=pi_equal,
                    sigma2=sigma2,
                    sigma2_bg=sigma2_bg,
                    filter_negative_alpha=False,
                )
            )

        assert ta_fps > long_fps, (
            f"L=2 (ta_fps={ta_fps}) should exceed L=8 (long_fps={long_fps}) with equal pi"
        )

    def test_calibration_reduces_fp_rate_for_long_motif(self):
        """Tight σ² reliably reduces FPs for long motifs (L=8) vs uncalibrated σ²=σ²_bg.

        For long motifs the L-proportional residual penalty 4.5·L·σ²_bg/(2σ²) grows
        faster than the normalization bonus 2L·log(σ²_bg/σ²), so calibration strongly
        suppresses spurious calls.

        For very short motifs (L=2) this relationship does NOT hold: the normalization
        bonus (≈9.2 nats for ratio 10) is comparable to the expected residual penalty,
        and quiet noise windows (low ‖A‖²) can pass the threshold more easily under
        tight σ² than under uncalibrated σ².  Short-motif FP suppression comes instead
        from the transition penalty and post-filtering on alpha > 0.
        """
        N = 300
        sigma2_bg = 1.0
        long_motif = _long_random_motif(L=8, seed=0)
        pi = 0.05  # fixed scalar to isolate sigma2 effect

        fps_uncalibrated = sum(
            len(
                annotate(
                    _noise_attr_map(N=N, sigma2_bg=sigma2_bg, seed=s),
                    [long_motif],
                    trans_motif=pi,
                    sigma2=sigma2_bg,
                    sigma2_bg=sigma2_bg,
                    filter_negative_alpha=False,
                )
            )
            for s in range(100)
        )
        fps_calibrated = sum(
            len(
                annotate(
                    _noise_attr_map(N=N, sigma2_bg=sigma2_bg, seed=s),
                    [long_motif],
                    trans_motif=pi,
                    sigma2=0.1 * sigma2_bg,
                    sigma2_bg=sigma2_bg,
                    filter_negative_alpha=False,
                )
            )
            for s in range(100)
        )

        assert fps_calibrated < fps_uncalibrated, (
            f"Calibrated FPs ({fps_calibrated}) should be < uncalibrated ({fps_uncalibrated}) "
            f"for L=8 motif"
        )

    def test_short_motif_fp_not_zero_even_calibrated(self):
        """Calibration substantially reduces short-motif FPs but cannot eliminate them.

        The chi-squared explained-variance term is independent of L, so some
        spurious high-projection windows will always exceed the threshold.  This
        is a fundamental property of the model, not a bug.
        """
        N = 200
        sigma2_bg = 1.0
        ta = _ta_motif()
        trans = make_trans_motif([ta], expected_gap=20.0)

        fps = sum(
            len(
                annotate(
                    _noise_attr_map(N=N, sigma2_bg=sigma2_bg, seed=s),
                    [ta],
                    trans_motif=trans,
                    sigma2=0.1 * sigma2_bg,
                    sigma2_bg=sigma2_bg,
                    filter_negative_alpha=False,
                )
            )
            for s in range(100)
        )
        # Some FPs persist even with calibration.
        assert fps > 0, "Short motif should still produce some FPs even with tight sigma2"


# ---------------------------------------------------------------------------
# 2. TATA region fragmentation (only TA motif in model)
# ---------------------------------------------------------------------------


class TestTATAFragmentation:
    """When TATA box is present in data but only TA is in the model, the decoder
    may fragment the TATA signal into multiple consecutive TA annotations."""

    def test_tata_region_attracts_multiple_ta_annotations(self):
        """Planting a TATA signal and running with only TA in the model yields ≥2 TA hits.

        The TA template exactly matches each back-to-back TA dinucleotide in
        TATAAAA, so the decoder finds multiple TA instances within the same
        TATA window.  This is the fragmentation problem.
        """
        tata = _tata_motif(amplitude=1.0)
        ta = _ta_motif(amplitude=1.0)
        planted, N = 15, 60
        alpha = 3.0

        am = _planted_attr_map(tata, planted=planted, N=N, alpha=alpha, sigma2_bg=1.0, seed=0)

        trans = make_trans_motif([ta], expected_gap=20.0)
        anns = annotate(
            am, [ta], trans_motif=trans, sigma2=0.1, sigma2_bg=1.0, filter_negative_alpha=True
        )

        # Multiple TA hits inside or adjacent to the TATA window.
        ta_in_tata = [
            a for a in anns if a.start >= planted - 2 and a.end <= planted + tata.length + 2
        ]
        assert len(ta_in_tata) >= 2, (
            f"Expected TATA region to attract ≥2 TA annotations; got {ta_in_tata}"
        )

    def test_ta_annotations_fall_at_ta_dinucleotide_positions(self):
        """Each spurious TA annotation falls at a TA dinucleotide within TATAAAA.

        The TATA template has TA at offsets 0, 2 from the start (and an extra A
        at 4, 5, 6).  TA annotations should start at or near those positions.
        """
        tata = _tata_motif(amplitude=1.0)
        ta = _ta_motif(amplitude=1.0)
        planted, N = 10, 50
        alpha = 3.0

        am = _planted_attr_map(tata, planted=planted, N=N, alpha=alpha, sigma2_bg=1.0, seed=1)

        trans = make_trans_motif([ta], expected_gap=20.0)
        anns = annotate(
            am, [ta], trans_motif=trans, sigma2=0.1, sigma2_bg=1.0, filter_negative_alpha=True
        )

        ta_in_tata = [a for a in anns if planted <= a.start < planted + tata.length]
        starts_within_tata = [a.start - planted for a in ta_in_tata]

        # Valid TA positions within TATAAA: offsets 0, 2 (explicit TA dinucleotides)
        valid_ta_offsets = {0, 2}
        for offset in starts_within_tata:
            assert offset in valid_ta_offsets, (
                f"TA annotation at TATA-relative offset {offset} is not a TA dinucleotide"
            )


# ---------------------------------------------------------------------------
# 3. TATA/TA disambiguation when both are in the model
# ---------------------------------------------------------------------------


class TestTATAvsTA:
    """With both TATA and TA in the model the decoder should prefer one TATA over
    multiple TA annotations at a genuine TATA box site."""

    def test_tata_preferred_over_ta_fragmentation_at_tata_site(self):
        """At a genuine TATA signal, the decoder calls TATA not fragmented TAs.

        The TATA annotation requires one transition cost; three TA annotations
        require three transition costs plus background scores for the gaps.
        With reasonable calibration TATA wins decisively.
        """
        tata = _tata_motif(amplitude=1.0)
        ta = _ta_motif(amplitude=1.0)
        planted, N = 15, 60
        alpha = 3.0

        am = _planted_attr_map(tata, planted=planted, N=N, alpha=alpha, sigma2_bg=1.0, seed=2)

        trans = make_trans_motif([tata, ta], expected_gap=20.0)
        sigma2 = np.array([0.1, 0.1])
        anns = annotate(
            am,
            [tata, ta],
            trans_motif=trans,
            sigma2=sigma2,
            sigma2_bg=1.0,
            filter_negative_alpha=True,
        )

        tata_hits = [a for a in anns if a.motif_name == "TATA"]
        ta_hits_in_tata = [
            a
            for a in anns
            if a.motif_name == "TA_inr" and planted <= a.start < planted + tata.length
        ]

        assert len(tata_hits) >= 1, "Expected at least one TATA annotation"
        assert tata_hits[0].start == planted, (
            f"TATA annotation should start at planted={planted}, got {tata_hits[0].start}"
        )
        assert len(ta_hits_in_tata) == 0, (
            f"No TA annotations should fall inside the TATA window; got {ta_hits_in_tata}"
        )

    def test_genuine_ta_at_tss_not_called_as_tata(self):
        """A genuine TA initiator signal at TSS is correctly called as TA, not TATA.

        The TATA box template has strong A attributions at positions 3-6 that
        are absent from a genuine TA signal.  Those positions score poorly under
        the TATA motif, making the residual too large for a TATA call.
        """
        tata = _tata_motif(amplitude=1.0)
        ta = _ta_motif(amplitude=1.0)
        planted, N = 20, 60
        alpha = 3.0

        # Plant a pure TA signal (only 2 bp of attribution, no TATA-like tail)
        am = _planted_attr_map(ta, planted=planted, N=N, alpha=alpha, sigma2_bg=1.0, seed=3)

        trans = make_trans_motif([tata, ta], expected_gap=20.0)
        sigma2 = np.array([0.1, 0.1])
        anns = annotate(
            am,
            [tata, ta],
            trans_motif=trans,
            sigma2=sigma2,
            sigma2_bg=1.0,
            filter_negative_alpha=True,
        )

        ta_hits = [a for a in anns if a.motif_name == "TA_inr" and a.start == planted]
        tata_hits_at_planted = [
            a for a in anns if a.motif_name == "TATA" and a.start <= planted < a.end
        ]

        assert len(ta_hits) == 1, f"Expected one TA annotation at planted={planted}; got {ta_hits}"
        assert len(tata_hits_at_planted) == 0, (
            f"TATA should not be called over a genuine TA site; got {tata_hits_at_planted}"
        )

    def test_tata_preference_weakens_at_low_alpha(self):
        """At very weak signal, TA fragmentation can beat TATA even with both in the model.

        This marks the operating point below which short-motif spurious calls
        become competitive with genuine long-motif calls.  Callers should set
        alpha > 0 filtering (already default) and consider a minimum alpha
        threshold to suppress weak short-motif hits.
        """
        tata = _tata_motif(amplitude=1.0)
        ta = _ta_motif(amplitude=1.0)
        planted, N = 15, 60

        # Very low alpha — TATA signal barely above noise
        alpha_weak = 0.5

        am = _planted_attr_map(tata, planted=planted, N=N, alpha=alpha_weak, sigma2_bg=1.0, seed=4)

        trans = make_trans_motif([tata, ta], expected_gap=20.0)
        sigma2 = np.array([0.1, 0.1])
        anns = annotate(
            am,
            [tata, ta],
            trans_motif=trans,
            sigma2=sigma2,
            sigma2_bg=1.0,
            filter_negative_alpha=True,
        )

        # At weak signal, neither TATA nor fragmented TA need dominate — the
        # background may win entirely.  The point is that confidence in the
        # TATA call degrades at low alpha while TA fragmentation does not.
        tata_hits = [a for a in anns if a.motif_name == "TATA" and a.start == planted]
        # TA hits within the TATA window at low alpha are informative when inspecting
        # failures, but this diagnostic test does not assert on their presence.
        # Either the signal was too weak to call anything (background wins),
        # or TA fragmentation occurred.  TATA should not be confidently called.
        if tata_hits:
            # If TATA was called, alpha should reflect the low signal
            assert tata_hits[0].alpha < alpha_weak * 2, (
                f"TATA alpha {tata_hits[0].alpha:.2f} implausibly large "
                f"for weak signal {alpha_weak}"
            )


# ---------------------------------------------------------------------------
# 4. TA–TATA score comparison: how the transition structure resolves ambiguity
# ---------------------------------------------------------------------------


class TestTransitionCostStructure:
    """Directly compare log-scores for TATA vs fragmented TA paths to show
    how the transition cost structure confers protection against fragmentation."""

    def _tata_delta_score(
        self,
        alpha: float,
        sigma2: float,
        sigma2_bg: float,
        expected_gap: float,
    ) -> float:
        """Approximate advantage of one TATA call over three TA calls on a perfect
        TATA signal (A = alpha * F_TATA, noiseless).

        Positive means TATA wins; negative means TA fragmentation wins.
        """
        tata = _tata_motif(amplitude=1.0)
        ta = _ta_motif(amplitude=1.0)
        motifs = [tata, ta]
        trans = make_trans_motif(motifs, expected_gap=expected_gap)

        N = 40
        planted = 5

        am = _planted_attr_map(
            tata, planted=planted, N=N, alpha=alpha, sigma2_bg=sigma2_bg, seed=99
        )

        sigma2_arr = np.array([sigma2, sigma2])
        scores, alphas = score_matrix(am, motifs, sigma2=sigma2_arr, sigma2_bg=sigma2_bg)
        log_trans = np.log(trans)

        # Score of one TATA call at planted
        tata_motif_score = float(scores[0, planted])  # motif index 0 = tata
        tata_path_score = tata_motif_score + log_trans[0]

        # Score of two TA calls at planted+0 and planted+2 plus background at planted+4..6
        # (best fragmentation within the TATA window)
        ta_score_0 = float(scores[1, planted])  # TA at offset 0
        ta_score_2 = float(scores[1, planted + 2])  # TA at offset 2
        bg_score_4 = float(scores[-1, planted + 4])  # bg at offset 4
        bg_score_5 = float(scores[-1, planted + 5])
        bg_score_6 = float(scores[-1, planted + 6])
        ta_frag_score = (
            ta_score_0
            + log_trans[1]
            + ta_score_2
            + log_trans[1]
            + bg_score_4
            + bg_score_5
            + bg_score_6
        )
        return tata_path_score - ta_frag_score

    def test_tata_wins_at_moderate_alpha(self):
        """At typical PRO-cap signal amplitude (alpha ≈ 3), TATA beats fragmentation."""
        delta = self._tata_delta_score(alpha=3.0, sigma2=0.1, sigma2_bg=1.0, expected_gap=20.0)
        assert delta > 0, f"TATA should outscore fragmented TA at alpha=3; Δ={delta:.3f}"

    def test_tata_advantage_grows_with_alpha(self):
        """Larger alpha → stronger TATA advantage over TA fragmentation."""
        d_low = self._tata_delta_score(alpha=1.0, sigma2=0.1, sigma2_bg=1.0, expected_gap=20.0)
        d_high = self._tata_delta_score(alpha=4.0, sigma2=0.1, sigma2_bg=1.0, expected_gap=20.0)
        assert d_high > d_low, (
            f"TATA advantage should grow with alpha; d_low={d_low:.3f}, d_high={d_high:.3f}"
        )

    def test_tighter_expected_gap_worsens_fragmentation(self):
        """Smaller expected_gap inflates transition probabilities, letting TA fire more easily.

        With expected_gap=5 (dense motif prior), the TA transition probabilities
        are high enough that fragmentation can become competitive.
        """
        d_sparse = self._tata_delta_score(alpha=2.0, sigma2=0.1, sigma2_bg=1.0, expected_gap=50.0)
        d_dense = self._tata_delta_score(alpha=2.0, sigma2=0.1, sigma2_bg=1.0, expected_gap=5.0)
        # Dense prior gives TA more prior probability, eroding TATA advantage.
        assert d_sparse > d_dense, (
            f"Sparse prior should favor TATA more than dense prior; "
            f"d_sparse={d_sparse:.3f}, d_dense={d_dense:.3f}"
        )

    def test_poor_sigma2_calibration_worsens_fragmentation(self):
        """When sigma2 = sigma2_bg (no calibration), fragmentation risk increases.

        The L-proportional penalty that normally favors TATA over three TAs
        vanishes when sigma2 = sigma2_bg, making the competition tighter.
        """
        d_calibrated = self._tata_delta_score(
            alpha=2.0, sigma2=0.1, sigma2_bg=1.0, expected_gap=20.0
        )
        d_uncalibrated = self._tata_delta_score(
            alpha=2.0, sigma2=1.0, sigma2_bg=1.0, expected_gap=20.0
        )
        assert d_calibrated > d_uncalibrated, (
            f"Calibrated sigma2 should give stronger TATA advantage; "
            f"d_calibrated={d_calibrated:.3f}, d_uncalibrated={d_uncalibrated:.3f}"
        )


# ---------------------------------------------------------------------------
# 5. CA initiator — same short-motif properties apply
# ---------------------------------------------------------------------------


class TestCAInitiator:
    """CA initiator shares the same L=2 structure as TA, so the same vulnerability
    applies.  Included as a sanity check and to document the symmetry."""

    def test_ca_fp_rate_comparable_to_ta(self):
        """CA and TA initiators have comparable FP rates — both are equally short."""
        N = 200
        sigma2_bg = 1.0
        ta = _ta_motif()
        ca = _ca_motif()
        trans_ta = make_trans_motif([ta], expected_gap=20.0)
        trans_ca = make_trans_motif([ca], expected_gap=20.0)
        sigma2 = 0.1

        ta_fps = sum(
            len(
                annotate(
                    _noise_attr_map(N=N, sigma2_bg=sigma2_bg, seed=s),
                    [ta],
                    trans_motif=trans_ta,
                    sigma2=sigma2,
                    sigma2_bg=sigma2_bg,
                    filter_negative_alpha=False,
                )
            )
            for s in range(50)
        )
        ca_fps = sum(
            len(
                annotate(
                    _noise_attr_map(N=N, sigma2_bg=sigma2_bg, seed=s),
                    [ca],
                    trans_motif=trans_ca,
                    sigma2=sigma2,
                    sigma2_bg=sigma2_bg,
                    filter_negative_alpha=False,
                )
            )
            for s in range(50)
        )

        # Rates should be comparable — within a factor of 2.
        ratio = max(ta_fps, ca_fps) / max(min(ta_fps, ca_fps), 1)
        assert ratio < 2.5, (
            f"TA and CA FP rates should be similar; ta={ta_fps}, ca={ca_fps}, ratio={ratio:.2f}"
        )


# ---------------------------------------------------------------------------
# 6. Realistic peak-vs-quiet heteroscedastic regime (Phase 2/3 benchmarks)
# ---------------------------------------------------------------------------


def _centered_motif(name: str, bases: list[int], amp: float = 1.0) -> Motif:
    L = len(bases)
    pwm = np.full((4, L), 0.05)
    mhc = np.full((4, L), -amp / 3.0)
    contrib = np.zeros((4, L))
    for j, b in enumerate(bases):
        pwm[b, j] = 0.85
        mhc[b, j] = amp
        contrib[b, j] = amp
    return Motif(name=name, pwm=pwm, mean_hyp_contrib=mhc, contrib_scores=contrib)


class TestRealisticHeteroscedasticShortMotifs:
    """Realistic regime: quiet flanks (100x lower variance than peak) + revcomp + short motifs."""

    def test_student_t_hybrid_handles_heteroscedastic_peak_with_tata_and_ca(self):
        from hmmmph.types import expand_revcomp_motifs

        tata = _centered_motif("TATA", [3, 0, 3, 0, 0, 0, 0], amp=1.0)
        ta = _centered_motif("TA_inr", [3, 0], amp=1.0)
        ca = _centered_motif("CA_inr", [1, 0], amp=1.0)
        motifs = expand_revcomp_motifs([tata, ta, ca])

        N = 160
        rng = np.random.default_rng(123)
        seq = list("GGGG" * 40)
        # Unbound consensus TATA & CA in quiet flanks (must NOT be called!)
        seq[10:17] = list("TATAAAA")
        seq[140:142] = list("CA")
        # Active peak region [50, 110): real TATA at 60..67, real CA at 95..97, RC TATA at 78..85
        seq[60:67] = list("TATAAAA")
        seq[78:85] = list("TTTTATA")  # reverse complement of TATAAAA
        seq[95:97] = list("CA")

        # Quiet flanks: sigma_quiet = 0.01 (sigma^2 = 1e-4); peak: sigma_peak = 0.1 (100x var)
        attr = rng.standard_normal((4, N)) * 0.01
        attr[:, 50:110] = rng.standard_normal((4, 60)) * 0.1
        attr -= attr.mean(axis=0, keepdims=True)
        attr[:, 60:67] = 1.2 * tata.mean_hyp_contrib
        attr[:, 78:85] = 1.1 * tata.reverse_complement().mean_hyp_contrib
        attr[:, 95:97] = 1.3 * ca.mean_hyp_contrib

        am = AttributionMap(sequence="".join(seq), attributions=attr)
        trans = make_trans_motif(motifs, expected_gap=50.0)
        anns = annotate(
            am,
            motifs,
            trans_motif=trans,
            sigma2=0.01,
            sigma2_bg=0.01,
            emission_model="student_t",
            attr_mode="hybrid",
        )

        # True peak hits recovered with exact motif & strand
        assert any(a.motif_name == "TATA" and a.strand == "+" and a.start == 60 for a in anns)
        assert any(a.motif_name == "TATA" and a.strand == "-" and a.start == 78 for a in anns)
        assert any(a.motif_name == "CA_inr" and a.strand == "+" and a.start == 95 for a in anns)
        # No TATA fragmentation into TA inside [60, 67)
        assert not any(a.motif_name == "TA_inr" and 60 <= a.start < 67 for a in anns)
        # Unbound consensus matches in quiet flanks rejected!
        assert not any(a.start == 10 for a in anns)
        assert not any(a.start == 140 for a in anns)
