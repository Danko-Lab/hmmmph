from __future__ import annotations

import numpy as np
import pytest

from hmmmph.calibration import cwm_support_span, make_sigma2_calibration_inputs
from hmmmph.params import fit_sigma2
from hmmmph.types import Motif


def _motif(mhc: np.ndarray, name: str = "m") -> Motif:
    pwm = np.full(mhc.shape, 0.25)
    return Motif(name=name, pwm=pwm, mean_hyp_contrib=mhc.astype(float))


class TestCwmSupportSpan:
    def test_all_zero_returns_full_span(self):
        motif = _motif(np.zeros((4, 6)))
        assert cwm_support_span(motif, threshold=0.3) == (0, 6)

    def test_trims_weak_flanks(self):
        mhc = np.zeros((4, 8))
        mhc[0, 1] = 0.2
        mhc[0, 2] = 1.0
        mhc[0, 3] = 0.8
        mhc[0, 4] = 0.35
        mhc[0, 5] = 0.1
        motif = _motif(mhc)
        assert cwm_support_span(motif, threshold=0.3) == (2, 5)

    def test_zero_threshold_keeps_nonzero_span(self):
        mhc = np.zeros((4, 8))
        mhc[0, 1] = 0.2
        mhc[0, 5] = 0.1
        motif = _motif(mhc)
        assert cwm_support_span(motif, threshold=0.0) == (1, 6)


class TestMakeSigma2CalibrationInputs:
    def test_crops_motifs_and_windows_without_mutating_originals(self):
        mhc = np.zeros((4, 6))
        mhc[0, 2:4] = 1.0
        motif = _motif(mhc)
        window = np.arange(24, dtype=float).reshape(4, 6)

        cropped_motifs, cropped_windows, spans = make_sigma2_calibration_inputs(
            [motif],
            [(motif, window)],
            threshold=0.3,
        )

        assert spans == {"m": (2, 4)}
        assert cropped_motifs[0].name == motif.name
        assert cropped_motifs[0].pwm.shape == (4, 2)
        assert cropped_windows[0][0].name == motif.name
        np.testing.assert_array_equal(cropped_windows[0][1], window[:, 2:4])
        assert motif.pwm.shape == (4, 6)
        assert motif.mean_hyp_contrib.shape == (4, 6)

    def test_threshold_zero_disables_calibration_cropping(self):
        mhc = np.zeros((4, 6))
        mhc[0, 2:4] = 1.0
        motif = _motif(mhc)
        window = np.arange(24, dtype=float).reshape(4, 6)

        cropped_motifs, cropped_windows, spans = make_sigma2_calibration_inputs(
            [motif],
            [(motif, window)],
            threshold=0.0,
        )

        assert spans == {"m": (0, 6)}
        assert cropped_motifs[0].pwm.shape == (4, 6)
        np.testing.assert_array_equal(cropped_windows[0][1], window)

    def test_bad_window_shape_raises_existing_style_error(self):
        motif = _motif(np.zeros((4, 6)))
        with pytest.raises(ValueError, match="Window shape"):
            make_sigma2_calibration_inputs([motif], [(motif, np.zeros((4, 5)))])

    def test_masked_sigma2_ignores_noisy_flanks(self):
        mhc = np.zeros((4, 6))
        mhc[0, 2:4] = 1.0
        motif = _motif(mhc)
        rng = np.random.default_rng(0)

        windows = []
        for _ in range(40):
            w = np.zeros((4, 6))
            w[:, 2:4] = motif.mean_hyp_contrib[:, 2:4]
            w[:, [0, 1, 4, 5]] = rng.standard_normal((4, 4)) * 5.0
            windows.append((motif, w))

        full_sigma2 = fit_sigma2([motif], windows)[0]
        cropped_motifs, cropped_windows, _ = make_sigma2_calibration_inputs(
            [motif],
            windows,
            threshold=0.3,
        )
        cropped_sigma2 = fit_sigma2(cropped_motifs, cropped_windows)[0]

        assert cropped_sigma2 < full_sigma2 * 0.1

    def test_explicit_spans_override_threshold_and_preserve_metadata(self):
        mhc = np.ones((4, 8))
        motif = Motif(
            name="m",
            pwm=np.full((4, 8), 0.25),
            mean_hyp_contrib=mhc,
            strand="-",
            n_seqlets=33,
        )
        window = np.arange(32, dtype=float).reshape(4, 8)
        cropped_motifs, cropped_windows, spans = make_sigma2_calibration_inputs(
            [motif],
            [(motif, window)],
            spans={"m": (1, 5)},
        )
        assert spans == {"m": (1, 5)}
        assert cropped_motifs[0].length == 4
        assert cropped_motifs[0].strand == "-"
        assert cropped_motifs[0].n_seqlets == 33
        np.testing.assert_array_equal(cropped_windows[0][1], window[:, 1:5])
