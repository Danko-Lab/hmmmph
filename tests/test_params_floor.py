"""Tests for apply_sigma2_floor in hmmmph.params."""

from __future__ import annotations

import numpy as np
import pytest

from hmmmph.params import apply_sigma2_floor


class TestApplySigma2Floor:
    def test_sigma2_bg_floored_to_median(self):
        sigma2 = np.array([1.0, 2.0, 3.0])
        sigma2_bg_out, _ = apply_sigma2_floor(sigma2, 0.001)
        assert sigma2_bg_out == pytest.approx(2.0)

    def test_sigma2_bg_unchanged_when_already_large(self):
        sigma2 = np.array([1.0, 2.0, 3.0])
        sigma2_bg_out, _ = apply_sigma2_floor(sigma2, 10.0)
        assert sigma2_bg_out == pytest.approx(10.0)

    def test_per_motif_floor_applied(self):
        sigma2 = np.array([1.0, 0.005, 3.0])
        # median([1.0, 0.005, 3.0]) = 1.0 → sigma2_bg raised to 1.0; floor = 0.1
        _, sigma2_out = apply_sigma2_floor(sigma2, 0.001, floor_frac=0.1)
        assert sigma2_out[1] == pytest.approx(0.1)

    def test_per_motif_unchanged_when_above_floor(self):
        sigma2 = np.array([1.0, 2.0, 3.0])
        _, sigma2_out = apply_sigma2_floor(sigma2, 1.0, floor_frac=0.1)
        np.testing.assert_array_equal(sigma2_out, sigma2)

    def test_returns_tuple_of_two(self):
        sigma2 = np.array([1.0])
        result = apply_sigma2_floor(sigma2, 0.5)
        assert len(result) == 2

    def test_sigma2_bg_type_is_float(self):
        sigma2 = np.array([1.0, 2.0])
        sigma2_bg_out, _ = apply_sigma2_floor(sigma2, 0.001)
        assert isinstance(sigma2_bg_out, float)

    def test_sigma2_output_is_array(self):
        sigma2 = np.array([1.0, 2.0, 3.0])
        _, sigma2_out = apply_sigma2_floor(sigma2, 0.001)
        assert isinstance(sigma2_out, np.ndarray)

    def test_floor_frac_zero_only_floors_bg(self):
        sigma2 = np.array([1.0, 0.001, 3.0])
        sigma2_bg_out, sigma2_out = apply_sigma2_floor(sigma2, 0.0001, floor_frac=0.0)
        assert sigma2_bg_out == pytest.approx(1.0)  # floored to median
        # per-motif unchanged since 0.0 * sigma2_bg = 0
        np.testing.assert_array_equal(sigma2_out, sigma2)

    def test_median_floor_with_even_count(self):
        # median of [1, 2, 3, 4] = 2.5
        sigma2 = np.array([1.0, 2.0, 3.0, 4.0])
        sigma2_bg_out, _ = apply_sigma2_floor(sigma2, 0.001)
        assert sigma2_bg_out == pytest.approx(2.5)

    def test_single_motif_uses_that_sigma2(self):
        sigma2 = np.array([5.0])
        sigma2_bg_out, sigma2_out = apply_sigma2_floor(sigma2, 0.001, floor_frac=0.1)
        assert sigma2_bg_out == pytest.approx(5.0)
        assert sigma2_out[0] == pytest.approx(5.0)

    def test_real_data_scenario(self):
        """Floor raises sigma2_bg from 3.63e-7 to median(sigma2) when sigma2_m >> sigma2_bg."""
        # Simulate 89 pos patterns (sigma2 ~ 3.69e-5) + 55 neg patterns (sigma2 ~ 3.63e-7)
        rng = np.random.default_rng(0)
        sigma2_pos = rng.uniform(2e-5, 6e-5, size=89)
        sigma2_neg = rng.uniform(2e-7, 5e-7, size=55)
        sigma2 = np.concatenate([sigma2_pos, sigma2_neg])
        sigma2_bg_raw = 3.63e-7

        sigma2_bg_out, sigma2_out = apply_sigma2_floor(sigma2, sigma2_bg_raw, floor_frac=0.1)

        # sigma2_bg should be raised to at least the median of sigma2_pos
        assert sigma2_bg_out > sigma2_bg_raw
        # All per-motif sigma2 should be >= 0.1 * sigma2_bg_out
        assert np.all(sigma2_out >= 0.1 * sigma2_bg_out)
