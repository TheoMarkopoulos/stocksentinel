"""
tests/test_calibration.py

Covers:
  - ProbabilityCalibrator: extract_features shape, linear fallback,
    calibrate() always returns [0.0, 1.0], trained model path
  - ScoreConverter: to_1_10_score boundaries, score_to_action,
    get_score_label
  - KellySizer: compute_kelly clamping, formula correctness,
    format_size_recommendation output
"""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from calibration.kelly_sizer import KellySizer, _MAX_FRACTION, _MIN_FRACTION
from calibration.platt_calibrator import (
    _MAX_RAW_SCORE,
    _linear_fallback,
    extract_features,
)
from calibration.score_converter import (
    get_score_label,
    score_to_action,
    to_1_10_score,
)


# ---------------------------------------------------------------------------
# extract_features
# ---------------------------------------------------------------------------

class TestExtractFeatures:
    def _evidence(self, **overrides) -> dict:
        base = {
            "composite_raw_score": 5.0,
            "signal_types": ["VOLUME_BREAKOUT", "MOMENTUM"],
            "fomc_active": False,
            "conflicted": False,
        }
        base.update(overrides)
        return base

    def test_returns_nine_elements(self) -> None:
        feats = extract_features(self._evidence())
        assert len(feats) == 9

    def test_all_values_are_floats(self) -> None:
        feats = extract_features(self._evidence())
        assert all(isinstance(v, float) for v in feats)

    def test_composite_score_is_first_element(self) -> None:
        feats = extract_features(self._evidence(composite_raw_score=7.5))
        assert feats[0] == pytest.approx(7.5)

    def test_num_signals_is_second_element(self) -> None:
        feats = extract_features(self._evidence(signal_types=["A", "B", "C"]))
        assert feats[1] == 3.0

    def test_has_news_detected(self) -> None:
        feats = extract_features(self._evidence(signal_types=["NEWS_SIGNAL"]))
        assert feats[2] == 1.0
        feats = extract_features(self._evidence(signal_types=["MOMENTUM"]))
        assert feats[2] == 0.0

    def test_has_volume_spike_detected(self) -> None:
        feats = extract_features(self._evidence(signal_types=["VOLUME_BREAKOUT"]))
        assert feats[3] == 1.0

    def test_has_ml_anomaly_detected(self) -> None:
        feats = extract_features(self._evidence(signal_types=["ML_ANOMALY"]))
        assert feats[4] == 1.0

    def test_has_momentum_detected(self) -> None:
        feats = extract_features(self._evidence(signal_types=["MOMENTUM"]))
        assert feats[5] == 1.0

    def test_has_arbitrage_detected(self) -> None:
        feats = extract_features(self._evidence(signal_types=["PAIRS_ARBITRAGE"]))
        assert feats[6] == 1.0

    def test_fomc_active_flag(self) -> None:
        feats = extract_features(self._evidence(fomc_active=True))
        assert feats[7] == 1.0

    def test_conflict_flag(self) -> None:
        feats = extract_features(self._evidence(conflicted=True))
        assert feats[8] == 1.0

    def test_empty_evidence_returns_defaults(self) -> None:
        feats = extract_features({})
        assert len(feats) == 9
        assert all(v == 0.0 for v in feats)


# ---------------------------------------------------------------------------
# _linear_fallback
# ---------------------------------------------------------------------------

class TestLinearFallback:
    def test_zero_score_returns_zero(self) -> None:
        assert _linear_fallback(0.0) == pytest.approx(0.0)

    def test_max_score_returns_one(self) -> None:
        assert _linear_fallback(_MAX_RAW_SCORE) == pytest.approx(1.0)

    def test_above_max_clamped_to_one(self) -> None:
        assert _linear_fallback(_MAX_RAW_SCORE * 2) == pytest.approx(1.0)

    def test_negative_score_uses_abs(self) -> None:
        result = _linear_fallback(-5.0)
        assert 0.0 <= result <= 1.0
        assert result == pytest.approx(5.0 / _MAX_RAW_SCORE)

    def test_always_within_0_1(self) -> None:
        for score in np.linspace(-30, 30, 200):
            p = _linear_fallback(float(score))
            assert 0.0 <= p <= 1.0, f"Out of range for score={score}: {p}"


# ---------------------------------------------------------------------------
# ProbabilityCalibrator.calibrate (no DB, fallback path)
# ---------------------------------------------------------------------------

class TestCalibrateAsync:
    @pytest.mark.asyncio
    async def test_calibrate_fallback_returns_0_to_1(self) -> None:
        from calibration.platt_calibrator import ProbabilityCalibrator

        cal = ProbabilityCalibrator()
        # No model loaded → fallback
        for score in [0.0, 3.0, 7.5, 15.0, 25.0]:
            p = await cal.calibrate({"composite_raw_score": score})
            assert 0.0 <= p <= 1.0, f"Out of range for score={score}: {p}"

    @pytest.mark.asyncio
    async def test_calibrate_fallback_monotonic(self) -> None:
        from calibration.platt_calibrator import ProbabilityCalibrator

        cal = ProbabilityCalibrator()
        prev = 0.0
        for score in [1.0, 3.0, 6.0, 10.0, 15.0]:
            p = await cal.calibrate({"composite_raw_score": score})
            assert p >= prev
            prev = p


# ---------------------------------------------------------------------------
# to_1_10_score
# ---------------------------------------------------------------------------

class TestTo110Score:
    @pytest.mark.parametrize(
        "prob, expected",
        [
            (0.0, 1),    # min clamp
            (0.04, 1),   # rounds to 0 → clamped to 1
            (0.05, 1),   # banker's rounding: 0.5 → 0, clamped to 1
            (0.15, 2),   # round(1.5) = 2 (banker's → even)
            (0.50, 5),
            (0.65, 6),   # round(6.5) = 6 (banker's rounding to even)
            (0.70, 7),   # threshold
            (0.85, 8),   # round(8.5) = 8 (banker's)
            (0.89, 9),
            (0.95, 10),
            (1.0, 10),
        ],
    )
    def test_score_mapping(self, prob: float, expected: int) -> None:
        assert to_1_10_score(prob) == expected

    def test_never_below_1(self) -> None:
        assert to_1_10_score(-0.5) == 1

    def test_never_above_10(self) -> None:
        assert to_1_10_score(1.5) == 10

    def test_always_integer(self) -> None:
        for p in np.linspace(0, 1, 100):
            s = to_1_10_score(float(p))
            assert isinstance(s, int)
            assert 1 <= s <= 10


# ---------------------------------------------------------------------------
# score_to_action
# ---------------------------------------------------------------------------

class TestScoreToAction:
    def test_score_7_fires_alert(self) -> None:
        assert "FIRE ALERT" in score_to_action(7, "LONG")
        assert "LONG" in score_to_action(7, "LONG")

    def test_score_10_fires_alert(self) -> None:
        assert "FIRE ALERT" in score_to_action(10, "SHORT")
        assert "SHORT" in score_to_action(10, "SHORT")

    def test_score_5_borderline(self) -> None:
        assert "BORDERLINE" in score_to_action(5, "LONG")

    def test_score_6_borderline(self) -> None:
        assert "BORDERLINE" in score_to_action(6, "LONG")

    def test_score_4_discard(self) -> None:
        assert "DISCARD" in score_to_action(4, "LONG")

    def test_score_1_discard(self) -> None:
        assert "DISCARD" in score_to_action(1, "LONG")


# ---------------------------------------------------------------------------
# get_score_label
# ---------------------------------------------------------------------------

class TestGetScoreLabel:
    def test_10_extremely_high(self) -> None:
        assert "Extremely High" in get_score_label(10)

    def test_9_high(self) -> None:
        assert "High" in get_score_label(9)

    def test_8_high(self) -> None:
        assert "High" in get_score_label(8)

    def test_7_threshold(self) -> None:
        assert "Threshold" in get_score_label(7)

    def test_5_moderate(self) -> None:
        assert "Moderate" in get_score_label(5)

    def test_6_moderate(self) -> None:
        assert "Moderate" in get_score_label(6)

    def test_4_low(self) -> None:
        assert "Low" in get_score_label(4)

    def test_1_low(self) -> None:
        assert "Low" in get_score_label(1)


# ---------------------------------------------------------------------------
# KellySizer
# ---------------------------------------------------------------------------

class TestKellySizer:
    def _sizer(self, multiplier: float = 0.5) -> KellySizer:
        from config import Config
        cfg = MagicMock(spec=Config)
        cfg.kelly_fraction_multiplier = multiplier
        return KellySizer(cfg)

    def test_basic_kelly_calculation(self) -> None:
        sizer = self._sizer(multiplier=0.5)
        # win_prob=0.6, avg_win=10%, avg_loss=8%
        # b = 10/8 = 1.25
        # f* = (1.25*0.6 - 0.4) / 1.25 = (0.75 - 0.4)/1.25 = 0.28
        # half-Kelly: 0.28 * 0.5 = 0.14
        f = sizer.compute_kelly(0.6, 0.10, 0.08)
        assert f == pytest.approx(0.14, abs=0.001)

    def test_clamped_to_min(self) -> None:
        sizer = self._sizer(multiplier=0.5)
        # Very low win_prob should produce a tiny or negative Kelly → clamped
        f = sizer.compute_kelly(0.35, 0.05, 0.10)
        assert f == _MIN_FRACTION

    def test_clamped_to_max(self) -> None:
        sizer = self._sizer(multiplier=1.0)
        # Full Kelly with high edge → can exceed 25%
        f = sizer.compute_kelly(0.90, 0.20, 0.05)
        assert f == _MAX_FRACTION

    def test_always_within_bounds(self) -> None:
        sizer = self._sizer(multiplier=0.5)
        for wp in np.linspace(0.1, 0.95, 30):
            for aw in [0.03, 0.08, 0.15, 0.25]:
                for al in [0.03, 0.08, 0.15]:
                    f = sizer.compute_kelly(float(wp), aw, al)
                    assert _MIN_FRACTION <= f <= _MAX_FRACTION

    def test_zero_avg_loss_returns_min(self) -> None:
        sizer = self._sizer()
        f = sizer.compute_kelly(0.6, 0.10, 0.0)
        assert f == _MIN_FRACTION

    def test_zero_avg_win_returns_min(self) -> None:
        sizer = self._sizer()
        f = sizer.compute_kelly(0.6, 0.0, 0.08)
        assert f == _MIN_FRACTION

    def test_format_recommendation_default_account(self) -> None:
        result = KellySizer.format_size_recommendation(0.10)
        assert "10.0%" in result
        assert "$1,000" in result

    def test_format_recommendation_custom_account(self) -> None:
        result = KellySizer.format_size_recommendation(0.05, account_value=50_000)
        assert "5.0%" in result
        assert "$2,500" in result

    def test_multiplier_scales_output(self) -> None:
        full = self._sizer(multiplier=1.0)
        half = self._sizer(multiplier=0.5)
        f_full = full.compute_kelly(0.65, 0.12, 0.08)
        f_half = half.compute_kelly(0.65, 0.12, 0.08)
        # Half-Kelly should be roughly half of full (unless clamped)
        assert f_half <= f_full
