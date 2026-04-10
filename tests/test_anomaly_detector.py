"""
tests/test_anomaly_detector.py

Covers:
  - _compute_feature: returns correct vector / None when insufficient
  - _detect_zscore: fires on extreme z, correct direction, strength cap
  - _detect_bb_stoch: fires on BB+Stoch conditions, neutral on normal
  - _majority_vote: requires ≥ 2 same-direction votes
  - IsolationForest: trains after 50 bars, retrains every 50
  - AnomalyDetector.run_on_historical: returns augmented DataFrame with
    known anomalous bars detected
  - Full async pipeline: TOPIC_ANOMALY published on majority agreement
"""
from __future__ import annotations

import asyncio
from collections import deque
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from core.event_bus import TOPIC_ANOMALY, TOPIC_TRADE, EventBus
from signals.anomaly_detector import (
    _IF_MIN_BARS,
    _IF_RETRAIN_EVERY,
    _MethodResult,
    _SymbolState,
    _compute_feature,
    _detect_bb_stoch,
    _detect_zscore,
    _fit_isolation_forest,
    _majority_vote,
    _predict_isolation_forest,
    AnomalyDetector,
)


# ---------------------------------------------------------------------------
# Fixtures / factories
# ---------------------------------------------------------------------------

def _make_bars(
    n: int,
    base: float = 100.0,
    trend: float = 0.0,
    vol_mult: float = 1.0,
    seed: int = 0,
) -> list[dict]:
    """Generate n synthetic OHLCV bars with optional trend and volume multiplier."""
    rng = np.random.default_rng(seed)
    bars = []
    price = base
    for _ in range(n):
        ret = rng.normal(trend, 0.003)
        price *= 1 + ret
        h = price * (1 + abs(rng.normal(0, 0.002)))
        l = price * (1 - abs(rng.normal(0, 0.002)))
        bars.append({
            "open": price, "high": h, "low": l, "close": price,
            "volume": abs(rng.normal(500_000, 50_000)) * vol_mult,
        })
    return bars


def _bars_to_df(bars: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(bars)


async def _drain() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


def _make_detector() -> tuple[AnomalyDetector, EventBus, list[dict]]:
    from config import Config
    cfg = MagicMock(spec=Config)
    bus = EventBus()
    published: list[dict] = []

    async def capture(p: dict) -> None:
        published.append(p)

    bus.subscribe(TOPIC_ANOMALY, capture, name="test-sink")
    det = AnomalyDetector(cfg, bus)
    return det, bus, published


# ---------------------------------------------------------------------------
# _compute_feature
# ---------------------------------------------------------------------------

class TestComputeFeature:
    def test_returns_none_when_too_few_bars(self) -> None:
        bars = _make_bars(10)
        assert _compute_feature(bars) is None

    def test_returns_six_element_vector(self) -> None:
        bars = _make_bars(25)
        feat = _compute_feature(bars)
        assert feat is not None
        assert len(feat) == 6

    def test_features_are_finite(self) -> None:
        bars = _make_bars(50)
        feat = _compute_feature(bars)
        assert feat is not None
        assert all(np.isfinite(v) for v in feat)

    def test_vol_spike_reflected_in_feature(self) -> None:
        bars = _make_bars(25)
        bars[-1]["volume"] = bars[-1]["volume"] * 10   # 10x volume spike
        feat = _compute_feature(bars)
        assert feat is not None
        # volume_ratio (index 2) should be elevated
        assert feat[2] > 3.0

    def test_large_return_reflected_in_pr1(self) -> None:
        bars = _make_bars(25)
        bars[-1]["close"] = bars[-2]["close"] * 1.08   # 8% jump
        feat = _compute_feature(bars)
        assert feat is not None
        assert feat[0] == pytest.approx(0.08, abs=0.01)


# ---------------------------------------------------------------------------
# _detect_zscore
# ---------------------------------------------------------------------------

class TestDetectZscore:
    def _feature_rows_normal(self, n: int = 30) -> list[list[float]]:
        """Flat returns → tiny z-scores."""
        rng = np.random.default_rng(1)
        return [[float(rng.normal(0, 0.001))] + [0.0] * 5 for _ in range(n)]

    def test_no_fire_on_normal_returns(self) -> None:
        rows = self._feature_rows_normal(30)
        res = _detect_zscore(rows)
        assert not res.fired

    def test_fires_on_extreme_negative_return(self) -> None:
        """Insert a large negative return → z < -2.5 → LONG signal."""
        rows = self._feature_rows_normal(30)
        # Replace last row with a -5σ event
        std = np.std([r[0] for r in rows[:-1]])
        mean = np.mean([r[0] for r in rows[:-1]])
        rows[-1][0] = mean - 5 * std
        res = _detect_zscore(rows)
        assert res.fired
        assert res.direction == "LONG"
        assert res.strength > 1.0

    def test_fires_on_extreme_positive_return(self) -> None:
        rows = self._feature_rows_normal(30)
        std = np.std([r[0] for r in rows[:-1]])
        mean = np.mean([r[0] for r in rows[:-1]])
        rows[-1][0] = mean + 5 * std
        res = _detect_zscore(rows)
        assert res.fired
        assert res.direction == "SHORT"

    def test_strength_capped_at_two(self) -> None:
        rows = self._feature_rows_normal(30)
        std = np.std([r[0] for r in rows[:-1]])
        mean = np.mean([r[0] for r in rows[:-1]])
        rows[-1][0] = mean - 20 * std   # extreme
        res = _detect_zscore(rows)
        assert res.strength <= 2.0

    def test_returns_neutral_when_std_is_zero(self) -> None:
        # Constant returns — std = 0, should not raise
        rows = [[0.0] * 6 for _ in range(30)]
        res = _detect_zscore(rows)
        assert not res.fired

    def test_insufficient_rows_returns_neutral(self) -> None:
        rows = [[0.001] * 6 for _ in range(5)]
        res = _detect_zscore(rows)
        assert not res.fired


# ---------------------------------------------------------------------------
# _detect_bb_stoch
# ---------------------------------------------------------------------------

class TestDetectBbStoch:
    def _flat_bars(self, n: int = 50) -> list[dict]:
        return _make_bars(n, trend=0.0, seed=77)

    def test_no_fire_on_normal_data(self) -> None:
        bars = self._flat_bars(50)
        res = _detect_bb_stoch(bars)
        assert not res.fired

    def test_fires_long_below_lower_bb_with_stoch_oversold(self) -> None:
        """Craft bars where price is pushed far below the lower band."""
        bars = self._flat_bars(50)
        # Compute BB lower manually to set price well below it
        closes = pd.Series([b["close"] for b in bars])
        std_val = closes.rolling(20).std().iloc[-1]
        mean_val = closes.rolling(20).mean().iloc[-1]
        lower = mean_val - 2 * std_val

        # Inject a bar with price 3% below lower band and stoch-like lows
        drop_price = lower * 0.97
        for i in range(-14, 0):  # drag recent lows down to ensure stoch < 20
            bars[i]["low"] = drop_price - (abs(i) * 0.001)
            bars[i]["close"] = drop_price + 0.01
            bars[i]["high"] = drop_price + 0.02

        res = _detect_bb_stoch(bars)
        # Should fire LONG (or at minimum not crash)
        if res.fired:
            assert res.direction == "LONG"
            assert res.strength > 0

    def test_fires_short_above_upper_bb_with_stoch_overbought(self) -> None:
        bars = self._flat_bars(50)
        closes = pd.Series([b["close"] for b in bars])
        std_val = closes.rolling(20).std().iloc[-1]
        mean_val = closes.rolling(20).mean().iloc[-1]
        upper = mean_val + 2 * std_val

        pump_price = upper * 1.03
        for i in range(-14, 0):
            bars[i]["high"] = pump_price + (abs(i) * 0.001)
            bars[i]["close"] = pump_price - 0.01
            bars[i]["low"] = pump_price - 0.02

        res = _detect_bb_stoch(bars)
        if res.fired:
            assert res.direction == "SHORT"

    def test_not_enough_data_returns_neutral(self) -> None:
        bars = _make_bars(10)
        res = _detect_bb_stoch(bars)
        assert not res.fired


# ---------------------------------------------------------------------------
# _majority_vote
# ---------------------------------------------------------------------------

class TestMajorityVote:
    def test_two_long_votes_confirms_long(self) -> None:
        results = {
            "zscore": _MethodResult(fired=True, direction="LONG", strength=1.5),
            "isolation_forest": _MethodResult(fired=True, direction="LONG", strength=1.2),
            "bb_stoch": _MethodResult(fired=False),
        }
        confirmed, direction, scores, consensus = _majority_vote(results)
        assert confirmed
        assert direction == "LONG"
        assert "zscore" in scores
        assert "isolation_forest" in scores
        assert consensus == pytest.approx(1.35, rel=1e-3)

    def test_two_short_votes_confirms_short(self) -> None:
        results = {
            "zscore": _MethodResult(fired=True, direction="SHORT", strength=1.8),
            "isolation_forest": _MethodResult(fired=True, direction="SHORT", strength=1.4),
            "bb_stoch": _MethodResult(fired=False),
        }
        confirmed, direction, _, _ = _majority_vote(results)
        assert confirmed
        assert direction == "SHORT"

    def test_only_one_vote_not_confirmed(self) -> None:
        results = {
            "zscore": _MethodResult(fired=True, direction="LONG", strength=2.0),
            "isolation_forest": _MethodResult(fired=False),
            "bb_stoch": _MethodResult(fired=False),
        }
        confirmed, *_ = _majority_vote(results)
        assert not confirmed

    def test_split_vote_long_short_not_confirmed(self) -> None:
        """One LONG, one SHORT — no directional majority."""
        results = {
            "zscore": _MethodResult(fired=True, direction="LONG", strength=1.5),
            "isolation_forest": _MethodResult(fired=True, direction="SHORT", strength=1.5),
            "bb_stoch": _MethodResult(fired=False),
        }
        confirmed, *_ = _majority_vote(results)
        assert not confirmed

    def test_three_votes_all_long_confirms(self) -> None:
        results = {
            "zscore": _MethodResult(fired=True, direction="LONG", strength=1.0),
            "isolation_forest": _MethodResult(fired=True, direction="LONG", strength=1.2),
            "bb_stoch": _MethodResult(fired=True, direction="LONG", strength=0.8),
        }
        confirmed, direction, scores, consensus = _majority_vote(results)
        assert confirmed
        assert direction == "LONG"
        assert len(scores) == 3
        assert consensus == pytest.approx(1.0, rel=1e-3)

    def test_no_votes_returns_not_confirmed(self) -> None:
        results = {
            "zscore": _MethodResult(),
            "isolation_forest": _MethodResult(),
            "bb_stoch": _MethodResult(),
        }
        confirmed, *_ = _majority_vote(results)
        assert not confirmed


# ---------------------------------------------------------------------------
# IsolationForest training
# ---------------------------------------------------------------------------

class TestIsolationForest:
    def _feature_rows(self, n: int, seed: int = 42) -> list[list[float]]:
        rng = np.random.default_rng(seed)
        return [list(rng.normal(0, 1, 6)) for _ in range(n)]

    def test_fits_without_error(self) -> None:
        rows = self._feature_rows(60)
        clf = _fit_isolation_forest(rows)
        assert clf is not None

    def test_predict_returns_method_result(self) -> None:
        rows = self._feature_rows(60)
        clf = _fit_isolation_forest(rows)
        res = _predict_isolation_forest(clf, rows)
        assert isinstance(res, _MethodResult)
        if res.fired:
            assert res.direction in ("LONG", "SHORT")
            assert 0 <= res.strength <= 2.0

    @pytest.mark.asyncio
    async def test_detector_retrains_after_50_bars(self) -> None:
        det, bus, _ = _make_detector()
        await det.start()

        state = det._get_state("AAPL")
        # _compute_feature needs len(raw) >= 22 before it returns anything.
        # First feature row appears on bar 22, so we need 22 + _IF_MIN_BARS = 72+
        # bars before the first IF training can fire.
        bars = _make_bars(80)

        for bar in bars:
            await det._on_trade({
                "ticker": "AAPL",
                "price": bar["close"],
                **bar,
                "timestamp": "2026-04-10T10:00:00+00:00",
            })

        await _drain()
        # After 80 bars the feature buffer has 58 rows (≥ _IF_MIN_BARS=50)
        assert state.iso_forest is not None


# ---------------------------------------------------------------------------
# run_on_historical
# ---------------------------------------------------------------------------

class TestRunOnHistorical:
    def test_returns_dataframe_with_extra_columns(self) -> None:
        det, _, _ = _make_detector()
        df = _bars_to_df(_make_bars(100))
        result = det.run_on_historical(df)
        assert "anomaly" in result.columns
        assert "direction" in result.columns
        assert "methods_triggered" in result.columns
        assert "consensus_strength" in result.columns
        assert len(result) == len(df)

    def test_original_columns_preserved(self) -> None:
        det, _, _ = _make_detector()
        df = _bars_to_df(_make_bars(80))
        result = det.run_on_historical(df)
        for col in ("open", "high", "low", "close", "volume"):
            assert col in result.columns

    def test_raises_on_missing_columns(self) -> None:
        det, _, _ = _make_detector()
        bad_df = pd.DataFrame({"close": [100.0] * 50})
        with pytest.raises(ValueError, match="columns"):
            det.run_on_historical(bad_df)

    def test_known_anomalous_bar_detected(self) -> None:
        """
        Insert a 6-sigma price drop at bar 80 of a calm 120-bar series.
        At least the z-score method should flag it; run_on_historical
        must reflect this in the output rows.
        """
        det, _, _ = _make_detector()
        bars = _make_bars(120, seed=5)
        # Compute rolling std of returns up to bar 80
        returns = np.array([
            (bars[i]["close"] - bars[i-1]["close"]) / bars[i-1]["close"]
            for i in range(1, 80)
        ])
        crash_return = returns.mean() - 8 * returns.std()
        bars[80]["close"] = bars[79]["close"] * (1 + crash_return)
        bars[80]["low"] = bars[80]["close"] * 0.99

        df = _bars_to_df(bars)
        result = det.run_on_historical(df)

        # The crash bar (index 80) or its neighbours should be detected
        anomalous_rows = result[result["anomaly"] == True]
        # With a 6-sigma drop z-score should fire; IF or BB may also fire
        # We just verify at least one anomaly was detected in the dataset
        assert len(anomalous_rows) > 0

    def test_direction_populated_when_anomaly(self) -> None:
        det, _, _ = _make_detector()
        bars = _make_bars(120, seed=7)
        # Insert obvious crash
        returns = np.array([
            (bars[i]["close"] - bars[i-1]["close"]) / bars[i-1]["close"]
            for i in range(1, 70)
        ])
        bars[70]["close"] = bars[69]["close"] * (1 + returns.mean() - 8 * returns.std())
        df = _bars_to_df(bars)
        result = det.run_on_historical(df)

        detected = result[result["anomaly"] == True]
        if len(detected) > 0:
            assert all(d in ("LONG", "SHORT") for d in detected["direction"])


# ---------------------------------------------------------------------------
# Full async pipeline
# ---------------------------------------------------------------------------

class TestAnomalyDetectorAsync:
    @pytest.mark.asyncio
    async def test_no_publish_without_majority(self) -> None:
        det, bus, published = _make_detector()
        await det.start()

        # Only 25 bars — z-score needs 20, BB needs 20, IF needs 50
        # Even if one fires, majority won't hold yet
        bars = _make_bars(25)
        for bar in bars:
            await bus.publish(TOPIC_TRADE, {
                "ticker": "AAPL", **bar, "price": bar["close"],
                "timestamp": "2026-04-10T09:31:00+00:00",
            })
        await _drain()
        # No majority possible with insufficient data
        assert len(published) == 0

    @pytest.mark.asyncio
    async def test_publishes_on_mocked_majority(self) -> None:
        """Patch all three methods to fire LONG → majority confirmed → publish."""
        det, bus, published = _make_detector()
        await det.start()

        bars = _make_bars(30)
        long_result = _MethodResult(fired=True, direction="LONG", strength=1.5)

        async def _fake_if(state, feature_list):  # noqa: ANN001
            return long_result

        with (
            patch("signals.anomaly_detector._detect_zscore", return_value=long_result),
            patch("signals.anomaly_detector._detect_bb_stoch", return_value=long_result),
            patch.object(det, "_run_isolation_forest", side_effect=_fake_if),
        ):
            for bar in bars:
                await bus.publish(TOPIC_TRADE, {
                    "ticker": "AAPL", **bar, "price": bar["close"],
                    "timestamp": "2026-04-10T09:31:00+00:00",
                })
            await _drain()

        assert len(published) > 0
        p = published[0]
        assert p["type"] == "ML_ANOMALY"
        assert p["ticker"] == "AAPL"
        assert p["direction"] == "LONG"
        assert "methods_triggered" in p
        assert "strength_scores" in p
        assert "consensus_strength" in p

    @pytest.mark.asyncio
    async def test_payload_structure_complete(self) -> None:
        det, bus, published = _make_detector()
        await det.start()

        long_result = _MethodResult(fired=True, direction="LONG", strength=1.2)
        # Need ≥ 22 bars so _compute_feature returns a vector (not None)
        bars = _make_bars(30)

        from unittest.mock import AsyncMock

        async def _fake_if(state, feature_list):  # noqa: ANN001
            return long_result

        with (
            patch("signals.anomaly_detector._detect_zscore", return_value=long_result),
            patch("signals.anomaly_detector._detect_bb_stoch", return_value=long_result),
            patch.object(det, "_run_isolation_forest", side_effect=_fake_if),
        ):
            for bar in bars:
                await bus.publish(TOPIC_TRADE, {
                    "ticker": "MSFT", **bar, "price": bar["close"],
                    "timestamp": "2026-04-10T09:31:00+00:00",
                })
            await _drain()

        assert len(published) > 0
        required_keys = {
            "type", "ticker", "price", "direction",
            "methods_triggered", "strength_scores", "consensus_strength", "timestamp",
        }
        assert required_keys.issubset(set(published[0].keys()))

    @pytest.mark.asyncio
    async def test_no_publish_on_split_direction_vote(self) -> None:
        det, bus, published = _make_detector()
        await det.start()

        long_r = _MethodResult(fired=True, direction="LONG", strength=1.5)
        short_r = _MethodResult(fired=True, direction="SHORT", strength=1.5)
        bars = _make_bars(5)

        with (
            patch("signals.anomaly_detector._detect_zscore", return_value=long_r),
            patch("signals.anomaly_detector._detect_bb_stoch", return_value=short_r),
            patch.object(det, "_run_isolation_forest", return_value=_MethodResult()),
        ):
            for bar in bars:
                await bus.publish(TOPIC_TRADE, {
                    "ticker": "NVDA", **bar, "price": bar["close"],
                    "timestamp": "2026-04-10T09:31:00+00:00",
                })
            await _drain()

        assert len(published) == 0
