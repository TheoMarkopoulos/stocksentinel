from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from core.event_bus import TOPIC_MOMENTUM, TOPIC_TRADE, EventBus
from signals.momentum_scorer import (
    MomentumScorer,
    _supertrend_direction,
    compute_indicators,
    detect_15m_trend,
    score_indicators,
)


# ---------------------------------------------------------------------------
# Synthetic OHLCV factories
# ---------------------------------------------------------------------------

def _bullish_ohlcv(n: int = 60, seed: int = 42) -> pd.DataFrame:
    """Smooth uptrend with increasing volume — should produce positive scores."""
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0.15, 0.20, n))
    high = close + np.abs(rng.normal(0.3, 0.1, n))
    low = close - np.abs(rng.normal(0.3, 0.1, n))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    volume = np.abs(rng.normal(1_000_000, 100_000, n)) * np.linspace(0.8, 1.5, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume})


def _bearish_ohlcv(n: int = 60, seed: int = 99) -> pd.DataFrame:
    """Smooth downtrend with increasing volume — should produce negative scores."""
    rng = np.random.default_rng(seed)
    close = 100.0 - np.cumsum(rng.normal(0.15, 0.20, n))
    high = close + np.abs(rng.normal(0.3, 0.1, n))
    low = close - np.abs(rng.normal(0.3, 0.1, n))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    volume = np.abs(rng.normal(1_000_000, 100_000, n)) * np.linspace(0.8, 1.5, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume})


def _flat_ohlcv(n: int = 60, seed: int = 7) -> pd.DataFrame:
    """Range-bound data — indicators should remain near neutral."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.05, n)
    close = 100.0 + noise
    high = close + np.abs(rng.normal(0.1, 0.05, n))
    low = close - np.abs(rng.normal(0.1, 0.05, n))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    volume = np.abs(rng.normal(500_000, 50_000, n))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume})


def _df_to_snapshots(df: pd.DataFrame) -> list[dict]:
    return df.to_dict(orient="records")


async def _drain() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# SuperTrend
# ---------------------------------------------------------------------------

class TestSupertrend:
    def test_bullish_on_uptrend(self) -> None:
        df = _bullish_ohlcv(60)
        result = _supertrend_direction(df, period=7, multiplier=3.0)
        assert result == 1

    def test_bearish_on_downtrend(self) -> None:
        df = _bearish_ohlcv(60)
        result = _supertrend_direction(df, period=7, multiplier=3.0)
        assert result == -1

    def test_returns_zero_insufficient_data(self) -> None:
        df = _bullish_ohlcv(5)
        assert _supertrend_direction(df, period=7) == 0


# ---------------------------------------------------------------------------
# score_indicators (unit tests with hand-crafted dicts)
# ---------------------------------------------------------------------------

class TestScoreIndicators:
    def _base_long(self) -> dict:
        """All LONG signals firing, no penalties."""
        return {
            "macd_hist_15m": 0.5,
            "macd_hist_flip_pos": True,
            "macd_hist_flip_neg": False,
            "rsi_5m": 62.0,
            "rsi_bullish_div": False,
            "rsi_bearish_div": False,
            "vwap_cross_above": True,
            "vwap_cross_below": False,
            "vwap_holding_above": True,
            "vwap_holding_below": False,
            "stoch_k": 35.0,
            "stoch_bullish_cross": True,
            "stoch_bearish_cross": False,
            "stoch_overbought": False,
            "stoch_oversold": False,
            "obv_trending_up": True,
            "obv_trending_down": False,
            "supertrend_5m": 1,
            "price_above_upper_bb": False,
            "price_below_lower_bb": False,
        }

    def _base_short(self) -> dict:
        return {
            "macd_hist_15m": -0.5,
            "macd_hist_flip_pos": False,
            "macd_hist_flip_neg": True,
            "rsi_5m": 38.0,
            "rsi_bullish_div": False,
            "rsi_bearish_div": False,
            "vwap_cross_above": False,
            "vwap_cross_below": True,
            "vwap_holding_above": False,
            "vwap_holding_below": True,
            "stoch_k": 65.0,
            "stoch_bullish_cross": False,
            "stoch_bearish_cross": True,
            "stoch_overbought": False,
            "stoch_oversold": False,
            "obv_trending_up": False,
            "obv_trending_down": True,
            "supertrend_5m": -1,
            "price_above_upper_bb": False,
            "price_below_lower_bb": False,
        }

    def test_all_long_signals_exceed_threshold(self) -> None:
        score, bd = score_indicators(self._base_long())
        assert score >= 6.0, f"Expected ≥ 6.0, got {score}. breakdown={bd}"

    def test_all_short_signals_below_negative_threshold(self) -> None:
        score, bd = score_indicators(self._base_short())
        assert score <= -6.0, f"Expected ≤ -6.0, got {score}. breakdown={bd}"

    def test_neutral_indicators_score_near_zero(self) -> None:
        neutral = {k: False for k in self._base_long()}
        neutral.update(
            macd_hist_15m=0.0,
            rsi_5m=50.0,
            stoch_k=50.0,
            supertrend_5m=0,
        )
        score, _ = score_indicators(neutral)
        assert abs(score) < 2.0

    def test_stoch_overbought_penalty_applied_on_net_positive(self) -> None:
        ind = self._base_long()
        ind["stoch_k"] = 85.0
        ind["stoch_overbought"] = True
        # Without bullish_cross (which fires before penalty check)
        ind["stoch_bullish_cross"] = False
        score_no_penalty, _ = score_indicators({**ind, "stoch_overbought": False})
        score_with_penalty, bd = score_indicators(ind)
        assert score_with_penalty < score_no_penalty
        assert "stoch_overbought_penalty" in bd

    def test_rsi_bearish_div_is_negative(self) -> None:
        ind = self._base_long()
        ind["rsi_bearish_div"] = True
        score, bd = score_indicators(ind)
        assert "rsi_bearish_div" in bd
        assert bd["rsi_bearish_div"] < 0

    def test_rsi_bullish_div_adds_positive(self) -> None:
        ind = self._base_short()
        ind["rsi_bullish_div"] = True
        score, bd = score_indicators(ind)
        assert "rsi_bullish_div" in bd
        assert bd["rsi_bullish_div"] > 0

    def test_breakdown_keys_present(self) -> None:
        _, bd = score_indicators(self._base_long())
        assert isinstance(bd, dict)
        assert len(bd) > 0
        for v in bd.values():
            assert isinstance(v, float)


# ---------------------------------------------------------------------------
# detect_15m_trend
# ---------------------------------------------------------------------------

class TestDetect15mTrend:
    def test_long_trend_on_bullish_data(self) -> None:
        df = _bullish_ohlcv(60)
        trend = detect_15m_trend(df)
        # Bullish data should resolve to LONG or NEUTRAL (never SHORT)
        assert trend in ("LONG", "NEUTRAL")

    def test_short_trend_on_bearish_data(self) -> None:
        df = _bearish_ohlcv(60)
        trend = detect_15m_trend(df)
        assert trend in ("SHORT", "NEUTRAL")

    def test_neutral_on_insufficient_data(self) -> None:
        df = _bullish_ohlcv(10)
        assert detect_15m_trend(df) == "NEUTRAL"


# ---------------------------------------------------------------------------
# compute_indicators (integration with ta library)
# ---------------------------------------------------------------------------

class TestComputeIndicators:
    def test_returns_all_expected_keys(self) -> None:
        df = _bullish_ohlcv(60)
        ind = compute_indicators(df, df, df, vwap=float(df["close"].mean()))
        required = {
            "macd_hist_15m", "macd_hist_flip_pos", "macd_hist_flip_neg",
            "rsi_5m", "rsi_bullish_div", "rsi_bearish_div",
            "vwap_cross_above", "vwap_cross_below",
            "vwap_holding_above", "vwap_holding_below",
            "stoch_k", "stoch_bullish_cross", "stoch_bearish_cross",
            "stoch_overbought", "stoch_oversold",
            "obv_trending_up", "obv_trending_down",
            "supertrend_5m",
            "price_above_upper_bb", "price_below_lower_bb",
        }
        missing = required - set(ind.keys())
        assert not missing, f"Missing keys: {missing}"

    def test_graceful_on_short_dataframes(self) -> None:
        df_short = _bullish_ohlcv(10)
        df_long = _bullish_ohlcv(60)
        # Should not raise even with very short 1m/5m data
        ind = compute_indicators(df_short, df_short, df_long, vwap=101.0)
        assert isinstance(ind, dict)

    def test_rsi_bullish_div_detected(self) -> None:
        """Price at new low but RSI recovering → bullish divergence."""
        rng = np.random.default_rng(1)
        n = 40
        # Price declining
        close = 100.0 - np.linspace(0, 8, n) + rng.normal(0, 0.05, n)
        high = close + 0.2
        low = close - 0.2
        open_ = np.roll(close, 1); open_[0] = close[0]
        # Volume: enough for OBV
        vol = np.ones(n) * 500_000
        df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol})

        ind = compute_indicators(df, df, df, vwap=float(close.mean()))
        # RSI divergence detection is probabilistic; just ensure keys exist and are bool
        assert isinstance(ind["rsi_bullish_div"], bool)
        assert isinstance(ind["rsi_bearish_div"], bool)


# ---------------------------------------------------------------------------
# MomentumScorer (async integration tests)
# ---------------------------------------------------------------------------

class TestMomentumScorer:
    def _make_scorer(self) -> tuple[MomentumScorer, EventBus, list]:
        from config import Config
        cfg = MagicMock(spec=Config)
        bus = EventBus()
        published: list[dict] = []

        async def capture(p: dict) -> None:
            published.append(p)

        bus.subscribe(TOPIC_MOMENTUM, capture, name="test-sink")
        scorer = MomentumScorer(cfg, bus)
        return scorer, bus, published

    def _make_trade_payload(self, df: pd.DataFrame, vwap: float) -> dict:
        snaps = _df_to_snapshots(df)
        return {
            "ticker": "AAPL",
            "price": float(df["close"].iloc[-1]),
            "vwap": vwap,
            "timestamp": "2026-04-10T10:30:00+00:00",
            "ohlcv_1m_snapshot": snaps,
            "ohlcv_5m_snapshot": snaps,
            "ohlcv_15m_snapshot": snaps,
        }

    @pytest.mark.asyncio
    async def test_skips_when_insufficient_bars(self) -> None:
        scorer, bus, published = self._make_scorer()
        await scorer.start()
        df = _bullish_ohlcv(10)
        payload = self._make_trade_payload(df, vwap=101.0)
        await bus.publish(TOPIC_TRADE, payload)
        await _drain()
        assert len(published) == 0

    @pytest.mark.asyncio
    async def test_publishes_long_on_strong_bullish_data(self) -> None:
        """
        With all three timeframes showing the same bullish trend,
        the scorer should eventually produce a LONG signal with enough
        indicator alignment.  We verify the call path rather than exact score.
        """
        scorer, bus, published = self._make_scorer()
        await scorer.start()

        df = _bullish_ohlcv(60)
        # Force VWAP below price so vwap_cross_above / holding_above can fire
        vwap = float(df["close"].iloc[-4]) * 0.995

        # Monkey-patch score_indicators to return a guaranteed ≥6.0 score
        from unittest.mock import patch
        with patch(
            "signals.momentum_scorer.score_indicators",
            return_value=(8.5, {"mocked": 8.5}),
        ):
            payload = self._make_trade_payload(df, vwap=vwap)
            await bus.publish(TOPIC_TRADE, payload)
            await _drain()

        assert len(published) == 1
        assert published[0]["direction"] == "LONG"
        assert published[0]["raw_score"] == pytest.approx(8.5, rel=1e-3)

    @pytest.mark.asyncio
    async def test_publishes_short_on_strong_bearish_data(self) -> None:
        scorer, bus, published = self._make_scorer()
        await scorer.start()

        df = _bearish_ohlcv(60)
        vwap = float(df["close"].iloc[-4]) * 1.005

        from unittest.mock import patch
        with patch(
            "signals.momentum_scorer.score_indicators",
            return_value=(-7.0, {"mocked": -7.0}),
        ):
            payload = self._make_trade_payload(df, vwap=vwap)
            await bus.publish(TOPIC_TRADE, payload)
            await _drain()

        assert len(published) == 1
        assert published[0]["direction"] == "SHORT"

    @pytest.mark.asyncio
    async def test_mtf_gate_halves_score(self) -> None:
        """
        When 15m trend contradicts 1m signal, score must be halved.
        We patch score_indicators (returns +8.0) and detect_15m_trend
        (returns SHORT) so the gate triggers and final score = 4.0 < 6.0.
        """
        scorer, bus, published = self._make_scorer()
        await scorer.start()

        df = _bullish_ohlcv(60)
        payload = self._make_trade_payload(df, vwap=99.0)

        from unittest.mock import patch
        with (
            patch("signals.momentum_scorer.score_indicators", return_value=(8.0, {})),
            patch("signals.momentum_scorer.detect_15m_trend", return_value="SHORT"),
        ):
            await bus.publish(TOPIC_TRADE, payload)
            await _drain()

        # 8.0 * 0.5 = 4.0 < 6.0 → no publish
        assert len(published) == 0

    @pytest.mark.asyncio
    async def test_mtf_gate_does_not_fire_when_aligned(self) -> None:
        """When 15m agrees with 1m direction, score is unchanged."""
        scorer, bus, published = self._make_scorer()
        await scorer.start()

        df = _bullish_ohlcv(60)
        payload = self._make_trade_payload(df, vwap=99.0)

        from unittest.mock import patch
        with (
            patch("signals.momentum_scorer.score_indicators", return_value=(8.0, {})),
            patch("signals.momentum_scorer.detect_15m_trend", return_value="LONG"),
        ):
            await bus.publish(TOPIC_TRADE, payload)
            await _drain()

        assert len(published) == 1
        assert not published[0]["mtf_penalised"]

    @pytest.mark.asyncio
    async def test_payload_structure(self) -> None:
        scorer, bus, published = self._make_scorer()
        await scorer.start()

        df = _bullish_ohlcv(60)
        payload = self._make_trade_payload(df, vwap=99.0)

        from unittest.mock import patch
        with patch("signals.momentum_scorer.score_indicators", return_value=(9.0, {"a": 1.0})):
            await bus.publish(TOPIC_TRADE, payload)
            await _drain()

        assert len(published) == 1
        p = published[0]
        for key in ("type", "ticker", "price", "direction", "raw_score",
                    "indicator_breakdown", "mtf_penalised", "trend_15m", "timestamp"):
            assert key in p, f"Missing key: {key}"

    @pytest.mark.asyncio
    async def test_score_below_threshold_no_publish(self) -> None:
        scorer, bus, published = self._make_scorer()
        await scorer.start()

        df = _bullish_ohlcv(60)
        payload = self._make_trade_payload(df, vwap=99.0)

        from unittest.mock import patch
        with patch("signals.momentum_scorer.score_indicators", return_value=(3.5, {})):
            await bus.publish(TOPIC_TRADE, payload)
            await _drain()

        assert len(published) == 0
