from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from core.event_bus import TOPIC_ANOMALY, TOPIC_TRADE, EventBus
from signals.volume_breakout import (
    _LONG_VOL_THRESHOLD,
    _SHORT_VOL_THRESHOLD,
    _SIGNAL_STRENGTH_CAP,
    VolumeSpikeDetector,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_detector(avg_bar_vol: float = 1_000.0) -> tuple[VolumeSpikeDetector, EventBus, list]:
    """
    Return (detector, bus, published_list).
    The detector is pre-loaded with a single-symbol baseline of `avg_bar_vol`.
    HistoricalLoader is mocked so _load_baselines() is a no-op.
    """
    from config import Config

    cfg = MagicMock(spec=Config)
    cfg.watchlist = ["AAPL"]

    loader = MagicMock()
    loader.get_all_watchlist_daily = AsyncMock(return_value={})

    bus = EventBus()
    published: list[dict] = []

    async def capture(payload: dict) -> None:
        published.append(payload)

    bus.subscribe(TOPIC_ANOMALY, capture, name="test-sink")

    detector = VolumeSpikeDetector(cfg, bus, loader)
    detector._avg_bar_vol["AAPL"] = avg_bar_vol
    detector._ready = True
    return detector, bus, published


def _make_snapshot(n: int = 55, base_high: float = 100.0) -> list[dict]:
    """Ascending bars so the last bar is at the highest price."""
    bars = []
    for i in range(n):
        close = base_high - (n - 1 - i) * 0.10
        bars.append(
            {"open": close - 0.05, "high": close + 0.05, "low": close - 0.10, "close": close, "volume": 500.0}
        )
    return bars


def _make_snapshot_declining(n: int = 55, base_low: float = 95.0) -> list[dict]:
    """Descending bars so the last bar is at the lowest price."""
    bars = []
    for i in range(n):
        close = base_low + (n - 1 - i) * 0.10
        bars.append(
            {"open": close + 0.05, "high": close + 0.10, "low": close - 0.05, "close": close, "volume": 500.0}
        )
    return bars


async def _drain() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestVolumeSpikeDetectorLong:
    @pytest.mark.asyncio
    async def test_long_signal_published_on_high_ratio_new_high(self) -> None:
        detector, bus, published = _make_detector(avg_bar_vol=1_000.0)
        snapshot = _make_snapshot(55)
        # current bar close = 100.0, all prev highs ≤ 99.95 → new high
        payload = {
            "ticker": "AAPL",
            "price": 100.0,
            "volume": 5_000.0,   # ratio = 5.0 >= 4.0
            "timestamp": "2026-04-10T10:00:00+00:00",
            "ohlcv_1m_snapshot": snapshot,
        }
        await detector._on_trade(payload)
        await _drain()

        assert len(published) == 1
        sig = published[0]
        assert sig["direction"] == "LONG"
        assert sig["type"] == "VOLUME_BREAKOUT"
        assert sig["ticker"] == "AAPL"
        assert sig["volume_ratio"] == pytest.approx(5.0, rel=1e-3)

    @pytest.mark.asyncio
    async def test_no_signal_when_ratio_below_threshold(self) -> None:
        detector, bus, published = _make_detector(avg_bar_vol=1_000.0)
        snapshot = _make_snapshot(55)
        payload = {
            "ticker": "AAPL",
            "price": 100.0,
            "volume": 3_500.0,   # ratio = 3.5 < 4.0
            "timestamp": "2026-04-10T10:00:00+00:00",
            "ohlcv_1m_snapshot": snapshot,
        }
        await detector._on_trade(payload)
        await _drain()
        assert len(published) == 0

    @pytest.mark.asyncio
    async def test_no_signal_when_not_new_high(self) -> None:
        """High volume but price is NOT at a 52-bar high → no signal."""
        detector, bus, published = _make_detector(avg_bar_vol=1_000.0)
        # Snapshot has a higher price in the middle → current price is not new high
        snapshot = _make_snapshot(55, base_high=100.0)
        snapshot[40]["high"] = 105.0  # inject a prior higher high

        payload = {
            "ticker": "AAPL",
            "price": 100.0,      # below 105.0 — not a new high
            "volume": 5_000.0,
            "timestamp": "2026-04-10T10:00:00+00:00",
            "ohlcv_1m_snapshot": snapshot,
        }
        await detector._on_trade(payload)
        await _drain()
        assert len(published) == 0


class TestVolumeSpikeDetectorShort:
    @pytest.mark.asyncio
    async def test_short_signal_published_on_high_ratio_new_low(self) -> None:
        detector, bus, published = _make_detector(avg_bar_vol=1_000.0)
        snapshot = _make_snapshot_declining(55, base_low=95.0)
        # last bar is cheapest; volume_ratio=7.0 >= 6.0
        payload = {
            "ticker": "AAPL",
            "price": 95.0,
            "volume": 7_000.0,
            "timestamp": "2026-04-10T10:00:00+00:00",
            "ohlcv_1m_snapshot": snapshot,
        }
        await detector._on_trade(payload)
        await _drain()

        assert len(published) == 1
        assert published[0]["direction"] == "SHORT"

    @pytest.mark.asyncio
    async def test_no_short_when_ratio_between_4_and_6_at_new_low(self) -> None:
        """ratio=5.0 triggers LONG check (not SHORT), but price is at new low not high."""
        detector, bus, published = _make_detector(avg_bar_vol=1_000.0)
        snapshot = _make_snapshot_declining(55)
        payload = {
            "ticker": "AAPL",
            "price": 95.0,
            "volume": 5_000.0,   # ratio=5.0, satisfies LONG threshold but not SHORT
            "timestamp": "2026-04-10T10:00:00+00:00",
            "ohlcv_1m_snapshot": snapshot,
        }
        await detector._on_trade(payload)
        await _drain()
        # No LONG (not new high), no SHORT (ratio < 6.0)
        assert len(published) == 0


class TestSignalStrength:
    @pytest.mark.asyncio
    async def test_signal_strength_calculation(self) -> None:
        detector, bus, published = _make_detector(avg_bar_vol=1_000.0)
        snapshot = _make_snapshot(55)
        payload = {
            "ticker": "AAPL",
            "price": 100.0,
            "volume": 8_000.0,   # ratio = 8.0 → strength = min(8/4, 2.5) = 2.0
            "timestamp": "2026-04-10T10:00:00+00:00",
            "ohlcv_1m_snapshot": snapshot,
        }
        await detector._on_trade(payload)
        await _drain()

        assert len(published) == 1
        assert published[0]["signal_strength"] == pytest.approx(2.0, rel=1e-3)

    @pytest.mark.asyncio
    async def test_signal_strength_capped(self) -> None:
        detector, bus, published = _make_detector(avg_bar_vol=1_000.0)
        snapshot = _make_snapshot(55)
        payload = {
            "ticker": "AAPL",
            "price": 100.0,
            "volume": 20_000.0,  # ratio = 20.0 → capped at 2.5
            "timestamp": "2026-04-10T10:00:00+00:00",
            "ohlcv_1m_snapshot": snapshot,
        }
        await detector._on_trade(payload)
        await _drain()

        assert len(published) == 1
        assert published[0]["signal_strength"] == pytest.approx(_SIGNAL_STRENGTH_CAP, rel=1e-3)


class TestEdgeCases:
    @pytest.mark.asyncio
    async def test_no_signal_when_not_ready(self) -> None:
        detector, bus, published = _make_detector()
        detector._ready = False
        snapshot = _make_snapshot(55)
        await detector._on_trade(
            {"ticker": "AAPL", "price": 100.0, "volume": 9000.0, "ohlcv_1m_snapshot": snapshot}
        )
        await _drain()
        assert len(published) == 0

    @pytest.mark.asyncio
    async def test_no_signal_for_unknown_ticker(self) -> None:
        detector, bus, published = _make_detector()
        snapshot = _make_snapshot(55)
        await detector._on_trade(
            {"ticker": "ZZZZ", "price": 50.0, "volume": 9000.0, "ohlcv_1m_snapshot": snapshot}
        )
        await _drain()
        assert len(published) == 0

    @pytest.mark.asyncio
    async def test_no_signal_when_snapshot_too_short(self) -> None:
        detector, bus, published = _make_detector()
        await detector._on_trade(
            {"ticker": "AAPL", "price": 100.0, "volume": 9000.0, "ohlcv_1m_snapshot": []}
        )
        await _drain()
        assert len(published) == 0

    def test_update_daily_baseline_blends_correctly(self) -> None:
        from config import Config
        cfg = MagicMock(spec=Config)
        cfg.watchlist = ["AAPL"]
        loader = MagicMock()
        bus = EventBus()
        detector = VolumeSpikeDetector(cfg, bus, loader)
        detector._avg_bar_vol["AAPL"] = 1_000.0

        # daily volume 390,000 → per-bar = 1,000; blend = 1000*0.8 + 1000*0.2 = 1000
        detector.update_daily_baseline("AAPL", 390_000.0)
        assert detector._avg_bar_vol["AAPL"] == pytest.approx(1_000.0, rel=1e-6)
