"""
signals/volume_breakout.py — Volume spike + price breakout detector.

Compares each bar's volume against a 5-day rolling average and flags
unusually large moves at new 52-bar highs (LONG) or lows (SHORT).
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from config import Config
from core.event_bus import TOPIC_ANOMALY, TOPIC_TRADE, EventBus
from data.historical_loader import HistoricalLoader

logger = logging.getLogger(__name__)

_LONG_VOL_THRESHOLD = 4.0     # volume_ratio >= 4.0 required for LONG signal
_SHORT_VOL_THRESHOLD = 6.0    # volume_ratio >= 6.0 required for SHORT signal
_SIGNAL_STRENGTH_CAP = 2.5
_LOOKBACK_BARS = 52           # 52 one-minute bars ≈ first trading hour
_TRADING_MINS_PER_DAY = 390   # proxy to convert daily → per-bar avg volume
_BASELINE_DAYS = 10           # fetch 10 calendar days to get 5 trading days


class VolumeSpikeDetector:
    """
    Detects unusual volume spikes vs a 5-day rolling baseline.

    Signal conditions
    -----------------
    LONG  : volume_ratio ≥ 4.0  AND  price at new 52-bar high
    SHORT : volume_ratio ≥ 6.0  AND  price at new 52-bar low

    signal_strength = min(volume_ratio / 4.0, 2.5)
    """

    def __init__(
        self,
        config: Config,
        bus: EventBus,
        loader: HistoricalLoader,
    ) -> None:
        self._config = config
        self._bus = bus
        self._loader = loader
        # ticker → avg volume per 1-min bar (from 5-day daily baseline)
        self._avg_bar_vol: dict[str, float] = {}
        self._ready = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Load baselines then subscribe to TOPIC_TRADE."""
        await self._load_baselines()
        self._bus.subscribe(TOPIC_TRADE, self._on_trade, name="VolumeSpikeDetector")
        self._ready = True
        logger.info(
            "VolumeSpikeDetector ready — baselines for %d symbols.",
            len(self._avg_bar_vol),
        )

    def update_daily_baseline(self, ticker: str, daily_volume: float) -> None:
        """
        Incorporate a completed day's volume into the rolling average.
        Uses an 80/20 EMA-style blend so the baseline adapts gradually.
        Call this once per trading day at market close.
        """
        current = self._avg_bar_vol.get(ticker, 0.0)
        new_per_bar = daily_volume / _TRADING_MINS_PER_DAY
        self._avg_bar_vol[ticker] = (
            current * 0.8 + new_per_bar * 0.2 if current > 0 else new_per_bar
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _load_baselines(self) -> None:
        logger.info("Loading 5-day avg volume baselines for watchlist…")
        data = await self._loader.get_all_watchlist_daily(days=_BASELINE_DAYS)
        for ticker, df in data.items():
            if df.empty or len(df) < 2:
                logger.warning("Insufficient history for %s — skipping baseline.", ticker)
                continue
            avg_daily = float(df["volume"].tail(5).mean())
            self._avg_bar_vol[ticker] = avg_daily / _TRADING_MINS_PER_DAY
        logger.info("Baselines loaded for %d symbols.", len(self._avg_bar_vol))

    async def _on_trade(self, payload: dict) -> None:
        if not self._ready:
            return

        ticker: str = payload.get("ticker", "")
        price: float = float(payload.get("price", 0.0))
        volume: float = float(payload.get("volume", 0.0))
        timestamp: str = payload.get(
            "timestamp", datetime.now(timezone.utc).isoformat()
        )
        snapshot: list[dict] = payload.get("ohlcv_1m_snapshot", [])

        avg_bar_vol = self._avg_bar_vol.get(ticker)
        if not avg_bar_vol or avg_bar_vol <= 0:
            return

        volume_ratio = volume / avg_bar_vol

        # Fast exit before any list work
        if volume_ratio < _LONG_VOL_THRESHOLD:
            return

        if len(snapshot) < 2:
            return

        window = snapshot[-_LOOKBACK_BARS:]
        prev_bars = window[:-1]  # exclude current bar

        if not prev_bars:
            return

        prev_highs = [b["high"] for b in prev_bars]
        prev_lows = [b["low"] for b in prev_bars]
        is_new_high = price >= max(prev_highs)
        is_new_low = price <= min(prev_lows)

        signal_strength = min(volume_ratio / _LONG_VOL_THRESHOLD, _SIGNAL_STRENGTH_CAP)

        if is_new_high:
            await self._bus.publish(
                TOPIC_ANOMALY,
                {
                    "type": "VOLUME_BREAKOUT",
                    "ticker": ticker,
                    "price": price,
                    "volume_ratio": round(volume_ratio, 3),
                    "signal_strength": round(signal_strength, 3),
                    "direction": "LONG",
                    "timestamp": timestamp,
                },
            )
            logger.info(
                "VOLUME_BREAKOUT LONG  %s | ratio=%.2f  strength=%.2f  price=%.4f",
                ticker, volume_ratio, signal_strength, price,
            )
        elif volume_ratio >= _SHORT_VOL_THRESHOLD and is_new_low:
            await self._bus.publish(
                TOPIC_ANOMALY,
                {
                    "type": "VOLUME_BREAKOUT",
                    "ticker": ticker,
                    "price": price,
                    "volume_ratio": round(volume_ratio, 3),
                    "signal_strength": round(signal_strength, 3),
                    "direction": "SHORT",
                    "timestamp": timestamp,
                },
            )
            logger.info(
                "VOLUME_BREAKOUT SHORT %s | ratio=%.2f  strength=%.2f  price=%.4f",
                ticker, volume_ratio, signal_strength, price,
            )
