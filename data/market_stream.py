"""
data/market_stream.py — Real-time Alpaca WebSocket feed.

Maintains per-symbol rolling OHLCV buffers at 1m/5m/15m resolution,
computes running VWAP, and publishes to the EventBus on every new bar.
"""
from __future__ import annotations

import asyncio
import logging
from collections import deque
from datetime import datetime, time
from typing import Any

import pytz
from alpaca.data.live import StockDataStream
from alpaca.data.models import Bar, Trade

from config import Config
from core.event_bus import TOPIC_TRADE, EventBus

logger = logging.getLogger(__name__)

ET = pytz.timezone("America/New_York")
_MARKET_OPEN = time(9, 30)
_MARKET_CLOSE = time(16, 0)

_BAR_MAXLEN = 200
_SNAPSHOT_LEN = 50
_MAX_RECONNECT_ATTEMPTS = 5


# ---------------------------------------------------------------------------
# Per-symbol state
# ---------------------------------------------------------------------------

class _SymbolState:
    """Rolling buffers and running aggregates for a single symbol."""

    def __init__(self) -> None:
        self.ohlcv_1m: deque[dict] = deque(maxlen=_BAR_MAXLEN)
        self.ohlcv_5m: deque[dict] = deque(maxlen=_BAR_MAXLEN)
        self.ohlcv_15m: deque[dict] = deque(maxlen=_BAR_MAXLEN)

        # Pending partial bars for aggregation
        self._pending_5m: list[dict] = []
        self._pending_15m: list[dict] = []

        # Running VWAP accumulators (reset at market open)
        self._cum_pv: float = 0.0   # sum(price * volume)
        self._cum_vol: float = 0.0  # sum(volume)

        self.daily_volume: float = 0.0
        self.daily_vwap: float = 0.0
        self.today_open: float = 0.0

    def reset_daily(self) -> None:
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self.daily_volume = 0.0
        self.daily_vwap = 0.0
        self.today_open = 0.0

    def ingest_bar(self, bar: dict) -> None:
        """Ingest a 1-min bar, update accumulators, rebuild 5m/15m if complete."""
        # Today open = close of the very first bar of the session
        if self.today_open == 0.0:
            self.today_open = bar["open"]

        # VWAP: use typical price = (high + low + close) / 3
        typical = (bar["high"] + bar["low"] + bar["close"]) / 3.0
        self._cum_pv += typical * bar["volume"]
        self._cum_vol += bar["volume"]
        self.daily_volume += bar["volume"]
        self.daily_vwap = (self._cum_pv / self._cum_vol) if self._cum_vol else 0.0

        self.ohlcv_1m.append(bar)

        # Aggregate into 5m
        self._pending_5m.append(bar)
        if len(self._pending_5m) >= 5:
            self.ohlcv_5m.append(_aggregate_bars(self._pending_5m))
            self._pending_5m = []

        # Aggregate into 15m
        self._pending_15m.append(bar)
        if len(self._pending_15m) >= 15:
            self.ohlcv_15m.append(_aggregate_bars(self._pending_15m))
            self._pending_15m = []


def _aggregate_bars(bars: list[dict]) -> dict:
    """Collapse a list of 1m bars into a single OHLCV bar."""
    return {
        "timestamp": bars[0]["timestamp"],
        "open": bars[0]["open"],
        "high": max(b["high"] for b in bars),
        "low": min(b["low"] for b in bars),
        "close": bars[-1]["close"],
        "volume": sum(b["volume"] for b in bars),
    }


def _bar_to_dict(bar: Bar) -> dict:
    return {
        "timestamp": bar.timestamp.isoformat(),
        "open": float(bar.open),
        "high": float(bar.high),
        "low": float(bar.low),
        "close": float(bar.close),
        "volume": float(bar.volume),
    }


def _is_market_hours() -> bool:
    now_et = datetime.now(ET).time()
    return _MARKET_OPEN <= now_et < _MARKET_CLOSE


# ---------------------------------------------------------------------------
# MarketStreamModule
# ---------------------------------------------------------------------------

class MarketStreamModule:
    """
    Subscribes to Alpaca WebSocket trades and 1-min bars for every symbol
    in config.watchlist. Maintains rolling OHLCV buffers, computes running
    VWAP, and publishes payloads to EventBus on every new bar.
    """

    def __init__(self, config: Config, bus: EventBus) -> None:
        self._config = config
        self._bus = bus
        self._state: dict[str, _SymbolState] = {
            sym: _SymbolState() for sym in config.watchlist
        }
        self._stream: StockDataStream | None = None
        self._running = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the stream with automatic reconnect on failure."""
        self._running = True
        attempt = 0

        while self._running:
            if not _is_market_hours():
                logger.info(
                    "Outside market hours — sleeping 30 min before rechecking."
                )
                await asyncio.sleep(30 * 60)
                continue

            try:
                logger.info(
                    "Connecting to Alpaca stream (attempt %d)…", attempt + 1
                )
                await self._connect_and_run()
                attempt = 0  # successful session resets backoff
            except Exception as exc:
                attempt += 1
                if attempt > _MAX_RECONNECT_ATTEMPTS:
                    logger.error(
                        "Max reconnect attempts (%d) reached. Giving up.",
                        _MAX_RECONNECT_ATTEMPTS,
                    )
                    self._running = False
                    raise

                wait = 2 ** attempt
                logger.warning(
                    "Stream disconnected (%s). Reconnecting in %ds (attempt %d/%d)…",
                    exc,
                    wait,
                    attempt,
                    _MAX_RECONNECT_ATTEMPTS,
                )
                await asyncio.sleep(wait)

    async def stop(self) -> None:
        """Graceful shutdown."""
        self._running = False
        if self._stream:
            try:
                self._stream.stop()
            except Exception:
                pass

    def get_state(self, symbol: str) -> _SymbolState | None:
        return self._state.get(symbol.upper())

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _connect_and_run(self) -> None:
        feed = "iex" if self._config.alpaca_paper_trading else "sip"
        self._stream = StockDataStream(
            api_key=self._config.alpaca_api_key,
            secret_key=self._config.alpaca_secret_key,
            feed=feed,
        )

        symbols = self._config.watchlist

        self._stream.subscribe_bars(self._on_bar, *symbols)
        self._stream.subscribe_trades(self._on_trade, *symbols)

        logger.info(
            "Subscribed to %d symbols on Alpaca %s feed.", len(symbols), feed.upper()
        )

        # StockDataStream.run() is synchronous and blocking; run in executor
        # so we stay within the async event loop.
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._stream.run)

    async def _on_bar(self, bar: Bar) -> None:
        symbol = bar.symbol.upper()
        state = self._state.get(symbol)
        if state is None:
            return

        bar_dict = _bar_to_dict(bar)

        # Reset daily accumulators at the first bar of a new calendar day
        ts = bar.timestamp.astimezone(ET)
        if ts.hour == 9 and ts.minute == 30:
            state.reset_daily()

        state.ingest_bar(bar_dict)

        payload: dict[str, Any] = {
            "ticker": symbol,
            "price": bar_dict["close"],
            "volume": bar_dict["volume"],
            "open": bar_dict["open"],
            "high": bar_dict["high"],
            "low": bar_dict["low"],
            "close": bar_dict["close"],
            "vwap": state.daily_vwap,
            "daily_volume": state.daily_volume,
            "timestamp": bar_dict["timestamp"],
            "ohlcv_1m_snapshot": list(state.ohlcv_1m)[-_SNAPSHOT_LEN:],
            "ohlcv_5m_snapshot": list(state.ohlcv_5m)[-_SNAPSHOT_LEN:],
            "ohlcv_15m_snapshot": list(state.ohlcv_15m)[-_SNAPSHOT_LEN:],
        }

        await self._bus.publish(TOPIC_TRADE, payload)

    async def _on_trade(self, trade: Trade) -> None:
        # Trades update today_open on the very first tick of the session.
        symbol = trade.symbol.upper()
        state = self._state.get(symbol)
        if state is None:
            return

        ts = trade.timestamp.astimezone(ET)
        if ts.hour == 9 and ts.minute == 30 and state.today_open == 0.0:
            state.today_open = float(trade.price)
            logger.debug("Today open for %s set to %.4f", symbol, state.today_open)
