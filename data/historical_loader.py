"""
data/historical_loader.py — Alpaca REST historical data fetcher.

Uses alpaca-py's StockHistoricalDataClient for daily and intraday bars.
All watchlist symbols can be fetched in parallel via get_all_watchlist_daily().
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from alpaca.data import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from config import Config

logger = logging.getLogger(__name__)

_TIMEFRAME_MAP: dict[str, TimeFrame] = {
    "1Min": TimeFrame(1, TimeFrameUnit.Minute),
    "5Min": TimeFrame(5, TimeFrameUnit.Minute),
    "15Min": TimeFrame(15, TimeFrameUnit.Minute),
    "1Hour": TimeFrame(1, TimeFrameUnit.Hour),
    "1Day": TimeFrame.Day,
}


class HistoricalLoader:
    """
    Fetches historical OHLCV bars from Alpaca's REST API.

    The underlying client is synchronous (alpaca-py); async methods run it
    in a thread-pool executor so callers stay in the async event loop without
    blocking.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._client = StockHistoricalDataClient(
            api_key=config.alpaca_api_key,
            secret_key=config.alpaca_secret_key,
        )

    # ------------------------------------------------------------------
    # Public async API
    # ------------------------------------------------------------------

    async def get_daily_bars(
        self,
        symbol: str,
        days: int = 252,
    ) -> pd.DataFrame:
        """
        Fetch *days* calendar days of daily OHLCV bars for *symbol*.

        Returns a DataFrame with columns:
            date (index), open, high, low, close, volume
        """
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=days + 10)  # buffer for weekends/holidays

        request = StockBarsRequest(
            symbol_or_symbols=symbol.upper(),
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            limit=days,
        )

        loop = asyncio.get_running_loop()
        bars_resp = await loop.run_in_executor(
            None, lambda: self._client.get_stock_bars(request)
        )

        return self._to_dataframe(bars_resp, symbol, index_col="date")

    async def get_intraday_bars(
        self,
        symbol: str,
        timeframe: str = "1Min",
        days: int = 30,
    ) -> pd.DataFrame:
        """
        Fetch intraday bars for *symbol*.

        Parameters
        ----------
        symbol:
            Ticker symbol.
        timeframe:
            One of: ``"1Min"``, ``"5Min"``, ``"15Min"``, ``"1Hour"``.
        days:
            Number of calendar days of history to fetch.

        Returns a DataFrame with columns:
            timestamp (index), open, high, low, close, volume
        """
        if timeframe not in _TIMEFRAME_MAP:
            raise ValueError(
                f"Unsupported timeframe '{timeframe}'. "
                f"Choose from: {list(_TIMEFRAME_MAP)}"
            )

        end = datetime.now(timezone.utc)
        start = end - timedelta(days=days)

        request = StockBarsRequest(
            symbol_or_symbols=symbol.upper(),
            timeframe=_TIMEFRAME_MAP[timeframe],
            start=start,
            end=end,
        )

        loop = asyncio.get_running_loop()
        bars_resp = await loop.run_in_executor(
            None, lambda: self._client.get_stock_bars(request)
        )

        return self._to_dataframe(bars_resp, symbol, index_col="timestamp")

    async def get_all_watchlist_daily(
        self,
        days: int = 252,
    ) -> dict[str, pd.DataFrame]:
        """
        Fetch daily bars for every symbol in config.watchlist in parallel.

        Returns a dict mapping ticker -> DataFrame. Symbols that fail
        (e.g. delisted) are logged and omitted from the result.
        """
        symbols = self._config.watchlist

        async def _fetch_one(symbol: str) -> tuple[str, pd.DataFrame | None]:
            try:
                df = await self.get_daily_bars(symbol, days=days)
                return symbol, df
            except Exception as exc:
                logger.warning("Failed to fetch daily bars for %s: %s", symbol, exc)
                return symbol, None

        results = await asyncio.gather(*(_fetch_one(s) for s in symbols))

        return {sym: df for sym, df in results if df is not None and not df.empty}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _to_dataframe(
        self,
        bars_resp: Any,
        symbol: str,
        index_col: str,
    ) -> pd.DataFrame:
        """Convert an alpaca-py BarSet response to a clean DataFrame."""
        sym = symbol.upper()

        try:
            bar_list = bars_resp[sym]
        except (KeyError, TypeError):
            logger.warning("No bar data returned for %s", sym)
            return pd.DataFrame(
                columns=["open", "high", "low", "close", "volume"]
            )

        if not bar_list:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

        rows = [
            {
                index_col: (
                    b.timestamp.date() if index_col == "date" else b.timestamp
                ),
                "open": float(b.open),
                "high": float(b.high),
                "low": float(b.low),
                "close": float(b.close),
                "volume": float(b.volume),
            }
            for b in bar_list
        ]

        df = pd.DataFrame(rows).set_index(index_col).sort_index()
        return df
