"""
data/portfolio_feed.py — Alpaca live portfolio state poller.

Fetches positions and account snapshot every 30 seconds via Alpaca REST,
enriches each position with days_held and a 7-day rolling daily P&L
history, then publishes the full bundle to TOPIC_PORTFOLIO_SNAPSHOT.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict, deque
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from config import Config
from core.event_bus import TOPIC_PORTFOLIO_SNAPSHOT, EventBus

logger = logging.getLogger(__name__)

_POLL_SECONDS = 30
_FIRST_SEEN_CACHE = Path("position_first_seen.json")


# ---------------------------------------------------------------------------
# First-seen cache (persists entry dates across restarts)
# ---------------------------------------------------------------------------

def _load_first_seen() -> dict[str, str]:
    if _FIRST_SEEN_CACHE.exists():
        try:
            return json.loads(_FIRST_SEEN_CACHE.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _save_first_seen(data: dict[str, str]) -> None:
    try:
        _FIRST_SEEN_CACHE.write_text(json.dumps(data, indent=2))
    except OSError as exc:
        logger.warning("Could not save first-seen cache: %s", exc)


# ---------------------------------------------------------------------------
# PortfolioFeed
# ---------------------------------------------------------------------------

class PortfolioFeed:
    """
    Polls Alpaca REST every 30 seconds and publishes TOPIC_PORTFOLIO_SNAPSHOT.

    Uses alpaca-py TradingClient (synchronous) via run_in_executor so the
    event loop stays unblocked.
    """

    def __init__(self, config: Config, bus: EventBus) -> None:
        self._config = config
        self._bus = bus
        self._client: Any = None  # TradingClient — created lazily in start()
        self._running = False

        # ticker → first date we observed this position (ISO string)
        self._first_seen: dict[str, str] = _load_first_seen()

        # ticker → deque of (date_str, price) for daily P&L history
        # We keep one entry per calendar day by de-duplicating on date
        self._daily_prices: dict[str, list[tuple[str, float]]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            self._client = await loop.run_in_executor(None, self._create_client)
        except Exception:
            logger.exception("Failed to create Alpaca TradingClient.")
            return

        self._running = True
        asyncio.create_task(self._poll_loop(), name="portfolio-feed-loop")
        logger.info(
            "PortfolioFeed started (paper=%s, interval=%ds).",
            self._config.alpaca_paper_trading, _POLL_SECONDS,
        )

    async def stop(self) -> None:
        self._running = False

    def _create_client(self) -> Any:
        from alpaca.trading.client import TradingClient  # noqa: PLC0415
        return TradingClient(
            api_key=self._config.alpaca_api_key,
            secret_key=self._config.alpaca_secret_key,
            paper=self._config.alpaca_paper_trading,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def get_positions(self) -> list[dict]:
        if not self._client:
            return []
        loop = asyncio.get_running_loop()
        raw_positions = await loop.run_in_executor(
            None, self._client.get_all_positions
        )
        today = date.today().isoformat()
        result: list[dict] = []

        for p in raw_positions:
            ticker = str(p.symbol).upper()

            # Record first-seen date
            if ticker not in self._first_seen:
                self._first_seen[ticker] = today
                _save_first_seen(self._first_seen)

            first_date = date.fromisoformat(self._first_seen[ticker])
            days_held = (date.today() - first_date).days

            current_price = float(p.current_price or 0)
            self._record_daily_price(ticker, today, current_price)

            pnl_history = self._build_pnl_history(ticker)

            result.append({
                "ticker": ticker,
                "qty": float(p.qty or 0),
                "avg_entry_price": float(p.avg_entry_price or 0),
                "current_price": current_price,
                "market_value": float(p.market_value or 0),
                "unrealized_pnl": float(p.unrealized_pl or 0),
                "unrealized_pnl_pct": float(p.unrealized_plpc or 0) * 100,
                "side": str(p.side.value if hasattr(p.side, "value") else p.side).lower(),
                "days_held": days_held,
                "pnl_history_7d": pnl_history,
            })

        return result

    async def get_account(self) -> dict:
        if not self._client:
            return {}
        loop = asyncio.get_running_loop()
        acct = await loop.run_in_executor(None, self._client.get_account)
        return {
            "equity": float(acct.equity or 0),
            "cash": float(acct.cash or 0),
            "portfolio_value": float(acct.portfolio_value or 0),
            "buying_power": float(acct.buying_power or 0),
        }

    # ------------------------------------------------------------------
    # Polling loop
    # ------------------------------------------------------------------

    async def _poll_loop(self) -> None:
        while self._running:
            try:
                positions = await self.get_positions()
                account = await self.get_account()

                await self._bus.publish(
                    TOPIC_PORTFOLIO_SNAPSHOT,
                    {
                        "positions": positions,
                        "account": account,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )
                logger.debug(
                    "Portfolio snapshot: %d positions, equity=$%.2f",
                    len(positions),
                    account.get("equity", 0),
                )
            except Exception:
                logger.exception("PortfolioFeed poll error — will retry.")

            await asyncio.sleep(_POLL_SECONDS)

    # ------------------------------------------------------------------
    # Daily P&L history helpers
    # ------------------------------------------------------------------

    def _record_daily_price(self, ticker: str, today: str, price: float) -> None:
        """Store one price entry per calendar day (last price of each day wins)."""
        history = self._daily_prices[ticker]
        if history and history[-1][0] == today:
            history[-1] = (today, price)   # update today's entry in-place
        else:
            history.append((today, price))
            # Trim to last 8 entries (need 8 boundaries for 7 changes)
            if len(history) > 8:
                self._daily_prices[ticker] = history[-8:]

    def _build_pnl_history(self, ticker: str) -> list[float]:
        """
        Return list of daily P&L % (last 7 days).
        Each value = (close_day_N / close_day_N-1 - 1) * 100.
        """
        history = self._daily_prices[ticker]
        if len(history) < 2:
            return []
        return [
            round((history[i][1] / history[i - 1][1] - 1) * 100, 3)
            for i in range(1, len(history))
        ][-7:]
