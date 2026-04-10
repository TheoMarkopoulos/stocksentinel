"""
intelligence/intel_aggregator.py — Per-ticker rolling intelligence scorer.

Aggregates TOPIC_NEWS_SIGNAL and TOPIC_EMERGENCY payloads over a 30-minute
window with recency-weighted sentiment, then:
  - Publishes a lightweight intel supplement to TOPIC_CALIBRATION so the
    calibration layer has up-to-date news context when scoring signals.
  - Exposes get_ticker_intel() for synchronous polling by the portfolio
    monitor.
"""
from __future__ import annotations

import asyncio
import logging
import math
from datetime import datetime, timezone
from typing import Any

from config import Config
from core.event_bus import TOPIC_CALIBRATION, TOPIC_EMERGENCY, TOPIC_NEWS_SIGNAL, EventBus

logger = logging.getLogger(__name__)

_WINDOW_MINUTES = 30.0
_EMERGENCY_WINDOW_MINUTES = 10.0
_DECAY_BASE = 0.7           # weight = 0.7 ^ (minutes_ago / 5)
_DECAY_HALF_LIFE = 5.0      # minutes per decay step
_MAX_HEADLINES = 3


# ---------------------------------------------------------------------------
# IntelAggregator
# ---------------------------------------------------------------------------

class IntelAggregator:
    """
    Rolling 30-minute intelligence scorer per ticker.

    Weight formula (recency decay):
        w = 0.7 ^ (minutes_since_arrival / 5)
    """

    def __init__(self, config: Config, bus: EventBus) -> None:
        self._config = config
        self._bus = bus
        # ticker → list of (monotonic_arrival_time, payload)
        self._entries: dict[str, list[tuple[float, dict]]] = {}
        # ticker → list of monotonic_arrival_time for emergency events
        self._emergency_times: dict[str, list[float]] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._bus.subscribe(TOPIC_NEWS_SIGNAL, self._on_news_signal, name="IntelAgg:news")
        self._bus.subscribe(TOPIC_EMERGENCY, self._on_emergency, name="IntelAgg:emergency")
        logger.info("IntelAggregator subscribed to NEWS_SIGNAL and EMERGENCY.")

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    async def _on_news_signal(self, payload: dict) -> None:
        ticker = payload.get("ticker") or ""
        if not ticker:
            return

        now = asyncio.get_event_loop().time()
        self._entries.setdefault(ticker, []).append((now, payload))
        self._prune(ticker, now)
        await self._publish_intel(ticker, now)

    async def _on_emergency(self, payload: dict) -> None:
        ticker = payload.get("ticker") or ""
        now = asyncio.get_event_loop().time()

        # Record emergency time — even for empty ticker (market-wide)
        target = ticker or "__market__"
        self._emergency_times.setdefault(target, []).append(now)
        self._prune_emergencies(target, now)

        if ticker:
            # Also ingest as a news entry (strongly negative)
            synthetic = {
                "ticker": ticker,
                "headline": payload.get("headline") or "EMERGENCY alert",
                "source": payload.get("source") or "emergency",
                "sentiment": "NEGATIVE",
                "net_sentiment": -1.0,
                "positive_score": 0.0,
                "negative_score": 1.0,
                "is_emergency": True,
            }
            self._entries.setdefault(ticker, []).append((now, synthetic))
            self._prune(ticker, now)
            await self._publish_intel(ticker, now)

    # ------------------------------------------------------------------
    # Pruning
    # ------------------------------------------------------------------

    def _prune(self, ticker: str, now: float) -> None:
        cutoff = now - _WINDOW_MINUTES * 60
        entries = self._entries.get(ticker, [])
        self._entries[ticker] = [(t, p) for t, p in entries if t >= cutoff]

    def _prune_emergencies(self, key: str, now: float) -> None:
        cutoff = now - _EMERGENCY_WINDOW_MINUTES * 60
        self._emergency_times[key] = [
            t for t in self._emergency_times[key] if t >= cutoff
        ]

    # ------------------------------------------------------------------
    # Score computation
    # ------------------------------------------------------------------

    def _compute_intel(self, ticker: str, now: float) -> dict[str, Any]:
        entries = self._entries.get(ticker, [])

        weighted_sum = 0.0
        weight_total = 0.0
        sources: set[str] = set()
        headlines: list[tuple[float, str]] = []  # (time, headline)

        for t, p in entries:
            minutes_ago = (now - t) / 60.0
            weight = _DECAY_BASE ** (minutes_ago / _DECAY_HALF_LIFE)
            net = float(p.get("net_sentiment", 0.0))
            weighted_sum += weight * net
            weight_total += weight

            src = p.get("source") or ""
            if src:
                sources.add(src)

            headline = p.get("headline") or ""
            if headline:
                headlines.append((t, headline))

        sentiment_score = weighted_sum / weight_total if weight_total > 0 else 0.0

        # Emergency flag: any emergency in last 10 min for this ticker OR market-wide
        emergency_cutoff = now - _EMERGENCY_WINDOW_MINUTES * 60
        ticker_emergencies = self._emergency_times.get(ticker, [])
        market_emergencies = self._emergency_times.get("__market__", [])
        emergency_flag = any(t >= emergency_cutoff for t in ticker_emergencies + market_emergencies)

        # Most recent headlines
        headlines.sort(key=lambda x: x[0], reverse=True)
        top_headlines = [h for _, h in headlines[:_MAX_HEADLINES]]

        return {
            "ticker": ticker,
            "sentiment_score": round(sentiment_score, 4),
            "source_count": len(sources),
            "emergency_flag": emergency_flag,
            "top_headlines": top_headlines,
            "last_updated": datetime.now(timezone.utc).isoformat(),
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_ticker_intel(self, ticker: str) -> dict[str, Any]:
        """
        Synchronous snapshot of current rolling intel for *ticker*.
        Safe to call from the portfolio monitor at any time.
        """
        now = asyncio.get_event_loop().time()
        self._prune(ticker, now)
        return self._compute_intel(ticker, now)

    # ------------------------------------------------------------------
    # Publish to TOPIC_CALIBRATION
    # ------------------------------------------------------------------

    async def _publish_intel(self, ticker: str, now: float) -> None:
        intel = self._compute_intel(ticker, now)
        await self._bus.publish(
            TOPIC_CALIBRATION,
            {
                "source": "intel_aggregator",
                "ticker": ticker,
                "sentiment_score": intel["sentiment_score"],
                "source_count": intel["source_count"],
                "emergency_flag": intel["emergency_flag"],
                "top_headlines": intel["top_headlines"],
                "timestamp": intel["last_updated"],
            },
        )
        logger.debug(
            "Intel [%s]: score=%.3f sources=%d emergency=%s",
            ticker, intel["sentiment_score"], intel["source_count"], intel["emergency_flag"],
        )
