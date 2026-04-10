"""
intelligence/trump_tracker.py — Political statement monitor.

Two signal paths:
  1. Truth Social RSS (optional, every 90 s) — fails silently if unavailable.
  2. TOPIC_NEWS_RAW subscription — filters existing news for political content.

Never raises to the caller; all exceptions are caught and logged.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

import aiohttp
import feedparser

from config import Config
from core.event_bus import TOPIC_NEWS_RAW, EventBus

logger = logging.getLogger(__name__)

_RSS_URL = "https://truthsocial.com/@realDonaldTrump.rss"
_POLL_SECONDS = 90
_TIMEOUT_SECONDS = 10

# ---------------------------------------------------------------------------
# Keyword groups (all lowercase for case-insensitive matching)
# ---------------------------------------------------------------------------

_BULLISH_WORDS: list[str] = [
    "deal", "agreement", "productive", "ceasefire",
    "rate cut", "stimulus", "trade deal", "resolved",
]

_BEARISH_WORDS: list[str] = [
    "tariff", "sanction", "ban", "war", "military",
    "invasion", "shutdown", "recession", "crash",
    "escalate", "retaliate", "default",
]

# Any match here bypasses scoring and fires immediately as an emergency
_EMERGENCY_PHRASES: list[str] = [
    "war declared", "nuclear", "attack", "invasion begins",
    "market closed", "circuit breaker",
]

# Headlines/sources containing these strings are filtered as political content
_POLITICAL_FILTERS: list[str] = [
    "trump", "president trump", "white house",
    "executive order", "donald trump",
]


# ---------------------------------------------------------------------------
# Helpers (pure, module-level)
# ---------------------------------------------------------------------------

def _contains_any(text: str, phrases: list[str]) -> bool:
    lower = text.lower()
    return any(p in lower for p in phrases)


def _classify(text: str) -> tuple[str, str]:
    """
    Return (sentiment, priority) for a body of text.
    sentiment: "positive" | "negative" | "neutral"
    priority:  "EMERGENCY" | "HIGH" | "NORMAL"
    """
    lower = text.lower()

    if any(p in lower for p in _EMERGENCY_PHRASES):
        return "negative", "EMERGENCY"
    if any(p in lower for p in _BEARISH_WORDS):
        return "negative", "HIGH"
    if any(p in lower for p in _BULLISH_WORDS):
        return "positive", "HIGH"
    return "neutral", "NORMAL"


# ---------------------------------------------------------------------------
# TrumpTracker
# ---------------------------------------------------------------------------

class TrumpTracker:
    """
    Monitors political statements from Trump-related sources and
    classifies them for downstream sentiment processing.

    Truth Social RSS is treated as optional — the system is not degraded
    when the feed is unavailable.
    """

    def __init__(self, config: Config, bus: EventBus) -> None:
        self._config = config
        self._bus = bus
        self._seen_ids: set[str] = set()
        self._session: aiohttp.ClientSession | None = None
        self._running = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=_TIMEOUT_SECONDS),
            headers={"User-Agent": "StockSentinel/1.0"},
        )
        self._running = True
        # Subscribe to existing news pipeline
        self._bus.subscribe(TOPIC_NEWS_RAW, self._on_news_raw, name="TrumpTracker")
        # Start optional Truth Social poller
        asyncio.create_task(self._rss_loop(), name="trump-rss-loop")
        logger.info("TrumpTracker started.")

    async def stop(self) -> None:
        self._running = False
        if self._session:
            await self._session.close()
            self._session = None

    # ------------------------------------------------------------------
    # Path 1 — Truth Social RSS
    # ------------------------------------------------------------------

    async def _rss_loop(self) -> None:
        while self._running:
            try:
                await self._poll_rss()
            except Exception:
                # Intentional broad catch — Truth Social is optional
                logger.warning("Truth Social RSS unavailable — skipping cycle.", exc_info=True)
            await asyncio.sleep(_POLL_SECONDS)

    async def _poll_rss(self) -> None:
        if not self._session:
            return

        try:
            async with self._session.get(_RSS_URL) as resp:
                if resp.status != 200:
                    logger.warning(
                        "Truth Social RSS returned HTTP %d — skipping.", resp.status
                    )
                    return
                text = await resp.text()
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logger.warning("Truth Social RSS fetch failed: %s", exc)
            return

        loop = asyncio.get_running_loop()
        try:
            feed = await loop.run_in_executor(None, feedparser.parse, text)
        except Exception as exc:
            logger.warning("feedparser error on Truth Social feed: %s", exc)
            return

        new_count = 0
        for entry in feed.entries:
            entry_id: str = entry.get("id") or entry.get("link") or ""
            if not entry_id or entry_id in self._seen_ids:
                continue
            self._seen_ids.add(entry_id)

            headline: str = entry.get("title") or entry.get("summary") or ""
            published: str = entry.get("published") or datetime.now(timezone.utc).isoformat()
            full_text: str = (entry.get("summary") or "") + " " + headline

            await self._dispatch(
                headline=headline,
                full_text=full_text,
                url=entry_id,
                published_at=published,
                source="trump_tracker_rss",
            )
            new_count += 1

        if new_count:
            logger.info("TrumpTracker RSS: dispatched %d new posts.", new_count)

    # ------------------------------------------------------------------
    # Path 2 — TOPIC_NEWS_RAW subscription
    # ------------------------------------------------------------------

    async def _on_news_raw(self, payload: dict) -> None:
        try:
            headline: str = payload.get("headline") or ""
            description: str = payload.get("full_description") or ""
            source: str = payload.get("source") or ""

            # Only process if the content is politically relevant
            combined = f"{headline} {description} {source}".lower()
            if not any(f in combined for f in _POLITICAL_FILTERS):
                return

            # Avoid double-processing our own re-published payloads
            if source == "trump_tracker":
                return

            url: str = payload.get("url") or ""
            published_at: str = (
                payload.get("published_at") or payload.get("filed_at") or
                datetime.now(timezone.utc).isoformat()
            )

            await self._dispatch(
                headline=headline,
                full_text=f"{headline} {description}",
                url=url,
                published_at=published_at,
                source="trump_tracker",
            )
        except Exception:
            logger.exception("TrumpTracker._on_news_raw raised unexpectedly.")

    # ------------------------------------------------------------------
    # Dispatch — classify and route
    # ------------------------------------------------------------------

    async def _dispatch(
        self,
        headline: str,
        full_text: str,
        url: str,
        published_at: str,
        source: str,
    ) -> None:
        """Classify text and publish to the appropriate topic."""
        try:
            sentiment, priority = _classify(full_text)

            payload: dict[str, Any] = {
                "source": source,
                "headline": headline,
                "url": url,
                "ticker": "",
                "published_at": published_at,
                "full_description": full_text[:500],
                "sentiment": sentiment,
                "confidence": 0.75,   # heuristic; calibrator will refine
                "priority": priority,
            }

            if priority == "EMERGENCY":
                payload["is_emergency"] = True
                await self._bus.publish_emergency(payload)
                logger.warning("TrumpTracker EMERGENCY: '%s'", headline[:100])
            elif priority == "HIGH":
                await self._bus.publish(TOPIC_NEWS_RAW, payload)
                logger.info(
                    "TrumpTracker [%s/%s]: '%s'", priority, sentiment, headline[:80]
                )
            # NORMAL priority — drop silently (low signal-to-noise)

        except Exception:
            logger.exception("TrumpTracker._dispatch raised unexpectedly.")
