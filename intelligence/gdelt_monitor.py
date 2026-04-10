"""
intelligence/gdelt_monitor.py — GDELT geopolitical/macro news monitor.

Polls two GDELT Doc API endpoints every 15 minutes.
Strongly negative geopolitical articles (tone < -5) are promoted to
TOPIC_EMERGENCY; everything else goes to TOPIC_NEWS_RAW.

Note on tone scores: GDELT's artlist mode does not guarantee per-article
tone fields.  When absent, tone defaults to 0.0 and the emergency
threshold will never trigger from that article.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
from datetime import datetime, timezone
from typing import Any

import aiohttp

from config import Config
from core.event_bus import TOPIC_EMERGENCY, TOPIC_NEWS_RAW, EventBus

logger = logging.getLogger(__name__)

_POLL_SECONDS = 15 * 60          # 15 minutes
_TIMEOUT_SECONDS = 15
_MAX_RETRIES = 2                  # initial attempt + 1 retry
_EMERGENCY_TONE_THRESHOLD = -5.0  # GDELT tone < this → EMERGENCY

_GDELT_BASE = "https://api.gdeltproject.org/api/v2/doc/doc"

_ENDPOINTS: dict[str, str] = {
    "GEOPOLITICAL": (
        "war OR conflict OR military OR sanction OR tariff OR invasion "
        'OR strike OR nuclear'
    ),
    "MARKET": (
        'recession OR "stock market" OR "Federal Reserve" '
        'OR GDP OR inflation OR unemployment'
    ),
}

_COMMON_PARAMS: dict[str, str] = {
    "mode": "artlist",
    "format": "json",
    "maxrecords": "25",
    "sort": "datedesc",
}


# ---------------------------------------------------------------------------
# GDELTMonitor
# ---------------------------------------------------------------------------

class GDELTMonitor:
    """
    Polls GDELT for geopolitical and macro-economic news events.
    GDELT can be unreliable; all failures are logged and silently skipped.
    """

    def __init__(self, config: Config, bus: EventBus) -> None:
        self._config = config
        self._bus = bus
        self._seen: set[str] = set()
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
        asyncio.create_task(self._poll_loop(), name="gdelt-loop")
        logger.info("GDELTMonitor started (interval=%ds).", _POLL_SECONDS)

    async def stop(self) -> None:
        self._running = False
        if self._session:
            await self._session.close()
            self._session = None

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def _poll_loop(self) -> None:
        while self._running:
            for category, query in _ENDPOINTS.items():
                try:
                    await self._fetch_and_publish(category, query)
                except Exception:
                    logger.exception("GDELT poll failed for category %s.", category)
            await asyncio.sleep(_POLL_SECONDS)

    # ------------------------------------------------------------------
    # Fetch + publish
    # ------------------------------------------------------------------

    async def _fetch_and_publish(self, category: str, query: str) -> None:
        params = {**_COMMON_PARAMS, "query": query}
        data = await self._fetch_json(_GDELT_BASE, params)
        if data is None:
            logger.warning("GDELT returned no data for category %s — skipping.", category)
            return

        articles: list[dict] = data.get("articles") or []
        if not articles:
            logger.debug("GDELT: 0 articles for %s.", category)
            return

        published = 0
        for article in articles:
            # English only
            if article.get("language", "").lower() != "english":
                continue

            url: str = article.get("url") or ""
            if not url:
                continue

            url_hash = hashlib.md5(url.encode()).hexdigest()[:16]
            if url_hash in self._seen:
                continue
            self._seen.add(url_hash)

            tone = float(article.get("tone", 0.0))
            headline: str = article.get("title") or ""
            seen_date: str = article.get("seendate") or datetime.now(timezone.utc).isoformat()
            source_country: str = article.get("sourcecountry") or ""

            payload: dict[str, Any] = {
                "source": "gdelt",
                "headline": headline,
                "url": url,
                "ticker": "",
                "published_at": seen_date,
                "full_description": headline,
                "tone_score": tone,
                "source_country": source_country,
                "category": category,
            }

            if category == "GEOPOLITICAL" and tone < _EMERGENCY_TONE_THRESHOLD:
                await self._bus.publish(
                    TOPIC_EMERGENCY,
                    {
                        **payload,
                        "is_emergency": True,
                        "action_hint": "Broad market risk event",
                    },
                )
                logger.warning(
                    "GDELT EMERGENCY: tone=%.1f  '%s'", tone, headline[:80]
                )
            else:
                await self._bus.publish(TOPIC_NEWS_RAW, payload)

            published += 1

        if published:
            logger.info("GDELT [%s]: published %d new articles.", category, published)

    # ------------------------------------------------------------------
    # HTTP helper — timeout 15 s, retry once, then return None
    # ------------------------------------------------------------------

    async def _fetch_json(
        self,
        url: str,
        params: dict[str, str],
    ) -> dict | None:
        if not self._session:
            return None

        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                async with self._session.get(url, params=params) as resp:
                    if resp.status == 200:
                        return await resp.json(content_type=None)
                    logger.warning(
                        "GDELT HTTP %d (attempt %d/%d).", resp.status, attempt + 1, _MAX_RETRIES
                    )
                    return None   # non-200: don't retry
            except asyncio.TimeoutError as exc:
                last_exc = exc
                logger.warning(
                    "GDELT timeout (attempt %d/%d).", attempt + 1, _MAX_RETRIES
                )
            except aiohttp.ClientError as exc:
                last_exc = exc
                logger.warning(
                    "GDELT client error (attempt %d/%d): %s", attempt + 1, _MAX_RETRIES, exc
                )

            if attempt < _MAX_RETRIES - 1:
                await asyncio.sleep(2)

        logger.warning("GDELT: all retries exhausted — skipping until next cycle.")
        return None
