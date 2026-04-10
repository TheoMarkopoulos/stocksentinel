"""
intelligence/social_monitor.py — Reddit + SentimentRadar social signal monitor.

Both data sources are OPTIONAL.  Missing credentials disable the
corresponding subsystem; errors within a subsystem never propagate to the
rest of the application.
"""
from __future__ import annotations

import asyncio
import logging
import re
import threading
import time as time_mod
from collections import deque
from datetime import datetime, timezone
from typing import Any

import aiohttp

from config import Config
from core.event_bus import TOPIC_NEWS_RAW, EventBus

logger = logging.getLogger(__name__)

# ---- tunables ---------------------------------------------------------------
_REDDIT_SUBREDDITS = "wallstreetbets+stocks+investing+options"
_REDDIT_RATE_LIMIT = 200          # max posts per minute per combined stream
_REDDIT_BUZZ_THRESHOLD = 100.0    # minimum buzz score to publish
_SR_POLL_SECONDS = 120            # SentimentRadar: every 2 minutes
_SR_SENTIMENT_SPIKE = 0.3         # | Δsentiment | threshold
_SR_MENTION_SURGE_MULTIPLE = 3.0  # mention_count > N × hourly average
_SR_MENTION_WINDOW = 30           # 30 samples × 2 min = 60-min rolling window
_SR_TIMEOUT = 10
_TICKER_DOLLAR_RE = re.compile(r'\$([A-Z]{1,5})\b')


# ---------------------------------------------------------------------------
# Ticker extraction (pure)
# ---------------------------------------------------------------------------

def _extract_tickers(text: str, watchlist: list[str]) -> list[str]:
    """
    Find watchlist tickers in *text* via two strategies:
      1. $TICKER format (dollar-sign prefix)
      2. Word-boundary match against every symbol in the watchlist
    Returns de-duplicated list, watchlist-filtered.
    """
    found: set[str] = set()
    upper = text.upper()

    for m in _TICKER_DOLLAR_RE.finditer(upper):
        candidate = m.group(1)
        if candidate in watchlist:
            found.add(candidate)

    for ticker in watchlist:
        if re.search(r'\b' + re.escape(ticker) + r'\b', upper):
            found.add(ticker)

    return sorted(found)


# ---------------------------------------------------------------------------
# SocialMonitor
# ---------------------------------------------------------------------------

class SocialMonitor:
    """
    Monitors Reddit and SentimentRadar for social signals on watchlist tickers.
    Each subsystem checks for credentials on startup and disables itself
    gracefully when they are absent or unusable.
    """

    def __init__(self, config: Config, bus: EventBus) -> None:
        self._config = config
        self._bus = bus
        self._running = False

        # Reddit state
        self._reddit_enabled = False
        self._reddit_queue: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._stop_event = threading.Event()
        self._rate_times: deque[float] = deque()   # submission arrival monotonic times

        # SentimentRadar state
        self._sr_enabled = False
        self._session: aiohttp.ClientSession | None = None
        # ticker → (last_sentiment_score, monotonic_time_recorded)
        self._sr_last: dict[str, tuple[float, float]] = {}
        # ticker → rolling deque of mention_count observations
        self._sr_mentions: dict[str, deque[float]] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._running = True
        loop = asyncio.get_event_loop()

        # ---- Reddit ----
        if self._config.has_reddit_credentials():
            try:
                self._start_reddit_thread(loop)
                asyncio.create_task(self._reddit_consumer(), name="reddit-consumer")
                self._reddit_enabled = True
                logger.info("Reddit monitoring enabled (%s).", _REDDIT_SUBREDDITS)
            except Exception:
                logger.exception("Reddit setup failed — monitoring disabled.")
        else:
            logger.info("Reddit monitoring disabled — no credentials.")

        # ---- SentimentRadar ----
        if self._config.has_sentimentradar_credentials():
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=_SR_TIMEOUT),
                headers={"User-Agent": "StockSentinel/1.0"},
            )
            self._sr_enabled = True
            asyncio.create_task(self._sentimentradar_loop(), name="sentimentradar-loop")
            logger.info("SentimentRadar monitoring enabled.")
        else:
            logger.info("SentimentRadar disabled — no API key.")

    async def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._session:
            await self._session.close()
            self._session = None

    # ------------------------------------------------------------------
    # PART 1 — Reddit
    # ------------------------------------------------------------------

    def _start_reddit_thread(self, loop: asyncio.AbstractEventLoop) -> None:
        """Spin up a daemon thread that runs the PRAW stream and feeds the queue."""
        t = threading.Thread(
            target=self._reddit_stream_worker,
            args=(loop,),
            daemon=True,
            name="reddit-stream",
        )
        t.start()

    def _reddit_stream_worker(self, loop: asyncio.AbstractEventLoop) -> None:
        """Blocking PRAW stream — runs in a background daemon thread."""
        try:
            import praw  # noqa: PLC0415 — intentional lazy import

            reddit = praw.Reddit(
                client_id=self._config.reddit_client_id,
                client_secret=self._config.reddit_client_secret,
                user_agent=self._config.reddit_user_agent or "StockSentinel/1.0",
            )
            subreddit = reddit.subreddit(_REDDIT_SUBREDDITS)
            # pause_after=0 → returns None immediately when no new items,
            # allowing the stop_event check without a long block.
            for submission in subreddit.stream.submissions(
                pause_after=0, skip_existing=True
            ):
                if self._stop_event.is_set():
                    break
                if submission is None:
                    time_mod.sleep(1)
                    continue
                try:
                    loop.call_soon_threadsafe(self._reddit_queue.put_nowait, submission)
                except asyncio.QueueFull:
                    pass  # drop if consumer is lagging
        except Exception:
            logger.warning("Reddit stream thread terminated unexpectedly.", exc_info=True)

    async def _reddit_consumer(self) -> None:
        """Async consumer: reads submissions from the bridged queue."""
        watchlist = self._config.watchlist

        while self._running:
            try:
                submission = self._reddit_queue.get_nowait()
            except asyncio.QueueEmpty:
                await asyncio.sleep(0.2)
                continue

            try:
                await self._handle_submission(submission, watchlist)
            except Exception:
                logger.debug("Reddit submission handling error.", exc_info=True)

    async def _handle_submission(self, submission: Any, watchlist: list[str]) -> None:
        now = asyncio.get_event_loop().time()

        # Rate limit: max _REDDIT_RATE_LIMIT submissions per 60-second window
        cutoff = now - 60.0
        while self._rate_times and self._rate_times[0] < cutoff:
            self._rate_times.popleft()
        if len(self._rate_times) >= _REDDIT_RATE_LIMIT:
            return
        self._rate_times.append(now)

        title: str = getattr(submission, "title", "") or ""
        body: str = getattr(submission, "selftext", "") or ""
        full_text = f"{title} {body}"

        tickers = _extract_tickers(full_text, watchlist)
        if not tickers:
            return

        buzz_score = float(getattr(submission, "score", 0) or 0) + \
                     float(getattr(submission, "num_comments", 0) or 0) * 0.5

        if buzz_score < _REDDIT_BUZZ_THRESHOLD:
            return

        url = getattr(submission, "url", "") or ""
        sub_name = getattr(getattr(submission, "subreddit", None), "display_name", "")

        for ticker in tickers:
            await self._bus.publish(
                TOPIC_NEWS_RAW,
                {
                    "source": "reddit",
                    "headline": title[:200],
                    "url": url,
                    "ticker": ticker,
                    "published_at": datetime.now(timezone.utc).isoformat(),
                    "full_description": body[:500],
                    "buzz_score": round(buzz_score, 1),
                    "subreddit": sub_name,
                },
            )
            logger.info(
                "Reddit buzz signal: %s buzz=%.0f sub=%s", ticker, buzz_score, sub_name
            )

    # ------------------------------------------------------------------
    # PART 2 — SentimentRadar
    # ------------------------------------------------------------------

    async def _sentimentradar_loop(self) -> None:
        while self._running:
            for ticker in self._config.watchlist:
                try:
                    await self._poll_sentimentradar(ticker)
                except Exception:
                    logger.debug("SentimentRadar error for %s.", ticker, exc_info=True)
            await asyncio.sleep(_SR_POLL_SECONDS)

    async def _poll_sentimentradar(self, ticker: str) -> None:
        if not self._session:
            return

        url = (
            f"https://api.sentimentradar.ai/v1/sentiment/ticker"
            f"/{ticker}?interval=1h"
        )
        try:
            async with self._session.get(
                url,
                headers={"Authorization": f"Bearer {self._config.sentimentradar_key}"},
            ) as resp:
                if resp.status != 200:
                    logger.debug("SentimentRadar HTTP %d for %s.", resp.status, ticker)
                    return
                data: dict = await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logger.debug("SentimentRadar fetch error for %s: %s", ticker, exc)
            return

        sentiment_score: float = float(data.get("sentiment_score", 0.0))
        mention_count: float = float(data.get("mention_count", 0.0))

        now = asyncio.get_event_loop().time()
        publish_reason: str | None = None

        # ---- Sentiment spike detection ----
        if ticker in self._sr_last:
            prev_score, prev_time = self._sr_last[ticker]
            elapsed_min = (now - prev_time) / 60.0
            if elapsed_min <= 5.0 and abs(sentiment_score - prev_score) > _SR_SENTIMENT_SPIKE:
                publish_reason = "sentiment_spike"

        self._sr_last[ticker] = (sentiment_score, now)

        # ---- Mention surge detection ----
        window = self._sr_mentions.setdefault(
            ticker, deque(maxlen=_SR_MENTION_WINDOW)
        )
        window.append(mention_count)

        if len(window) >= _SR_MENTION_WINDOW:
            hourly_avg = sum(window) / len(window)
            if hourly_avg > 0 and mention_count > _SR_MENTION_SURGE_MULTIPLE * hourly_avg:
                publish_reason = publish_reason or "mention_surge"

        if not publish_reason:
            return

        await self._bus.publish(
            TOPIC_NEWS_RAW,
            {
                "source": "social_sentiment",
                "headline": f"Social signal [{publish_reason}]: {ticker}",
                "url": "",
                "ticker": ticker,
                "published_at": datetime.now(timezone.utc).isoformat(),
                "full_description": (
                    f"SentimentRadar: score={sentiment_score:.3f} "
                    f"mentions={mention_count:.0f} reason={publish_reason}"
                ),
                "sentiment_score": round(sentiment_score, 4),
                "mention_count": mention_count,
                "trigger": publish_reason,
            },
        )
        logger.info(
            "SentimentRadar signal [%s]: %s score=%.3f mentions=%.0f",
            publish_reason, ticker, sentiment_score, mention_count,
        )
