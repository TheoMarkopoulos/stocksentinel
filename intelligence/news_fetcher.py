"""
intelligence/news_fetcher.py — News & SEC EDGAR ingestion.

Two polling loops publish raw article/filing dicts to TOPIC_NEWS_RAW:

  1. NewsAPI (every 60 s): ticker mentions + macro keywords
  2. SEC EDGAR 8-K (every 120 s): EDGAR RSS + EFTS full-text search

All EDGAR requests carry the required User-Agent header.
Deduplication is via URL-hash; retries use exponential backoff.
"""
from __future__ import annotations

import asyncio
import hashlib
import html
import logging
import re
from datetime import date, datetime, timezone
from typing import Any

import aiohttp
import feedparser

from config import Config
from core.event_bus import TOPIC_NEWS_RAW, EventBus

logger = logging.getLogger(__name__)

# ---- tunables ---------------------------------------------------------------
_NEWS_POLL_SECONDS = 60
_EDGAR_POLL_SECONDS = 120
_REQUEST_TIMEOUT_SECONDS = 10
_MAX_RETRIES = 3

# EDGAR requires a non-empty, descriptive User-Agent identifying your app and
# a contact address.  Update the email below before deploying.
_EDGAR_USER_AGENT = "StockSentinel/1.0 (stocksentinel@example.com)"

_NEWSAPI_BASE = "https://newsapi.org/v2/everything"
_EDGAR_RSS_URL = (
    "https://www.sec.gov/cgi-bin/browse-edgar"
    "?action=getcurrent&type=8-K&dateb=&owner=include"
    "&count=40&search_text=&output=atom"
)
_EDGAR_EFTS_BASE = "https://efts.sec.gov/LATEST/search-index"
_EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

_MACRO_QUERY = (
    "Federal Reserve OR Powell OR FOMC OR tariff OR recession "
    "OR earnings OR \"rate cut\" OR \"rate hike\""
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _url_hash(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:16]


def _strip_html(text: str) -> str:
    return html.unescape(_HTML_TAG_RE.sub(" ", text)).strip()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _today_str() -> str:
    return date.today().isoformat()


def _ticker_query(tickers: list[str]) -> str:
    """Build an OR-joined NewsAPI query for a batch of tickers."""
    return " OR ".join(f'"{t}"' for t in tickers)


# ---------------------------------------------------------------------------
# NewsFetcher
# ---------------------------------------------------------------------------

class NewsFetcher:
    """
    Polls NewsAPI and SEC EDGAR, deduplicates articles by URL hash,
    and publishes raw payloads to TOPIC_NEWS_RAW.
    """

    def __init__(self, config: Config, bus: EventBus) -> None:
        self._config = config
        self._bus = bus
        self._seen: set[str] = set()          # URL hashes seen this session
        self._session: aiohttp.ClientSession | None = None
        # CIK (zero-padded str) → ticker symbol
        self._cik_to_ticker: dict[str, str] = {}
        self._running = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        timeout = aiohttp.ClientTimeout(total=_REQUEST_TIMEOUT_SECONDS)
        self._session = aiohttp.ClientSession(
            headers={"User-Agent": _EDGAR_USER_AGENT},
            timeout=timeout,
        )
        self._running = True
        await self._load_cik_ticker_map()
        asyncio.create_task(self._news_api_loop(), name="news-api-loop")
        asyncio.create_task(self._edgar_loop(), name="edgar-loop")
        logger.info("NewsFetcher started.")

    async def stop(self) -> None:
        self._running = False
        if self._session:
            await self._session.close()
            self._session = None
        logger.info("NewsFetcher stopped.")

    # ------------------------------------------------------------------
    # CIK → ticker map (SEC company_tickers.json)
    # ------------------------------------------------------------------

    async def _load_cik_ticker_map(self) -> None:
        data = await self._fetch_json(_EDGAR_TICKERS_URL)
        if not data:
            logger.warning("Could not load SEC CIK→ticker map; CIK lookups will be empty.")
            return
        for entry in data.values():
            cik = str(entry.get("cik_str", "")).zfill(10)
            ticker = str(entry.get("ticker", "")).upper()
            if cik and ticker:
                self._cik_to_ticker[cik] = ticker
        logger.info("Loaded %d CIK→ticker mappings.", len(self._cik_to_ticker))

    def _cik_to_tick(self, raw_cik: str) -> str:
        """Normalise CIK to 10-digit zero-padded and look up ticker."""
        padded = str(raw_cik).lstrip("0").zfill(10)
        return self._cik_to_ticker.get(padded, "")

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    async def _fetch_json(
        self,
        url: str,
        params: dict | None = None,
        extra_headers: dict | None = None,
    ) -> dict | list | None:
        assert self._session or url == _EDGAR_TICKERS_URL  # pre-start use
        session = self._session or aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=_REQUEST_TIMEOUT_SECONDS)
        )
        headers = extra_headers or {}

        for attempt in range(_MAX_RETRIES):
            try:
                async with session.get(url, params=params, headers=headers) as resp:
                    if resp.status == 200:
                        return await resp.json(content_type=None)
                    if resp.status == 429:
                        wait = 2 ** (attempt + 1)
                        logger.warning("Rate-limited by %s — waiting %ds.", url, wait)
                        await asyncio.sleep(wait)
                        continue
                    logger.warning("HTTP %d from %s", resp.status, url)
                    return None
            except asyncio.TimeoutError:
                logger.warning("Timeout %s (attempt %d/%d)", url, attempt + 1, _MAX_RETRIES)
            except aiohttp.ClientError as exc:
                logger.warning("Client error %s: %s (attempt %d/%d)",
                               url, exc, attempt + 1, _MAX_RETRIES)
            if attempt < _MAX_RETRIES - 1:
                await asyncio.sleep(2 ** attempt)

        return None

    async def _fetch_text(
        self,
        url: str,
        params: dict | None = None,
    ) -> str | None:
        if not self._session:
            return None
        for attempt in range(_MAX_RETRIES):
            try:
                async with self._session.get(url, params=params) as resp:
                    if resp.status == 200:
                        return await resp.text()
                    logger.warning("HTTP %d from %s", resp.status, url)
                    return None
            except asyncio.TimeoutError:
                logger.warning("Timeout %s (attempt %d/%d)", url, attempt + 1, _MAX_RETRIES)
            except aiohttp.ClientError as exc:
                logger.warning("Client error %s: %s", url, exc)
            if attempt < _MAX_RETRIES - 1:
                await asyncio.sleep(2 ** attempt)
        return None

    # ------------------------------------------------------------------
    # Deduplication
    # ------------------------------------------------------------------

    def _is_new(self, url: str) -> bool:
        h = _url_hash(url)
        if h in self._seen:
            return False
        self._seen.add(h)
        return True

    # ------------------------------------------------------------------
    # NewsAPI loop
    # ------------------------------------------------------------------

    async def _news_api_loop(self) -> None:
        # NOTE: NewsAPI free tier allows ~100 requests/day.
        # This loop runs 2 queries per cycle at 60-second intervals (~2880/day).
        # A paid plan is recommended for production use.
        while self._running:
            try:
                await self._poll_newsapi()
            except Exception:
                logger.exception("NewsAPI polling error.")
            await asyncio.sleep(_NEWS_POLL_SECONDS)

    async def _poll_newsapi(self) -> None:
        two_hours_ago = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        # Trim to RFC3339 without µs
        from_time = two_hours_ago[:19] + "Z"

        api_key = self._config.newsapi_key
        if not api_key:
            logger.debug("No NEWSAPI_KEY — skipping NewsAPI poll.")
            return

        params_base: dict[str, Any] = {
            "apiKey": api_key,
            "sortBy": "publishedAt",
            "language": "en",
            "from": from_time,
            "pageSize": 20,
        }

        # --- Macro / market-wide query ---
        await self._run_newsapi_query(
            query=_MACRO_QUERY,
            ticker_hint="",
            params_base=params_base,
        )

        # --- Ticker batch (20 tickers in one OR query) ---
        watchlist = self._config.watchlist
        await self._run_newsapi_query(
            query=_ticker_query(watchlist),
            ticker_hint="",   # per-article ticker assignment done downstream
            params_base=params_base,
        )

    async def _run_newsapi_query(
        self,
        query: str,
        ticker_hint: str,
        params_base: dict,
    ) -> None:
        params = {**params_base, "q": query}
        data = await self._fetch_json(_NEWSAPI_BASE, params=params)
        if not data or data.get("status") != "ok":
            logger.debug("NewsAPI non-ok response: %s", data)
            return

        articles: list[dict] = data.get("articles", [])
        published_count = 0
        for article in articles:
            url: str = article.get("url") or ""
            if not url or not self._is_new(url):
                continue

            # Identify which watchlist ticker is mentioned in the headline
            headline: str = article.get("title") or ""
            description: str = article.get("description") or ""
            ticker = ticker_hint or self._guess_ticker(headline + " " + description)

            await self._bus.publish(
                TOPIC_NEWS_RAW,
                {
                    "source": "newsapi",
                    "headline": headline,
                    "url": url,
                    "ticker": ticker,
                    "published_at": article.get("publishedAt") or _now_iso(),
                    "full_description": description,
                },
            )
            published_count += 1

        if published_count:
            logger.info("NewsAPI published %d new articles.", published_count)

    def _guess_ticker(self, text: str) -> str:
        """Return the first watchlist ticker found in text, or ''."""
        upper = text.upper()
        for ticker in self._config.watchlist:
            if ticker in upper:
                return ticker
        return ""

    # ------------------------------------------------------------------
    # SEC EDGAR loop
    # ------------------------------------------------------------------

    async def _edgar_loop(self) -> None:
        while self._running:
            try:
                await self._poll_edgar_rss()
                await self._poll_edgar_efts()
            except Exception:
                logger.exception("EDGAR polling error.")
            await asyncio.sleep(_EDGAR_POLL_SECONDS)

    # -- RSS (Atom) feed --------------------------------------------------

    async def _poll_edgar_rss(self) -> None:
        text = await self._fetch_text(_EDGAR_RSS_URL)
        if not text:
            return

        loop = asyncio.get_running_loop()
        feed = await loop.run_in_executor(None, feedparser.parse, text)

        published_count = 0
        for entry in feed.entries:
            url: str = entry.get("link") or entry.get("id") or ""
            if not url or not self._is_new(url):
                continue

            cik = self._extract_cik_from_url(url)
            ticker = self._cik_to_tick(cik) if cik else ""
            company = self._extract_company_from_title(entry.get("title", ""))
            summary = _strip_html(entry.get("summary", ""))[:1000]

            filed_at = entry.get("published") or _now_iso()

            await self._bus.publish(
                TOPIC_NEWS_RAW,
                {
                    "source": "sec_8k",
                    "headline": f"8-K Filing: {company}",
                    "url": url,
                    "ticker": ticker,
                    "filed_at": filed_at,
                    "full_description": summary,
                    "priority": "HIGH",
                },
            )
            published_count += 1

        if published_count:
            logger.info("EDGAR RSS published %d new 8-K filings.", published_count)

    # -- EFTS full-text search -------------------------------------------

    async def _poll_edgar_efts(self) -> None:
        today = _today_str()
        params = {
            "q": '"8-K"',
            "dateRange": "custom",
            "startdt": today,
            "enddt": today,
            "forms": "8-K",
        }
        data = await self._fetch_json(
            _EDGAR_EFTS_BASE,
            params=params,
            extra_headers={"User-Agent": _EDGAR_USER_AGENT},
        )
        if not data:
            return

        hits: list[dict] = (data.get("hits") or {}).get("hits", [])
        published_count = 0
        for hit in hits:
            source: dict = hit.get("_source") or {}
            file_url: str = source.get("file_url") or hit.get("_id") or ""
            if not file_url or not self._is_new(file_url):
                continue

            entity_name: str = source.get("entity_name") or source.get("display_names", [""])[0]
            cik: str = str(source.get("entity_id") or "")
            ticker = self._cik_to_tick(cik) if cik else self._guess_ticker(entity_name)
            period_of_report: str = source.get("period_of_report") or today

            await self._bus.publish(
                TOPIC_NEWS_RAW,
                {
                    "source": "sec_8k",
                    "headline": f"8-K Filing: {entity_name}",
                    "url": file_url,
                    "ticker": ticker,
                    "filed_at": period_of_report,
                    "full_description": source.get("file_description") or "",
                    "priority": "HIGH",
                },
            )
            published_count += 1

        if published_count:
            logger.info("EDGAR EFTS published %d new 8-K items.", published_count)

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_cik_from_url(url: str) -> str:
        """Extract CIK from EDGAR URLs like ...&CIK=0001234567&..."""
        match = re.search(r"CIK[=:](\d+)", url, re.IGNORECASE)
        return match.group(1) if match else ""

    @staticmethod
    def _extract_company_from_title(title: str) -> str:
        """
        EDGAR RSS titles are often 'Company Name (CIK 0001234567) (8-K)'.
        Strip the trailing parenthetical parts.
        """
        return re.sub(r"\s*\(.*?\)\s*", " ", title).strip() or title
