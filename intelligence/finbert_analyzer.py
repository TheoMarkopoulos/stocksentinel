"""
intelligence/finbert_analyzer.py — Headline sentiment analyser.

FinBERT mode (config.use_finbert=True):
  Loads ProsusAI/finbert via transformers.  Queues items and processes
  in batches of 8 (max wait 5 s) to amortise GPU/CPU inference cost.

Keyword fallback (config.use_finbert=False, or if FinBERT fails to load):
  Simple positive/negative word-count score — no ML required.

Publishes classified articles to TOPIC_NEWS_SIGNAL (or emergency channel).
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from config import Config
from core.event_bus import TOPIC_NEWS_RAW, TOPIC_NEWS_SIGNAL, EventBus

logger = logging.getLogger(__name__)

_BATCH_SIZE = 8
_BATCH_TIMEOUT_SECONDS = 5.0
_NET_SENTIMENT_DIRECTION_THRESHOLD = 0.5
_PUBLISH_NET_THRESHOLD = 0.3
_PUBLISH_CONF_THRESHOLD = 0.75
_MAX_DESCRIPTION_CHARS = 200

# ---------------------------------------------------------------------------
# Keyword lists (keyword fallback mode)
# ---------------------------------------------------------------------------

_POSITIVE_WORDS: list[str] = [
    "surge", "beat", "record", "rally", "upgrade",
    "buy", "bullish", "growth", "profit", "deal",
]
_NEGATIVE_WORDS: list[str] = [
    "crash", "miss", "downgrade", "sell", "bearish",
    "loss", "recession", "default", "tariff", "war",
]

# Sources/conditions that bypass the confidence threshold
_ALWAYS_PUBLISH_SOURCES = {"trump_tracker", "trump_tracker_rss"}


# ---------------------------------------------------------------------------
# Keyword fallback scorer (pure)
# ---------------------------------------------------------------------------

def keyword_scores(text: str) -> dict[str, float]:
    """
    Return {"positive": f, "negative": f, "neutral": f} summing to 1.0
    using simple word-presence counting.
    """
    lower = f" {text.lower()} "
    pos = sum(1 for w in _POSITIVE_WORDS if f" {w} " in lower)
    neg = sum(1 for w in _NEGATIVE_WORDS if f" {w} " in lower)
    total = pos + neg

    if total == 0:
        return {"positive": 0.05, "negative": 0.05, "neutral": 0.90}

    score = (pos - neg) / total           # in [-1, +1]
    pos_score = max(0.0, score)
    neg_score = max(0.0, -score)
    neutral = 1.0 - abs(score)
    return {"positive": pos_score, "negative": neg_score, "neutral": neutral}


# ---------------------------------------------------------------------------
# FinBERTAnalyzer
# ---------------------------------------------------------------------------

class FinBERTAnalyzer:
    """
    Sentiment classifier for news headlines.

    Always initialises with keyword fallback active.  If config.use_finbert
    is True, a background task loads ProsusAI/finbert; once loaded the
    keyword fallback is replaced.  If FinBERT loading fails, the keyword
    fallback remains active permanently.
    """

    def __init__(self, config: Config, bus: EventBus) -> None:
        self._config = config
        self._bus = bus
        self._pipe: Any = None           # transformers Pipeline, once loaded
        self._finbert_ready = False
        self._batch_queue: asyncio.Queue[dict] | None = None
        self._running = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._running = True
        self._bus.subscribe(TOPIC_NEWS_RAW, self._on_news_raw, name="FinBERTAnalyzer")

        if self._config.use_finbert:
            self._batch_queue = asyncio.Queue()
            asyncio.create_task(self._batch_worker(), name="finbert-batch-worker")
            asyncio.create_task(self._load_finbert(), name="finbert-loader")
            logger.info("FinBERTAnalyzer: FinBERT loading in background (keyword fallback active).")
        else:
            logger.info("FinBERTAnalyzer: keyword fallback mode active (USE_FINBERT=false).")

    async def stop(self) -> None:
        self._running = False

    # ------------------------------------------------------------------
    # FinBERT loader (runs as a background task)
    # ------------------------------------------------------------------

    async def _load_finbert(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            self._pipe = await loop.run_in_executor(None, self._init_pipeline)
            self._finbert_ready = True
            logger.info("FinBERT loaded and ready.")
        except Exception:
            logger.exception(
                "FinBERT failed to load — keyword fallback will be used permanently."
            )

    @staticmethod
    def _init_pipeline() -> Any:
        """Blocking; called from executor thread."""
        import torch
        from transformers import pipeline as hf_pipeline  # noqa: PLC0415

        device = 0 if torch.cuda.is_available() else -1
        pipe = hf_pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            top_k=None,           # return scores for all 3 labels
            truncation=True,
            max_length=512,
            device=device,
        )
        logger.info("FinBERT pipeline ready (device=%s).", "cuda" if device == 0 else "cpu")
        return pipe

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------

    async def _on_news_raw(self, payload: dict) -> None:
        if self._config.use_finbert and self._batch_queue is not None:
            await self._batch_queue.put(payload)
        else:
            await self._process_item(payload, self._keyword_scores_for(payload))

    # ------------------------------------------------------------------
    # Batch worker (FinBERT path)
    # ------------------------------------------------------------------

    async def _batch_worker(self) -> None:
        while self._running:
            # Block until at least one item is available
            try:
                first = await self._batch_queue.get()  # type: ignore[union-attr]
            except asyncio.CancelledError:
                return

            batch = [first]
            deadline = asyncio.get_event_loop().time() + _BATCH_TIMEOUT_SECONDS

            while len(batch) < _BATCH_SIZE:
                remaining = deadline - asyncio.get_event_loop().time()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(
                        self._batch_queue.get(), timeout=remaining  # type: ignore[union-attr]
                    )
                    batch.append(item)
                except asyncio.TimeoutError:
                    break

            await self._run_batch(batch)

    async def _run_batch(self, items: list[dict]) -> None:
        if self._finbert_ready and self._pipe is not None:
            texts = [_build_text(p) for p in items]
            loop = asyncio.get_running_loop()
            try:
                raw_results = await loop.run_in_executor(
                    None, lambda: self._pipe(texts)
                )
            except Exception:
                logger.exception("FinBERT batch inference failed — falling back to keywords.")
                raw_results = None

            if raw_results is not None:
                for item, label_list in zip(items, raw_results):
                    scores = _parse_finbert_output(label_list)
                    await self._process_item(item, scores)
                return

        # Fallback for this batch (FinBERT not yet ready or errored)
        for item in items:
            await self._process_item(item, self._keyword_scores_for(item))

    # ------------------------------------------------------------------
    # Scoring helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _keyword_scores_for(payload: dict) -> dict[str, float]:
        return keyword_scores(_build_text(payload))

    # ------------------------------------------------------------------
    # Classify and publish
    # ------------------------------------------------------------------

    async def _process_item(
        self, payload: dict, scores: dict[str, float]
    ) -> None:
        pos = scores.get("positive", 0.0)
        neg = scores.get("negative", 0.0)
        net = pos - neg

        if net > _NET_SENTIMENT_DIRECTION_THRESHOLD:
            sentiment = "POSITIVE"
        elif net < -_NET_SENTIMENT_DIRECTION_THRESHOLD:
            sentiment = "NEGATIVE"
        else:
            sentiment = "NEUTRAL"

        source: str = payload.get("source") or ""
        priority: str = payload.get("priority") or ""
        is_emergency: bool = bool(payload.get("is_emergency", False))
        max_conf = max(pos, neg)

        # Decide whether to publish
        threshold_met = abs(net) > _PUBLISH_NET_THRESHOLD and max_conf > _PUBLISH_CONF_THRESHOLD
        always_publish = (
            source in _ALWAYS_PUBLISH_SOURCES
            or (source == "sec_8k" and priority == "HIGH")
            or is_emergency
        )

        if not threshold_met and not always_publish:
            return

        signal: dict[str, Any] = {
            "ticker": payload.get("ticker") or "",
            "headline": payload.get("headline") or "",
            "source": source,
            "sentiment": sentiment,
            "positive_score": round(pos, 4),
            "negative_score": round(neg, 4),
            "net_sentiment": round(net, 4),
            "is_emergency": is_emergency,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if is_emergency:
            signal["is_emergency"] = True
            await self._bus.publish_emergency(signal)
            logger.warning(
                "FinBERT EMERGENCY routed: '%s'", (payload.get("headline") or "")[:80]
            )
        else:
            await self._bus.publish(TOPIC_NEWS_SIGNAL, signal)
            logger.debug(
                "NEWS_SIGNAL [%s] net=%.3f src=%s", sentiment, net, source
            )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _build_text(payload: dict) -> str:
    headline: str = payload.get("headline") or ""
    description: str = (payload.get("full_description") or "")[:_MAX_DESCRIPTION_CHARS]
    return f"{headline} {description}".strip()


def _parse_finbert_output(label_list: list[dict]) -> dict[str, float]:
    """
    Convert transformers pipeline output to a uniform scores dict.
    Handles both top_k=None format (list of dicts) and any nested format.
    """
    # Flatten single-item list-of-list artefacts
    if label_list and isinstance(label_list[0], list):
        label_list = label_list[0]

    scores: dict[str, float] = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
    for item in label_list:
        label = str(item.get("label", "")).lower()
        score = float(item.get("score", 0.0))
        if label in scores:
            scores[label] = score
    return scores
