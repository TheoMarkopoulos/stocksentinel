from __future__ import annotations

import asyncio
import inspect
import logging
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Callable

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Topic constants
# ---------------------------------------------------------------------------

TOPIC_TRADE = "TRADE"
TOPIC_QUOTE = "QUOTE"
TOPIC_NEWS_RAW = "NEWS_RAW"
TOPIC_NEWS_SIGNAL = "NEWS_SIGNAL"
TOPIC_EMERGENCY = "EMERGENCY"
TOPIC_MOMENTUM = "MOMENTUM_SIGNAL"
TOPIC_ANOMALY = "ANOMALY_SIGNAL"
TOPIC_ARBITRAGE = "ARBITRAGE_SIGNAL"
TOPIC_PORTFOLIO_ACTION = "PORTFOLIO_ACTION"
TOPIC_PORTFOLIO_SNAPSHOT = "PORTFOLIO_SNAPSHOT"
TOPIC_CALIBRATION = "CALIBRATION_SAMPLE"
TOPIC_ALERT = "ALERT"

_QUEUE_MAXSIZE = 1000
_RING_MAXLEN = 200


# ---------------------------------------------------------------------------
# Internal handler wrapper
# ---------------------------------------------------------------------------

class _HandlerEntry:
    """Wraps an async handler with its own queue and background worker task."""

    def __init__(self, name: str, handler: Callable, loop: asyncio.AbstractEventLoop) -> None:
        self.name = name
        self.handler = handler
        self.queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=_QUEUE_MAXSIZE)
        self._task: asyncio.Task | None = None

    def ensure_started(self) -> None:
        """Lazily start the worker task — must be called from within a running event loop."""
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._worker(), name=f"bus-worker:{self.name}")

    async def _worker(self) -> None:
        while True:
            payload = await self.queue.get()
            try:
                await self.handler(payload)
            except Exception:
                logger.exception("Handler %s raised an exception", self.name)
            finally:
                self.queue.task_done()

    async def enqueue(self, payload: dict) -> None:
        try:
            self.queue.put_nowait(payload)
        except asyncio.QueueFull:
            logger.warning(
                "Handler %s queue full (maxsize=%d) — dropping payload for topic %s",
                self.name,
                _QUEUE_MAXSIZE,
                payload.get("_topic", "?"),
            )


# ---------------------------------------------------------------------------
# EventBus
# ---------------------------------------------------------------------------

class EventBus:
    """
    Central async event bus.  Handlers run concurrently via per-handler queues
    so a slow consumer cannot block publishers or other consumers.
    """

    def __init__(self) -> None:
        # topic -> list of handler entries
        self._handlers: dict[str, list[_HandlerEntry]] = defaultdict(list)
        # topic -> ring buffer of recent payloads
        self._recent: dict[str, deque[dict]] = defaultdict(lambda: deque(maxlen=_RING_MAXLEN))
        # topic -> published count
        self._counts: dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def subscribe(self, topic: str, handler: Callable, name: str) -> None:
        """Register an async callable as a handler for *topic*."""
        if not inspect.iscoroutinefunction(handler):
            raise TypeError(f"Handler '{name}' must be an async function (coroutine function).")
        entry = _HandlerEntry(name=name, handler=handler, loop=None)  # type: ignore[arg-type]
        # Worker is started lazily on first publish so subscribe() is safe to
        # call outside a running event loop (e.g. during module initialisation).
        self._handlers[topic].append(entry)
        logger.debug("Subscribed handler '%s' to topic '%s'", name, topic)

    async def publish(self, topic: str, payload: dict) -> None:
        """Dispatch *payload* to all handlers registered for *topic*."""
        stamped = {**payload, "_topic": topic, "_ts": datetime.now(timezone.utc).isoformat()}
        self._recent[topic].append(stamped)
        self._counts[topic] += 1

        ticker = payload.get("ticker", payload.get("symbol", ""))
        logger.info(
            "publish topic=%s ticker=%s ts=%s",
            topic,
            ticker or "-",
            stamped["_ts"],
        )

        for entry in self._handlers[topic]:
            entry.ensure_started()
            asyncio.create_task(entry.enqueue(stamped), name=f"enqueue:{topic}:{entry.name}")

    async def publish_emergency(self, payload: dict) -> None:
        """
        Bypass score filters and route directly to TOPIC_ALERT.
        Sets is_emergency=True and also fans out on TOPIC_EMERGENCY so
        any dedicated emergency listeners fire as well.
        """
        hot = {**payload, "is_emergency": True}
        await self.publish(TOPIC_EMERGENCY, hot)
        await self.publish(TOPIC_ALERT, hot)

    def get_recent(self, topic: str, n: int = 20) -> list[dict]:
        """Return the last *n* payloads published to *topic*."""
        buf = self._recent[topic]
        return list(buf)[-n:]

    def stats(self) -> dict[str, dict]:
        """Return per-topic publish counts and registered handler counts."""
        all_topics = set(self._handlers) | set(self._counts)
        return {
            t: {
                "published": self._counts.get(t, 0),
                "handlers": len(self._handlers.get(t, [])),
            }
            for t in sorted(all_topics)
        }
