from __future__ import annotations

import asyncio
import pytest

from core.event_bus import (
    TOPIC_ALERT,
    TOPIC_EMERGENCY,
    TOPIC_MOMENTUM,
    TOPIC_NEWS_SIGNAL,
    TOPIC_TRADE,
    EventBus,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_bus() -> EventBus:
    return EventBus()


async def _drain() -> None:
    """Yield control a few times so queued tasks complete."""
    for _ in range(5):
        await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# subscribe
# ---------------------------------------------------------------------------

class TestSubscribe:
    def test_subscribe_registers_handler(self) -> None:
        bus = make_bus()

        async def handler(payload: dict) -> None: ...

        bus.subscribe(TOPIC_TRADE, handler, name="h1")
        assert len(bus._handlers[TOPIC_TRADE]) == 1
        assert bus._handlers[TOPIC_TRADE][0].name == "h1"

    def test_subscribe_rejects_sync_handler(self) -> None:
        bus = make_bus()

        def sync_handler(payload: dict) -> None: ...

        with pytest.raises(TypeError, match="async"):
            bus.subscribe(TOPIC_TRADE, sync_handler, name="sync")

    def test_subscribe_multiple_handlers_same_topic(self) -> None:
        bus = make_bus()

        async def h1(p: dict) -> None: ...
        async def h2(p: dict) -> None: ...

        bus.subscribe(TOPIC_TRADE, h1, name="h1")
        bus.subscribe(TOPIC_TRADE, h2, name="h2")
        assert len(bus._handlers[TOPIC_TRADE]) == 2


# ---------------------------------------------------------------------------
# publish
# ---------------------------------------------------------------------------

class TestPublish:
    @pytest.mark.asyncio
    async def test_publish_calls_handler(self) -> None:
        bus = make_bus()
        received: list[dict] = []

        async def handler(payload: dict) -> None:
            received.append(payload)

        bus.subscribe(TOPIC_TRADE, handler, name="recv")
        await bus.publish(TOPIC_TRADE, {"ticker": "AAPL", "price": 200.0})
        await _drain()

        assert len(received) == 1
        assert received[0]["ticker"] == "AAPL"

    @pytest.mark.asyncio
    async def test_publish_stamps_topic_and_ts(self) -> None:
        bus = make_bus()
        received: list[dict] = []

        async def handler(payload: dict) -> None:
            received.append(payload)

        bus.subscribe(TOPIC_NEWS_SIGNAL, handler, name="stamp-check")
        await bus.publish(TOPIC_NEWS_SIGNAL, {"ticker": "MSFT"})
        await _drain()

        assert received[0]["_topic"] == TOPIC_NEWS_SIGNAL
        assert "_ts" in received[0]

    @pytest.mark.asyncio
    async def test_publish_no_handlers_does_not_raise(self) -> None:
        bus = make_bus()
        await bus.publish(TOPIC_MOMENTUM, {"ticker": "SPY"})

    @pytest.mark.asyncio
    async def test_publish_increments_count(self) -> None:
        bus = make_bus()
        await bus.publish(TOPIC_TRADE, {"ticker": "V"})
        await bus.publish(TOPIC_TRADE, {"ticker": "V"})
        assert bus._counts[TOPIC_TRADE] == 2


# ---------------------------------------------------------------------------
# Multiple handlers
# ---------------------------------------------------------------------------

class TestMultipleHandlers:
    @pytest.mark.asyncio
    async def test_all_handlers_receive_payload(self) -> None:
        bus = make_bus()
        log_a: list[dict] = []
        log_b: list[dict] = []

        async def ha(p: dict) -> None:
            log_a.append(p)

        async def hb(p: dict) -> None:
            log_b.append(p)

        bus.subscribe(TOPIC_TRADE, ha, name="a")
        bus.subscribe(TOPIC_TRADE, hb, name="b")
        await bus.publish(TOPIC_TRADE, {"ticker": "NVDA"})
        await _drain()

        assert len(log_a) == 1
        assert len(log_b) == 1
        assert log_a[0]["ticker"] == log_b[0]["ticker"] == "NVDA"

    @pytest.mark.asyncio
    async def test_failing_handler_does_not_block_others(self) -> None:
        bus = make_bus()
        log: list[dict] = []

        async def bad(p: dict) -> None:
            raise RuntimeError("boom")

        async def good(p: dict) -> None:
            log.append(p)

        bus.subscribe(TOPIC_TRADE, bad, name="bad")
        bus.subscribe(TOPIC_TRADE, good, name="good")
        await bus.publish(TOPIC_TRADE, {"ticker": "AMD"})
        await _drain()

        assert len(log) == 1


# ---------------------------------------------------------------------------
# Emergency publish
# ---------------------------------------------------------------------------

class TestEmergencyPublish:
    @pytest.mark.asyncio
    async def test_emergency_sets_flag(self) -> None:
        bus = make_bus()
        received: list[dict] = []

        async def handler(p: dict) -> None:
            received.append(p)

        bus.subscribe(TOPIC_ALERT, handler, name="alert-sink")
        await bus.publish_emergency({"ticker": "TSLA", "reason": "halt"})
        await _drain()

        assert any(p.get("is_emergency") is True for p in received)

    @pytest.mark.asyncio
    async def test_emergency_publishes_to_both_topics(self) -> None:
        bus = make_bus()
        emergency_log: list[dict] = []
        alert_log: list[dict] = []

        async def on_emergency(p: dict) -> None:
            emergency_log.append(p)

        async def on_alert(p: dict) -> None:
            alert_log.append(p)

        bus.subscribe(TOPIC_EMERGENCY, on_emergency, name="em-sink")
        bus.subscribe(TOPIC_ALERT, on_alert, name="al-sink")

        await bus.publish_emergency({"ticker": "SPY"})
        await _drain()

        assert len(emergency_log) == 1
        assert len(alert_log) == 1

    @pytest.mark.asyncio
    async def test_emergency_does_not_require_existing_handlers(self) -> None:
        bus = make_bus()
        await bus.publish_emergency({"ticker": "QQQ"})


# ---------------------------------------------------------------------------
# get_recent
# ---------------------------------------------------------------------------

class TestGetRecent:
    @pytest.mark.asyncio
    async def test_returns_last_n(self) -> None:
        bus = make_bus()
        for i in range(10):
            await bus.publish(TOPIC_TRADE, {"ticker": "AAPL", "i": i})

        recent = bus.get_recent(TOPIC_TRADE, n=3)
        assert len(recent) == 3
        assert recent[-1]["i"] == 9

    @pytest.mark.asyncio
    async def test_empty_topic_returns_empty_list(self) -> None:
        bus = make_bus()
        assert bus.get_recent(TOPIC_MOMENTUM, n=5) == []

    @pytest.mark.asyncio
    async def test_ring_buffer_cap(self) -> None:
        bus = make_bus()
        for i in range(250):
            await bus.publish(TOPIC_TRADE, {"i": i})

        recent = bus.get_recent(TOPIC_TRADE, n=200)
        assert len(recent) == 200
        assert recent[0]["i"] == 50  # first 50 were evicted


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------

class TestStats:
    @pytest.mark.asyncio
    async def test_stats_counts_publishes_and_handlers(self) -> None:
        bus = make_bus()

        async def h(p: dict) -> None: ...

        bus.subscribe(TOPIC_TRADE, h, name="h1")
        bus.subscribe(TOPIC_TRADE, h, name="h2")
        await bus.publish(TOPIC_TRADE, {"ticker": "GS"})
        await bus.publish(TOPIC_TRADE, {"ticker": "JPM"})

        s = bus.stats()
        assert s[TOPIC_TRADE]["published"] == 2
        assert s[TOPIC_TRADE]["handlers"] == 2

    def test_stats_empty_bus(self) -> None:
        bus = make_bus()
        assert bus.stats() == {}

    @pytest.mark.asyncio
    async def test_stats_topic_with_no_handlers(self) -> None:
        bus = make_bus()
        await bus.publish(TOPIC_ANOMALY := "ANOMALY_SIGNAL", {"ticker": "BAC"})

        s = bus.stats()
        assert s[TOPIC_ANOMALY]["published"] == 1
        assert s[TOPIC_ANOMALY]["handlers"] == 0
