"""
signals/signal_aggregator.py — Composite signal merger.

Collects signals for the same ticker within a 90-second window, merges
them into a single evidence bundle with a composite raw score, and
publishes to TOPIC_CALIBRATION for downstream calibration.

The aggregator does NOT make the final go/no-go decision — the
calibration layer does.  This module only produces the evidence bundle.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timezone
from typing import Any

from config import Config
from core.event_bus import (
    TOPIC_ANOMALY,
    TOPIC_ARBITRAGE,
    TOPIC_CALIBRATION,
    TOPIC_MOMENTUM,
    TOPIC_NEWS_SIGNAL,
    EventBus,
)

logger = logging.getLogger(__name__)

_WINDOW_SECONDS = 90.0
_CONFLICT_PENALTY = 0.60          # keep 60 % of score (40 % penalty)
_FOMC_MULTIPLIER = 1.2
_NEWS_POS_SCORE = 1.5
_NEWS_NEG_SCORE = -1.5
_EMERGENCY_SCORE_ABS = 3.0
_NEWS_CONFIDENCE_FLOOR = 0.85


# ---------------------------------------------------------------------------
# Scoring helpers (pure, module-level)
# ---------------------------------------------------------------------------

def score_signal(sig: dict) -> tuple[float, str]:
    """
    Return (score_contribution, direction) for a single signal dict.
    """
    sig_type: str = sig.get("type", "")

    if sig_type == "VOLUME_BREAKOUT":
        strength = float(sig.get("signal_strength", 0))
        direction = sig.get("direction", "LONG")
        raw = strength * 1.5
        return (raw if direction == "LONG" else -raw), direction

    if sig_type == "ML_ANOMALY":
        consensus = float(sig.get("consensus_strength", 0))
        n_methods = len(sig.get("methods_triggered", []))
        direction = sig.get("direction", "LONG")
        raw = consensus * 1.0 * (n_methods / 3.0)
        return (raw if direction == "LONG" else -raw), direction

    if sig_type == "MOMENTUM":
        raw_score = float(sig.get("raw_score", 0))
        direction = sig.get("direction", "LONG")
        raw = raw_score * 0.25
        return (raw if direction == "LONG" else -raw), direction

    if sig_type == "PAIRS_ARBITRAGE":
        strength = float(sig.get("strength", 0))
        direction = sig.get("direction", "LONG_A_SHORT_B")
        # Pairs direction maps to LONG if the signal buys ticker A
        mapped = "LONG" if "LONG_A" in direction else "SHORT"
        if direction == "CLOSE":
            return 0.0, "CLOSE"
        return (strength if mapped == "LONG" else -strength), mapped

    if sig_type == "NEWS_SIGNAL":
        is_emergency = sig.get("is_emergency", False)
        sentiment = sig.get("sentiment", "neutral").lower()
        confidence = float(sig.get("confidence", 0))

        if is_emergency:
            if sentiment == "positive":
                return _EMERGENCY_SCORE_ABS, "LONG"
            return -_EMERGENCY_SCORE_ABS, "SHORT"

        if confidence < _NEWS_CONFIDENCE_FLOOR:
            return 0.0, "NEUTRAL"
        if sentiment == "positive":
            return _NEWS_POS_SCORE, "LONG"
        if sentiment == "negative":
            return _NEWS_NEG_SCORE, "SHORT"
        return 0.0, "NEUTRAL"

    logger.debug("Unknown signal type '%s' — ignoring.", sig_type)
    return 0.0, "NEUTRAL"


def resolve_direction(
    scored: list[tuple[float, str]],
) -> tuple[str, bool]:
    """
    Return (direction, is_conflicted).
    Majority vote among non-NEUTRAL / non-CLOSE entries.
    """
    long_count = sum(1 for _, d in scored if d == "LONG")
    short_count = sum(1 for _, d in scored if d == "SHORT")

    if long_count == 0 and short_count == 0:
        return "NEUTRAL", False

    conflicted = long_count > 0 and short_count > 0

    if long_count >= short_count:
        return "LONG", conflicted
    return "SHORT", conflicted


def is_fomc_window(today: date, fomc_dates: list[str]) -> bool:
    """True when *today* is an FOMC date or within ±1 calendar day."""
    for d_str in fomc_dates:
        fomc = date.fromisoformat(d_str)
        if abs((today - fomc).days) <= 1:
            return True
    return False


def build_composite(
    signals: list[dict],
    fomc_active: bool,
) -> dict[str, Any]:
    """
    Merge a list of raw signal dicts into a composite evidence bundle.
    Returns a dict ready for TOPIC_CALIBRATION publication (minus price/ts,
    which the caller adds).
    """
    scored: list[tuple[float, str]] = [score_signal(s) for s in signals]
    direction, conflicted = resolve_direction(scored)

    raw_total = sum(sc for sc, _ in scored)
    if conflicted:
        raw_total *= _CONFLICT_PENALTY

    if fomc_active:
        raw_total *= _FOMC_MULTIPLIER

    breakdown: dict[str, float] = {}
    for sig, (sc, _) in zip(signals, scored):
        label = sig.get("type", "UNKNOWN")
        # Disambiguate duplicate signal types within the window
        key = label
        suffix = 1
        while key in breakdown:
            suffix += 1
            key = f"{label}_{suffix}"
        breakdown[key] = round(sc, 4)

    if conflicted:
        breakdown["CONFLICT_PENALTY"] = round(1.0 - _CONFLICT_PENALTY, 4)
    if fomc_active:
        breakdown["FOMC_MULTIPLIER"] = _FOMC_MULTIPLIER

    signal_types = list({s.get("type", "UNKNOWN") for s in signals})

    return {
        "direction": direction,
        "composite_raw_score": round(raw_total, 4),
        "signal_types": sorted(signal_types),
        "evidence_breakdown": breakdown,
        "conflicted": conflicted,
        "fomc_active": fomc_active,
    }


# ---------------------------------------------------------------------------
# SignalAggregator
# ---------------------------------------------------------------------------

class SignalAggregator:
    """
    Collects signals per ticker within a rolling 90-second window,
    merges them, and publishes the composite bundle to TOPIC_CALIBRATION.
    """

    def __init__(self, config: Config, bus: EventBus) -> None:
        self._config = config
        self._bus = bus
        # ticker -> list of (arrival_time, signal_dict)
        self._windows: dict[str, list[tuple[float, dict]]] = {}
        # ticker -> pending flush task
        self._flush_tasks: dict[str, asyncio.Task] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        for topic in (TOPIC_ANOMALY, TOPIC_MOMENTUM, TOPIC_ARBITRAGE, TOPIC_NEWS_SIGNAL):
            self._bus.subscribe(topic, self._on_signal, name=f"SigAgg:{topic}")
        logger.info("SignalAggregator subscribed to 4 signal topics.")

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------

    async def _on_signal(self, payload: dict) -> None:
        # Resolve ticker: pairs signals use ticker_a or ticker_long
        ticker = (
            payload.get("ticker")
            or payload.get("ticker_a")
            or payload.get("ticker_long")
            or ""
        )
        if not ticker:
            return

        now = asyncio.get_event_loop().time()

        if ticker not in self._windows:
            self._windows[ticker] = []

        self._windows[ticker].append((now, payload))
        self._prune_window(ticker, now)

        # Schedule a flush at end of window if not already pending
        if ticker not in self._flush_tasks or self._flush_tasks[ticker].done():
            self._flush_tasks[ticker] = asyncio.create_task(
                self._delayed_flush(ticker), name=f"flush:{ticker}"
            )

    def _prune_window(self, ticker: str, now: float) -> None:
        cutoff = now - _WINDOW_SECONDS
        self._windows[ticker] = [
            (t, s) for t, s in self._windows[ticker] if t >= cutoff
        ]

    # ------------------------------------------------------------------
    # Flush
    # ------------------------------------------------------------------

    async def _delayed_flush(self, ticker: str) -> None:
        """Wait for the window to close, then emit the composite."""
        await asyncio.sleep(_WINDOW_SECONDS)
        await self.flush_now(ticker)

    async def flush_now(self, ticker: str) -> None:
        """
        Merge all signals in the current window for *ticker* and publish.
        Public so tests can trigger immediately without waiting 90 seconds.
        """
        entries = self._windows.pop(ticker, [])
        if not entries:
            return

        signals = [s for _, s in entries]

        fomc_active = is_fomc_window(
            date.today(), self._config.fomc_2026_dates
        )

        composite = build_composite(signals, fomc_active)

        # Best-effort price: use the most recent signal's price field
        price = 0.0
        for sig in reversed(signals):
            if "price" in sig:
                price = float(sig["price"])
                break

        await self._bus.publish(
            TOPIC_CALIBRATION,
            {
                "ticker": ticker,
                "price": price,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **composite,
            },
        )
        logger.info(
            "COMPOSITE %s %s | score=%.3f types=%s conflicted=%s fomc=%s",
            composite["direction"],
            ticker,
            composite["composite_raw_score"],
            composite["signal_types"],
            composite["conflicted"],
            composite["fomc_active"],
        )
