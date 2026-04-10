"""
portfolio/action_recommender.py — Portfolio action recommender.

Subscribes to TOPIC_PORTFOLIO_SNAPSHOT.  For every position in each
snapshot, runs the ExitStrategyEngine and publishes actionable
recommendations to TOPIC_PORTFOLIO_ACTION.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from config import Config
from core.event_bus import TOPIC_PORTFOLIO_ACTION, TOPIC_PORTFOLIO_SNAPSHOT, EventBus
from portfolio.exit_strategy import ActionType, ExitRecommendation, ExitStrategyEngine

if TYPE_CHECKING:
    from intelligence.intel_aggregator import IntelAggregator

logger = logging.getLogger(__name__)

_COOLDOWN_SECONDS = 60 * 60   # 60-minute cooldown per (ticker, action_type)
_NO_COOLDOWN_RULES = {1, 3}   # emergency stop loss + news emergency

_SAFETY_ACTIONS = {ActionType.SELL}
_SAFETY_RULES = {1, 2, 3}

_CONFIDENCE_MAP: dict[int, float] = {
    1: 0.90,   # Rule 1 — emergency stop
    2: 0.90,   # Rule 2 — trailing stop
    3: 0.90,   # Rule 3 — news emergency
    4: 0.75,   # Rule 4 — profit take
    5: 0.0,    # Rule 5 — ADD (uses scanner score directly)
    6: 0.55,   # Rule 6 — stale warning
    7: 0.65,   # Rule 7 — tighten stop
}


# ---------------------------------------------------------------------------
# ActionRecommender
# ---------------------------------------------------------------------------

class ActionRecommender:
    """
    Evaluates every open position against the exit strategy on each
    portfolio snapshot and publishes recommendations to the bus.
    """

    def __init__(
        self,
        config: Config,
        bus: EventBus,
        engine: ExitStrategyEngine,
        intel: "IntelAggregator",
    ) -> None:
        self._config = config
        self._bus = bus
        self._engine = engine
        self._intel = intel

        # (ticker, action_type) → monotonic time of last recommendation
        self._cooldowns: dict[tuple[str, str], float] = {}

        # ticker → most recent scanner signal (score, monotonic time)
        self._recent_signals: dict[str, tuple[int, float]] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._bus.subscribe(
            TOPIC_PORTFOLIO_SNAPSHOT, self._on_snapshot, name="ActionRecommender"
        )
        logger.info("ActionRecommender subscribed to PORTFOLIO_SNAPSHOT.")

    def record_scanner_signal(self, ticker: str, score: int) -> None:
        """
        Called by the alert manager (or wired via bus) when a scanner signal
        fires so the recommender can check Rule 5 freshness.
        """
        self._recent_signals[ticker] = (score, asyncio.get_event_loop().time())

    # ------------------------------------------------------------------
    # Handler
    # ------------------------------------------------------------------

    async def _on_snapshot(self, payload: dict) -> None:
        positions: list[dict] = payload.get("positions") or []
        now = asyncio.get_event_loop().time()

        for pos in positions:
            ticker: str = pos.get("ticker") or ""
            if not ticker:
                continue

            try:
                await self._evaluate_position(pos, ticker, now)
            except Exception:
                logger.exception("ActionRecommender: error evaluating %s.", ticker)

    async def _evaluate_position(
        self, pos: dict, ticker: str, now: float
    ) -> None:
        # Gather intel context
        intel = self._intel.get_ticker_intel(ticker)
        emergency_flag: bool = intel.get("emergency_flag", False)
        sentiment_score: float = float(intel.get("sentiment_score", 0))

        # Recent scanner signal context (Rule 5)
        last_score: int | None = None
        last_age_min: float | None = None
        if ticker in self._recent_signals:
            score_val, signal_time = self._recent_signals[ticker]
            last_score = score_val
            last_age_min = (now - signal_time) / 60.0

        rec = self._engine.evaluate(
            pos,
            emergency_flag=emergency_flag,
            sentiment_score=sentiment_score,
            last_signal_score=last_score,
            last_signal_age_minutes=last_age_min,
        )

        # HOLD with no rule = no action
        if rec.action == ActionType.HOLD and rec.rule_id == 0:
            return

        # Cooldown check (safety rules bypass)
        if not rec.no_cooldown and rec.rule_id not in _NO_COOLDOWN_RULES:
            cooldown_key = (ticker, rec.action.value)
            last_time = self._cooldowns.get(cooldown_key, 0.0)
            if now - last_time < _COOLDOWN_SECONDS:
                logger.debug(
                    "Cooldown active for %s/%s — skipping.", ticker, rec.action.value
                )
                return
            self._cooldowns[cooldown_key] = now

        confidence_score = self._resolve_confidence(rec, last_score)

        await self._bus.publish(
            TOPIC_PORTFOLIO_ACTION,
            {
                "ticker": ticker,
                "action_type": rec.action.value,
                "reason": rec.reason,
                "confidence_score": confidence_score,
                "price": float(pos.get("current_price") or 0),
                "pnl_pct": float(pos.get("unrealized_pnl_pct") or 0),
                "urgency": rec.urgency.value,
                "rule_id": rec.rule_id,
                "trim_pct": rec.trim_pct,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )
        logger.info(
            "Action [R%d] %s %s | conf=%.2f reason='%s'",
            rec.rule_id, rec.action.value, ticker, confidence_score, rec.reason,
        )

    @staticmethod
    def _resolve_confidence(
        rec: ExitRecommendation, last_signal_score: int | None
    ) -> float:
        """
        Map a recommendation to a confidence score (0.0–1.0).
        Safety-critical rules get a fixed high score.
        ADD (Rule 5) passes through the scanner signal score directly.
        """
        if rec.rule_id == 5 and last_signal_score is not None:
            return last_signal_score / 10.0
        return _CONFIDENCE_MAP.get(rec.rule_id, 0.50)
