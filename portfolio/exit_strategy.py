"""
portfolio/exit_strategy.py — Rule-based exit/position-management engine.

Evaluates a PositionState against 7 priority-ordered rules and returns
an ExitRecommendation.  Rules are checked in order; the first that fires
produces the recommendation (except Rule 5 ADD and Rule 6/7 which are
checked only if no SELL/TRIM has already fired).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ActionType(str, Enum):
    SELL = "SELL"
    TRIM = "TRIM"
    ADD = "ADD"
    HOLD = "HOLD"
    TIGHTEN_STOP = "TIGHTEN_STOP"


class Urgency(str, Enum):
    IMMEDIATE = "IMMEDIATE"
    HIGH = "HIGH"
    NORMAL = "NORMAL"
    LOW = "LOW"


@dataclass(frozen=True)
class ExitRecommendation:
    action: ActionType
    reason: str
    urgency: Urgency
    rule_id: int             # 1–7
    trim_pct: float = 0.0   # fraction of position to trim (Rule 4)
    no_cooldown: bool = False


# ---- thresholds (module-level so tests can reference them) -----------------

STOP_LOSS_PCT = -0.08          # Rule 1
PROFIT_FULL_EXIT_PCT = 0.40    # Rule 4a
PROFIT_TRIM_PCT = 0.25         # Rule 4b
TRIM_FRACTION = 0.50           # trim half
ADD_MIN_PNL = 0.05             # Rule 5
ADD_MIN_SCORE = 7
STALE_DAYS = 30                # Rule 6
STALE_PNL_RANGE = 0.02         # ±2 %
TIGHTEN_PNL_THRESHOLD = 0.15   # Rule 7
TIGHTEN_STALE_DAYS = 5         # trailing stop not updated in N days


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class ExitStrategyEngine:
    """
    Pure evaluation engine — takes a position snapshot + context and
    returns an ExitRecommendation.  Has no side-effects and no I/O.
    """

    def evaluate(
        self,
        pos: Any,
        *,
        emergency_flag: bool = False,
        sentiment_score: float = 0.0,
        last_signal_score: int | None = None,
        last_signal_age_minutes: float | None = None,
        trailing_stop_last_updated_days: int = 0,
    ) -> ExitRecommendation:
        """
        Parameters
        ----------
        pos:
            PositionState (or dict-like) with fields: ticker,
            unrealized_pnl_pct (as fraction -0.08 = -8 %),
            current_price, trailing_stop_price, trailing_high,
            days_held, side.
        emergency_flag:
            True if intel_aggregator reports an emergency.
        sentiment_score:
            Rolling sentiment from intel_aggregator [-1, +1].
        last_signal_score:
            Score (1-10) of the most recent scanner signal for this ticker.
        last_signal_age_minutes:
            Minutes since the most recent scanner signal.
        trailing_stop_last_updated_days:
            Calendar days since the trailing stop was last raised.
        """
        pnl_pct = _pnl(pos)
        price = _float_attr(pos, "current_price")
        stop_price = _float_attr(pos, "trailing_stop_price")
        trailing_high = _float_attr(pos, "trailing_high")
        days_held = _int_attr(pos, "days_held")
        side = _str_attr(pos, "side")

        # ---- Rule 1: Emergency stop loss (no cooldown, no filter) ----
        if pnl_pct <= STOP_LOSS_PCT:
            return ExitRecommendation(
                action=ActionType.SELL,
                reason=f"Stop loss triggered at {pnl_pct:+.1%}",
                urgency=Urgency.IMMEDIATE,
                rule_id=1,
                no_cooldown=True,
            )

        # ---- Rule 2: Trailing stop breach ----
        if side == "long" and price <= stop_price and stop_price > 0:
            return ExitRecommendation(
                action=ActionType.SELL,
                reason=f"Trailing stop breached. High was ${trailing_high:,.2f}",
                urgency=Urgency.HIGH,
                rule_id=2,
            )
        if side == "short" and price >= stop_price and stop_price > 0:
            return ExitRecommendation(
                action=ActionType.SELL,
                reason=f"Trailing stop breached (short). Low was ${trailing_high:,.2f}",
                urgency=Urgency.HIGH,
                rule_id=2,
            )

        # ---- Rule 3: News-driven emergency exit ----
        if emergency_flag:
            direction_conflicts = (
                (side == "long" and sentiment_score < -0.2)
                or (side == "short" and sentiment_score > 0.2)
                or True  # emergency always conflicts — user must review
            )
            if direction_conflicts:
                return ExitRecommendation(
                    action=ActionType.SELL,
                    reason="Emergency news event. Review immediately.",
                    urgency=Urgency.IMMEDIATE,
                    rule_id=3,
                    no_cooldown=True,
                )

        # ---- Rule 4: Profit take ----
        if pnl_pct >= PROFIT_FULL_EXIT_PCT:
            return ExitRecommendation(
                action=ActionType.SELL,
                reason=f"{pnl_pct:.0%} gain target reached",
                urgency=Urgency.NORMAL,
                rule_id=4,
            )
        if pnl_pct >= PROFIT_TRIM_PCT and sentiment_score < -0.3:
            return ExitRecommendation(
                action=ActionType.TRIM,
                reason=f"{pnl_pct:.0%} gain + bearish news developing",
                urgency=Urgency.NORMAL,
                rule_id=4,
                trim_pct=TRIM_FRACTION,
            )

        # ---- Rule 5: Scale-in (ADD) ----
        if (
            pnl_pct > ADD_MIN_PNL
            and last_signal_score is not None
            and last_signal_score >= ADD_MIN_SCORE
            and last_signal_age_minutes is not None
            and last_signal_age_minutes <= 30.0
        ):
            return ExitRecommendation(
                action=ActionType.ADD,
                reason="Position working + new signal",
                urgency=Urgency.NORMAL,
                rule_id=5,
            )

        # ---- Rule 6: Stale position warning ----
        if days_held > STALE_DAYS:
            pnl_hist = _list_attr(pos, "pnl_history_7d")
            if pnl_hist and all(abs(v) <= STALE_PNL_RANGE * 100 for v in pnl_hist):
                return ExitRecommendation(
                    action=ActionType.HOLD,
                    reason=f"Position held {days_held} days with no movement",
                    urgency=Urgency.LOW,
                    rule_id=6,
                )

        # ---- Rule 7: ATR-based stop tightening ----
        if (
            pnl_pct > TIGHTEN_PNL_THRESHOLD
            and trailing_stop_last_updated_days > TIGHTEN_STALE_DAYS
        ):
            return ExitRecommendation(
                action=ActionType.TIGHTEN_STOP,
                reason="Tightening stop to protect gains",
                urgency=Urgency.NORMAL,
                rule_id=7,
            )

        # ---- Default: HOLD ----
        return ExitRecommendation(
            action=ActionType.HOLD,
            reason="No action rules triggered",
            urgency=Urgency.LOW,
            rule_id=0,
        )


# ---------------------------------------------------------------------------
# Attribute accessors (work with both PositionState dataclass and dicts)
# ---------------------------------------------------------------------------

def _pnl(pos: Any) -> float:
    """Convert unrealized_pnl_pct to a fraction.  PositionTracker stores
    values as percentages (e.g. 5.0 = 5%), so we always divide by 100."""
    v = getattr(pos, "unrealized_pnl_pct", None)
    if v is None and isinstance(pos, dict):
        v = pos.get("unrealized_pnl_pct", 0)
    return float(v or 0) / 100.0


def _float_attr(pos: Any, key: str) -> float:
    v = getattr(pos, key, None)
    if v is None and isinstance(pos, dict):
        v = pos.get(key, 0)
    return float(v or 0)


def _int_attr(pos: Any, key: str) -> int:
    v = getattr(pos, key, None)
    if v is None and isinstance(pos, dict):
        v = pos.get(key, 0)
    return int(v or 0)


def _str_attr(pos: Any, key: str) -> str:
    v = getattr(pos, key, None)
    if v is None and isinstance(pos, dict):
        v = pos.get(key, "")
    return str(v or "").lower()


def _list_attr(pos: Any, key: str) -> list:
    v = getattr(pos, key, None)
    if v is None and isinstance(pos, dict):
        v = pos.get(key, [])
    return list(v or [])
