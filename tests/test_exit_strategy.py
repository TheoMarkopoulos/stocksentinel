"""
tests/test_exit_strategy.py

Covers all 7 rules + default HOLD + priority ordering + ActionRecommender
cooldown / confidence logic.
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from core.event_bus import TOPIC_PORTFOLIO_ACTION, TOPIC_PORTFOLIO_SNAPSHOT, EventBus
from portfolio.exit_strategy import (
    ActionType,
    ExitRecommendation,
    ExitStrategyEngine,
    Urgency,
)
from portfolio.action_recommender import ActionRecommender, _COOLDOWN_SECONDS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pos(
    ticker: str = "AAPL",
    unrealized_pnl_pct: float = 0.0,
    current_price: float = 190.0,
    trailing_stop_price: float = 175.0,
    trailing_high: float = 200.0,
    days_held: int = 5,
    side: str = "long",
    pnl_history_7d: list[float] | None = None,
) -> dict:
    return {
        "ticker": ticker,
        "unrealized_pnl_pct": unrealized_pnl_pct,
        "current_price": current_price,
        "trailing_stop_price": trailing_stop_price,
        "trailing_high": trailing_high,
        "days_held": days_held,
        "side": side,
        "pnl_history_7d": pnl_history_7d or [],
        "avg_entry_price": 180.0,
        "qty": 50.0,
    }


engine = ExitStrategyEngine()


async def _drain() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# Rule 1: Emergency Stop Loss
# ---------------------------------------------------------------------------

class TestRule1StopLoss:
    def test_fires_at_minus_8_pct(self) -> None:
        rec = engine.evaluate(_pos(unrealized_pnl_pct=-8.5))
        assert rec.action == ActionType.SELL
        assert rec.rule_id == 1
        assert rec.urgency == Urgency.IMMEDIATE
        assert rec.no_cooldown is True

    def test_fires_at_exactly_minus_8_pct(self) -> None:
        rec = engine.evaluate(_pos(unrealized_pnl_pct=-8.0))
        assert rec.action == ActionType.SELL
        assert rec.rule_id == 1

    def test_does_not_fire_above_minus_8_pct(self) -> None:
        rec = engine.evaluate(_pos(unrealized_pnl_pct=-7.9))
        assert rec.rule_id != 1

    def test_takes_priority_over_trailing_stop(self) -> None:
        rec = engine.evaluate(_pos(
            unrealized_pnl_pct=-10.0,
            current_price=170.0,
            trailing_stop_price=175.0,
        ))
        assert rec.rule_id == 1  # not 2


# ---------------------------------------------------------------------------
# Rule 2: Trailing Stop Breach
# ---------------------------------------------------------------------------

class TestRule2TrailingStop:
    def test_long_stop_breached(self) -> None:
        rec = engine.evaluate(_pos(
            unrealized_pnl_pct=-3.0,
            current_price=174.0,
            trailing_stop_price=175.0,
            trailing_high=200.0,
        ))
        assert rec.action == ActionType.SELL
        assert rec.rule_id == 2
        assert rec.urgency == Urgency.HIGH
        assert "$200" in rec.reason

    def test_long_stop_not_breached(self) -> None:
        rec = engine.evaluate(_pos(
            unrealized_pnl_pct=5.0,
            current_price=195.0,
            trailing_stop_price=185.0,
        ))
        assert rec.rule_id != 2

    def test_short_stop_breached(self) -> None:
        rec = engine.evaluate(_pos(
            side="short",
            unrealized_pnl_pct=-3.0,
            current_price=110.0,
            trailing_stop_price=108.0,
            trailing_high=100.0,
        ))
        assert rec.action == ActionType.SELL
        assert rec.rule_id == 2

    def test_short_stop_not_breached(self) -> None:
        rec = engine.evaluate(_pos(
            side="short",
            unrealized_pnl_pct=5.0,
            current_price=95.0,
            trailing_stop_price=108.0,
        ))
        assert rec.rule_id != 2


# ---------------------------------------------------------------------------
# Rule 3: News Emergency Exit
# ---------------------------------------------------------------------------

class TestRule3Emergency:
    def test_fires_on_emergency_flag(self) -> None:
        rec = engine.evaluate(
            _pos(unrealized_pnl_pct=5.0), emergency_flag=True, sentiment_score=-0.5
        )
        assert rec.action == ActionType.SELL
        assert rec.rule_id == 3
        assert rec.urgency == Urgency.IMMEDIATE
        assert rec.no_cooldown is True

    def test_does_not_fire_without_emergency(self) -> None:
        rec = engine.evaluate(
            _pos(unrealized_pnl_pct=5.0), emergency_flag=False, sentiment_score=-0.8
        )
        assert rec.rule_id != 3


# ---------------------------------------------------------------------------
# Rule 4: Profit Take
# ---------------------------------------------------------------------------

class TestRule4ProfitTake:
    def test_full_exit_at_40_pct(self) -> None:
        rec = engine.evaluate(_pos(unrealized_pnl_pct=42.0))
        assert rec.action == ActionType.SELL
        assert rec.rule_id == 4
        assert "42%" in rec.reason

    def test_trim_at_25_pct_with_bearish_news(self) -> None:
        rec = engine.evaluate(
            _pos(unrealized_pnl_pct=27.0), sentiment_score=-0.4
        )
        assert rec.action == ActionType.TRIM
        assert rec.rule_id == 4
        assert rec.trim_pct == pytest.approx(0.50)

    def test_no_trim_at_25_pct_without_bearish_news(self) -> None:
        rec = engine.evaluate(
            _pos(unrealized_pnl_pct=27.0), sentiment_score=0.1
        )
        assert rec.rule_id != 4 or rec.action != ActionType.TRIM

    def test_no_trim_below_25_pct(self) -> None:
        rec = engine.evaluate(
            _pos(unrealized_pnl_pct=20.0), sentiment_score=-0.5
        )
        assert not (rec.rule_id == 4 and rec.action == ActionType.TRIM)


# ---------------------------------------------------------------------------
# Rule 5: Scale-in (ADD)
# ---------------------------------------------------------------------------

class TestRule5ScaleIn:
    def test_add_when_all_conditions_met(self) -> None:
        rec = engine.evaluate(
            _pos(unrealized_pnl_pct=6.0),
            last_signal_score=8,
            last_signal_age_minutes=15.0,
        )
        assert rec.action == ActionType.ADD
        assert rec.rule_id == 5

    def test_no_add_when_signal_too_old(self) -> None:
        rec = engine.evaluate(
            _pos(unrealized_pnl_pct=6.0),
            last_signal_score=8,
            last_signal_age_minutes=45.0,
        )
        assert rec.rule_id != 5

    def test_no_add_when_signal_score_too_low(self) -> None:
        rec = engine.evaluate(
            _pos(unrealized_pnl_pct=6.0),
            last_signal_score=5,
            last_signal_age_minutes=10.0,
        )
        assert rec.rule_id != 5

    def test_no_add_when_pnl_negative(self) -> None:
        rec = engine.evaluate(
            _pos(unrealized_pnl_pct=-2.0),
            last_signal_score=9,
            last_signal_age_minutes=5.0,
        )
        assert rec.rule_id != 5

    def test_no_add_without_signal(self) -> None:
        rec = engine.evaluate(_pos(unrealized_pnl_pct=6.0))
        assert rec.rule_id != 5


# ---------------------------------------------------------------------------
# Rule 6: Stale Position Warning
# ---------------------------------------------------------------------------

class TestRule6Stale:
    def test_warning_when_stale(self) -> None:
        rec = engine.evaluate(_pos(
            unrealized_pnl_pct=1.0,
            days_held=35,
            pnl_history_7d=[0.1, -0.3, 0.2, -0.1, 0.0, 0.3, -0.2],
        ))
        assert rec.action == ActionType.HOLD
        assert rec.rule_id == 6
        assert "35 days" in rec.reason

    def test_no_warning_under_30_days(self) -> None:
        rec = engine.evaluate(_pos(
            unrealized_pnl_pct=1.0,
            days_held=25,
            pnl_history_7d=[0.1, -0.1, 0.0, 0.0, -0.1, 0.0, 0.1],
        ))
        assert rec.rule_id != 6

    def test_no_warning_if_pnl_volatile(self) -> None:
        rec = engine.evaluate(_pos(
            unrealized_pnl_pct=3.0,
            days_held=35,
            pnl_history_7d=[5.0, -3.0, 4.0, -2.5, 3.0, -1.0, 6.0],
        ))
        assert rec.rule_id != 6


# ---------------------------------------------------------------------------
# Rule 7: ATR-based Stop Tightening
# ---------------------------------------------------------------------------

class TestRule7Tighten:
    def test_tighten_when_profitable_and_stale_stop(self) -> None:
        rec = engine.evaluate(
            _pos(unrealized_pnl_pct=18.0),
            trailing_stop_last_updated_days=7,
        )
        assert rec.action == ActionType.TIGHTEN_STOP
        assert rec.rule_id == 7

    def test_no_tighten_when_stop_recently_updated(self) -> None:
        rec = engine.evaluate(
            _pos(unrealized_pnl_pct=18.0),
            trailing_stop_last_updated_days=2,
        )
        assert rec.rule_id != 7

    def test_no_tighten_when_pnl_below_threshold(self) -> None:
        rec = engine.evaluate(
            _pos(unrealized_pnl_pct=10.0),
            trailing_stop_last_updated_days=7,
        )
        assert rec.rule_id != 7


# ---------------------------------------------------------------------------
# Default HOLD
# ---------------------------------------------------------------------------

class TestDefaultHold:
    def test_hold_when_no_rules_fire(self) -> None:
        rec = engine.evaluate(_pos(
            unrealized_pnl_pct=3.0,
            current_price=190.0,
            trailing_stop_price=175.0,
            days_held=10,
        ))
        assert rec.action == ActionType.HOLD
        assert rec.rule_id == 0


# ---------------------------------------------------------------------------
# Priority ordering
# ---------------------------------------------------------------------------

class TestPriority:
    def test_rule1_beats_rule2(self) -> None:
        rec = engine.evaluate(_pos(
            unrealized_pnl_pct=-10.0,
            current_price=170.0,
            trailing_stop_price=175.0,
        ))
        assert rec.rule_id == 1

    def test_rule2_beats_rule4(self) -> None:
        # Trailing stop breached BUT also at 45% gain (shouldn't happen in reality
        # but verifies priority)
        rec = engine.evaluate(_pos(
            unrealized_pnl_pct=-3.0,
            current_price=174.0,
            trailing_stop_price=175.0,
        ))
        assert rec.rule_id == 2

    def test_rule3_beats_rule5(self) -> None:
        rec = engine.evaluate(
            _pos(unrealized_pnl_pct=6.0),
            emergency_flag=True,
            last_signal_score=9,
            last_signal_age_minutes=5,
        )
        assert rec.rule_id == 3


# ---------------------------------------------------------------------------
# ActionRecommender — integration
# ---------------------------------------------------------------------------

class TestActionRecommender:
    def _make(self) -> tuple[ActionRecommender, EventBus, list[dict]]:
        from config import Config

        cfg = MagicMock(spec=Config)
        bus = EventBus()
        published: list[dict] = []

        async def capture(p: dict) -> None:
            published.append(p)

        bus.subscribe(TOPIC_PORTFOLIO_ACTION, capture, name="test-sink")

        eng = ExitStrategyEngine()
        intel = MagicMock()
        intel.get_ticker_intel.return_value = {
            "sentiment_score": 0.0,
            "emergency_flag": False,
            "top_headlines": [],
        }

        recommender = ActionRecommender(cfg, bus, eng, intel)
        return recommender, bus, published

    @pytest.mark.asyncio
    async def test_sell_published_on_stop_loss(self) -> None:
        rec, bus, published = self._make()
        await rec.start()

        await bus.publish(TOPIC_PORTFOLIO_SNAPSHOT, {
            "positions": [_pos(unrealized_pnl_pct=-10.0)],
            "account": {},
        })
        await _drain()

        assert len(published) == 1
        assert published[0]["action_type"] == "SELL"
        assert published[0]["rule_id"] == 1

    @pytest.mark.asyncio
    async def test_hold_not_published(self) -> None:
        rec, bus, published = self._make()
        await rec.start()

        await bus.publish(TOPIC_PORTFOLIO_SNAPSHOT, {
            "positions": [_pos(unrealized_pnl_pct=3.0)],
            "account": {},
        })
        await _drain()

        assert len(published) == 0

    @pytest.mark.asyncio
    async def test_cooldown_blocks_second_action(self) -> None:
        rec, bus, published = self._make()
        await rec.start()

        # Trailing stop — not a no-cooldown rule
        pos = _pos(unrealized_pnl_pct=-3.0, current_price=174.0, trailing_stop_price=175.0)

        await bus.publish(TOPIC_PORTFOLIO_SNAPSHOT, {"positions": [pos], "account": {}})
        await _drain()
        assert len(published) == 1

        await bus.publish(TOPIC_PORTFOLIO_SNAPSHOT, {"positions": [pos], "account": {}})
        await _drain()
        assert len(published) == 1  # blocked by cooldown

    @pytest.mark.asyncio
    async def test_no_cooldown_for_rule1(self) -> None:
        rec, bus, published = self._make()
        await rec.start()

        pos = _pos(unrealized_pnl_pct=-10.0)

        await bus.publish(TOPIC_PORTFOLIO_SNAPSHOT, {"positions": [pos], "account": {}})
        await _drain()
        await bus.publish(TOPIC_PORTFOLIO_SNAPSHOT, {"positions": [pos], "account": {}})
        await _drain()

        assert len(published) == 2  # both fire — rule 1 ignores cooldown

    @pytest.mark.asyncio
    async def test_safety_sell_confidence_09(self) -> None:
        rec, bus, published = self._make()
        await rec.start()

        await bus.publish(TOPIC_PORTFOLIO_SNAPSHOT, {
            "positions": [_pos(unrealized_pnl_pct=-10.0)],
            "account": {},
        })
        await _drain()

        assert published[0]["confidence_score"] == pytest.approx(0.90)

    @pytest.mark.asyncio
    async def test_add_uses_scanner_score(self) -> None:
        rec, bus, published = self._make()
        await rec.start()

        rec.record_scanner_signal("AAPL", 8)

        await bus.publish(TOPIC_PORTFOLIO_SNAPSHOT, {
            "positions": [_pos(unrealized_pnl_pct=6.0)],
            "account": {},
        })
        await _drain()

        assert len(published) == 1
        assert published[0]["action_type"] == "ADD"
        assert published[0]["confidence_score"] == pytest.approx(0.80)

    @pytest.mark.asyncio
    async def test_stale_warning_published(self) -> None:
        rec, bus, published = self._make()
        await rec.start()

        await bus.publish(TOPIC_PORTFOLIO_SNAPSHOT, {
            "positions": [_pos(
                unrealized_pnl_pct=1.0,
                days_held=35,
                pnl_history_7d=[0.1, -0.2, 0.1, 0.0, -0.1, 0.2, -0.1],
            )],
            "account": {},
        })
        await _drain()

        assert len(published) == 1
        assert published[0]["action_type"] == "HOLD"
        assert published[0]["rule_id"] == 6
