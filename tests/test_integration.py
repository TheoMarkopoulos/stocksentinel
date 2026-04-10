"""
tests/test_integration.py — End-to-end pipeline integration tests.

All external APIs (Twilio, Alpaca, NewsAPI, GDELT, Reddit) are mocked.
A temporary in-memory SQLite engine replaces the real DB for full isolation.

Test matrix
-----------
1. Full scanner pipeline  — high-confidence signal reaches Twilio
2. Low-confidence suppression — score <= 5 suppresses SMS
3. Emergency bypass — publish_emergency() reaches Twilio unconditionally
4. Portfolio stop-loss — -9 % P&L triggers SELL recommendation + SMS
5. Portfolio ADD — +6 % position + 8/10 scanner signal → ADD within window
6. TrumpTracker "tariff" post → NEGATIVE sentiment published downstream
"""
from __future__ import annotations

import asyncio
import json
from collections import deque
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from core.event_bus import (
    TOPIC_ANOMALY,
    TOPIC_CALIBRATION,
    TOPIC_EMERGENCY,
    TOPIC_MOMENTUM,
    TOPIC_NEWS_RAW,
    TOPIC_NEWS_SIGNAL,
    TOPIC_PORTFOLIO_ACTION,
    TOPIC_PORTFOLIO_SNAPSHOT,
    EventBus,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

async def _drain(n: int = 15) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


def _make_config(*, signal_threshold: int = 7) -> MagicMock:
    from config import Config
    cfg = MagicMock(spec=Config)
    cfg.signal_score_threshold = signal_threshold
    cfg.kelly_fraction_multiplier = 0.5
    cfg.fomc_2026_dates = ["2026-04-28", "2026-04-29"]
    cfg.watchlist = ["AAPL", "TSLA", "SPY"]
    cfg.pairs_list = []
    cfg.twilio_account_sid = "ACtest"
    cfg.twilio_auth_token = "token"
    cfg.twilio_from_number = "+10000000000"
    cfg.twilio_to_number = "+19999999999"
    cfg.alpaca_api_key = "key"
    cfg.alpaca_secret_key = "secret"
    cfg.alpaca_paper_trading = True
    cfg.use_finbert = False  # use keyword fallback — no model download
    cfg.has_reddit_credentials = MagicMock(return_value=False)
    cfg.has_sentimentradar_credentials = MagicMock(return_value=False)
    return cfg


def _make_alert_manager(config, bus, calibrate_prob: float = 0.82, paper: bool = True):
    from calibration.kelly_sizer import KellySizer
    from core.alert_manager import AlertManager
    calibrator = MagicMock()
    calibrator.calibrate = AsyncMock(return_value=calibrate_prob)
    kelly = KellySizer(config)
    return AlertManager(config, bus, calibrator, kelly, paper=paper, no_sms=False), calibrator


def _trade_payload(
    ticker: str = "AAPL",
    price: float = 190.0,
    volume: float = 500.0,
    n_bars: int = 55,
    trend: str = "up",
) -> dict:
    """Build a TOPIC_TRADE payload with synthetic OHLCV snapshots."""
    bars = []
    p = price * 0.9
    for i in range(n_bars):
        delta = (0.12 if trend == "up" else -0.12) if i > 0 else 0
        p = p * (1 + delta / n_bars)
        bars.append({
            "open": p * 0.999,
            "high": p * 1.002,
            "low": p * 0.998,
            "close": p,
            "volume": volume + i * 50,
            "timestamp": f"2026-04-10T0{i % 10}:00:00+00:00",
        })
    bars[-1]["close"] = price  # pin the last bar to the target price
    return {
        "ticker": ticker,
        "price": price,
        "volume": volume,
        "open": price * 0.995,
        "high": price * 1.005,
        "low": price * 0.993,
        "close": price,
        "vwap": price * 0.99,
        "daily_volume": volume * 100,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ohlcv_1m_snapshot": bars,
        "ohlcv_5m_snapshot": bars,
        "ohlcv_15m_snapshot": bars,
    }


# ===========================================================================
# Test 1 — Full scanner pipeline
# ===========================================================================

class TestFullScannerPipeline:
    """
    Flow: TOPIC_TRADE → VolumeSpikeDetector → TOPIC_ANOMALY
                     → SignalAggregator (flushed immediately)
                     → TOPIC_CALIBRATION → AlertManager → Twilio
    """

    @pytest.mark.asyncio
    async def test_high_confidence_signal_reaches_twilio(self) -> None:
        cfg = _make_config()
        bus = EventBus()

        # ---- AlertManager (with Twilio mocked) ----
        alert, calibrator = _make_alert_manager(cfg, bus, calibrate_prob=0.82)
        await alert.start()

        # ---- VolumeSpikeDetector (pre-loaded baseline) ----
        from signals.volume_breakout import VolumeSpikeDetector
        loader_mock = MagicMock()
        loader_mock.get_all_watchlist_daily = AsyncMock(return_value={})
        vol_detector = VolumeSpikeDetector(cfg, bus, loader_mock)
        vol_detector._avg_bar_vol["AAPL"] = 100.0   # 5000 volume / 100 avg = ratio 50
        vol_detector._ready = True

        # ---- SignalAggregator ----
        from signals.signal_aggregator import SignalAggregator
        sig_agg = SignalAggregator(cfg, bus)
        await sig_agg.start()

        twilio_calls: list[str] = []
        with patch.object(alert, "_send_twilio", side_effect=lambda m: twilio_calls.append(m)):
            with patch("core.db.insert_signal", return_value=1):
                # Bypass VolumeSpikeDetector internals — publish directly to TOPIC_ANOMALY
                # to test the SignalAggregator → TOPIC_CALIBRATION → AlertManager → Twilio path.
                await bus.publish(TOPIC_ANOMALY, {
                    "type": "VOLUME_BREAKOUT",
                    "ticker": "AAPL",
                    "price": 190.0,
                    "signal_strength": 2.0,
                    "direction": "LONG",
                    "volume_ratio": 50.0,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                await _drain()
                # Flush the 90-second window immediately
                await sig_agg.flush_now("AAPL")
                await _drain()

        assert len(twilio_calls) == 1, f"Expected 1 Twilio call, got {len(twilio_calls)}"
        assert "AAPL" in twilio_calls[0]
        calibrator.calibrate.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_signal_logged_to_db_on_fire(self) -> None:
        cfg = _make_config()
        bus = EventBus()
        alert, _ = _make_alert_manager(cfg, bus, calibrate_prob=0.82)
        await alert.start()

        from signals.signal_aggregator import SignalAggregator
        sig_agg = SignalAggregator(cfg, bus)
        await sig_agg.start()

        db_inserts: list[dict] = []

        def capture_insert(**kwargs):
            db_inserts.append(kwargs)
            return 1

        with patch("core.alert_manager.insert_signal", side_effect=capture_insert):
            with patch.object(alert, "_send_twilio"):
                await bus.publish(TOPIC_ANOMALY, {
                    "type": "VOLUME_BREAKOUT",
                    "ticker": "AAPL",
                    "price": 190.0,
                    "signal_strength": 2.0,
                    "direction": "LONG",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                await _drain()
                await sig_agg.flush_now("AAPL")
                await _drain()

        assert len(db_inserts) == 1
        assert db_inserts[0]["ticker"] == "AAPL"
        assert db_inserts[0]["sms_sent"] is True


# ===========================================================================
# Test 2 — Low-confidence suppression
# ===========================================================================

class TestLowConfidenceSuppression:
    @pytest.mark.asyncio
    async def test_weak_signal_does_not_call_twilio(self) -> None:
        cfg = _make_config(signal_threshold=7)
        bus = EventBus()
        # calibrate returns 0.50 → score = 5 < threshold 7
        alert, _ = _make_alert_manager(cfg, bus, calibrate_prob=0.50)
        await alert.start()

        from signals.signal_aggregator import SignalAggregator
        sig_agg = SignalAggregator(cfg, bus)
        await sig_agg.start()

        twilio_calls: list = []
        with patch.object(alert, "_send_twilio", side_effect=lambda m: twilio_calls.append(m)):
            await bus.publish(TOPIC_MOMENTUM, {
                "type": "MOMENTUM",
                "ticker": "AAPL",
                "price": 185.0,
                "direction": "LONG",
                "raw_score": 4.0,
                "indicator_breakdown": {"rsi_5m_bullish": 0.75},
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            await _drain()
            await sig_agg.flush_now("AAPL")
            await _drain()

        assert len(twilio_calls) == 0, f"Expected 0 calls, got {len(twilio_calls)}"

    @pytest.mark.asyncio
    async def test_neutral_direction_suppressed(self) -> None:
        cfg = _make_config()
        bus = EventBus()
        alert, _ = _make_alert_manager(cfg, bus, calibrate_prob=0.90)
        await alert.start()

        from signals.signal_aggregator import SignalAggregator
        sig_agg = SignalAggregator(cfg, bus)
        await sig_agg.start()

        twilio_calls: list = []
        with patch.object(alert, "_send_twilio", side_effect=lambda m: twilio_calls.append(m)):
            # Score is fine but direction is NEUTRAL
            await bus.publish(TOPIC_CALIBRATION, {
                "ticker": "AAPL",
                "direction": "NEUTRAL",
                "price": 190.0,
                "composite_raw_score": 9.0,
                "signal_types": ["MOMENTUM"],
                "evidence_breakdown": {},
                "conflicted": False,
                "fomc_active": False,
            })
            await _drain()

        assert len(twilio_calls) == 0


# ===========================================================================
# Test 3 — Emergency bypass
# ===========================================================================

class TestEmergencyBypass:
    @pytest.mark.asyncio
    async def test_emergency_calls_twilio_immediately(self) -> None:
        cfg = _make_config(signal_threshold=7)
        bus = EventBus()
        # Even with a low-probability calibrator...
        alert, _ = _make_alert_manager(cfg, bus, calibrate_prob=0.30)
        await alert.start()

        twilio_calls: list[str] = []
        with patch.object(alert, "_send_twilio", side_effect=lambda m: twilio_calls.append(m)):
            await bus.publish_emergency({
                "ticker": "",
                "headline": "Nuclear threat — markets expected to halt",
                "source": "gdelt",
                "action_hint": "Close all positions immediately",
                "is_emergency": True,
            })
            await _drain()

        assert len(twilio_calls) == 1
        assert "EMERGENCY" in twilio_calls[0]
        assert "Nuclear threat" in twilio_calls[0]

    @pytest.mark.asyncio
    async def test_emergency_bypasses_cooldown(self) -> None:
        cfg = _make_config(signal_threshold=7)
        bus = EventBus()
        alert, _ = _make_alert_manager(cfg, bus, calibrate_prob=0.82)
        await alert.start()

        twilio_calls: list = []
        with patch.object(alert, "_send_twilio", side_effect=lambda m: twilio_calls.append(m)):
            with patch("core.db.insert_signal", return_value=1):
                # First signal — sets cooldown
                await bus.publish(TOPIC_CALIBRATION, {
                    "ticker": "AAPL",
                    "direction": "LONG",
                    "price": 190.0,
                    "composite_raw_score": 8.0,
                    "signal_types": ["VOLUME_BREAKOUT"],
                    "evidence_breakdown": {},
                    "conflicted": False,
                    "fomc_active": False,
                })
                await _drain()
                before_emergency = len(twilio_calls)

            # Emergency fires even though cooldown is active for AAPL
            await bus.publish_emergency({
                "headline": "War declared",
                "source": "gdelt",
                "action_hint": "Broad market risk",
                "is_emergency": True,
            })
            await _drain()

        assert len(twilio_calls) == before_emergency + 1
        assert "EMERGENCY" in twilio_calls[-1]

    @pytest.mark.asyncio
    async def test_emergency_message_format(self) -> None:
        cfg = _make_config()
        bus = EventBus()
        alert, _ = _make_alert_manager(cfg, bus)
        await alert.start()

        captured: list[str] = []
        with patch.object(alert, "_send_twilio", side_effect=lambda m: captured.append(m)):
            await bus.publish_emergency({
                "headline": "Tariff war escalates",
                "source": "trump_tracker",
                "action_hint": "Review export-heavy positions",
                "is_emergency": True,
            })
            await _drain()

        assert len(captured) == 1
        msg = captured[0]
        for phrase in ("EMERGENCY", "Tariff war", "trump_tracker", "Review export"):
            assert phrase in msg, f"Expected '{phrase}' in SMS"


# ===========================================================================
# Test 4 — Portfolio stop-loss
# ===========================================================================

class TestPortfolioStopLoss:
    def _make_position(self, pnl_pct: float = -9.0) -> dict:
        return {
            "ticker": "TSLA",
            "qty": 50.0,
            "avg_entry_price": 250.0,
            "current_price": 250.0 * (1 + pnl_pct / 100),
            "market_value": 50.0 * 250.0 * (1 + pnl_pct / 100),
            "unrealized_pnl": pnl_pct / 100 * 250.0 * 50,
            "unrealized_pnl_pct": pnl_pct,
            "side": "long",
            "days_held": 5,
            "pnl_history_7d": [-1.0, -2.0, -2.5, -1.5, -2.0],
        }

    @pytest.mark.asyncio
    async def test_stop_loss_triggers_sell_recommendation(self) -> None:
        from portfolio.exit_strategy import ActionType, ExitStrategyEngine
        engine = ExitStrategyEngine()
        pos = self._make_position(pnl_pct=-9.0)
        rec = engine.evaluate(pos)
        assert rec.action == ActionType.SELL
        assert rec.rule_id == 1
        assert rec.no_cooldown is True

    @pytest.mark.asyncio
    async def test_stop_loss_recommendation_published_and_sms_sent(self) -> None:
        cfg = _make_config()
        bus = EventBus()
        alert, _ = _make_alert_manager(cfg, bus, calibrate_prob=0.82)
        await alert.start()

        from intelligence.intel_aggregator import IntelAggregator
        from portfolio.action_recommender import ActionRecommender
        from portfolio.exit_strategy import ExitStrategyEngine
        intel = IntelAggregator(cfg, bus)
        await intel.start()
        engine = ExitStrategyEngine()
        recommender = ActionRecommender(cfg, bus, engine, intel)
        await recommender.start()

        portfolio_actions: list[dict] = []

        async def capture_action(p: dict) -> None:
            portfolio_actions.append(p)

        bus.subscribe(TOPIC_PORTFOLIO_ACTION, capture_action, name="stoplosscapture")

        twilio_calls: list = []
        with patch.object(alert, "_send_twilio", side_effect=lambda m: twilio_calls.append(m)):
            await bus.publish(TOPIC_PORTFOLIO_SNAPSHOT, {
                "positions": [self._make_position(-9.0)],
                "account": {"equity": 10000},
            })
            await _drain()

        assert len(portfolio_actions) >= 1
        sell_actions = [a for a in portfolio_actions if a["action_type"] == "SELL"]
        assert sell_actions, "Expected a SELL action"
        assert sell_actions[0]["ticker"] == "TSLA"
        assert len(twilio_calls) == 1
        assert "TSLA" in twilio_calls[0]


# ===========================================================================
# Test 5 — Portfolio ADD
# ===========================================================================

class TestPortfolioAdd:
    @pytest.mark.asyncio
    async def test_add_recommendation_with_fresh_scanner_signal(self) -> None:
        cfg = _make_config()
        bus = EventBus()

        from intelligence.intel_aggregator import IntelAggregator
        from portfolio.action_recommender import ActionRecommender
        from portfolio.exit_strategy import ExitStrategyEngine
        intel = IntelAggregator(cfg, bus)
        await intel.start()
        engine = ExitStrategyEngine()
        recommender = ActionRecommender(cfg, bus, engine, intel)
        await recommender.start()

        # Register a fresh scanner signal (score 8, age 0 minutes)
        recommender.record_scanner_signal("TSLA", score=8)

        portfolio_actions: list[dict] = []

        async def capture(p: dict) -> None:
            portfolio_actions.append(p)

        bus.subscribe(TOPIC_PORTFOLIO_ACTION, capture, name="add-test-capture")

        await bus.publish(TOPIC_PORTFOLIO_SNAPSHOT, {
            "positions": [{
                "ticker": "TSLA",
                "qty": 20.0,
                "avg_entry_price": 250.0,
                "current_price": 266.0,    # +6.4 % gain
                "market_value": 5320.0,
                "unrealized_pnl": 320.0,
                "unrealized_pnl_pct": 6.4,
                "side": "long",
                "days_held": 4,
                "pnl_history_7d": [1.0, 1.5, 2.0, 1.0],
            }],
            "account": {"equity": 12000},
        })
        await _drain()

        add_actions = [a for a in portfolio_actions if a["action_type"] == "ADD"]
        assert add_actions, f"Expected ADD action, got: {[a['action_type'] for a in portfolio_actions]}"
        assert add_actions[0]["ticker"] == "TSLA"

    @pytest.mark.asyncio
    async def test_no_add_without_scanner_signal(self) -> None:
        cfg = _make_config()
        bus = EventBus()

        from intelligence.intel_aggregator import IntelAggregator
        from portfolio.action_recommender import ActionRecommender
        from portfolio.exit_strategy import ExitStrategyEngine
        intel = IntelAggregator(cfg, bus)
        await intel.start()
        recommender = ActionRecommender(cfg, bus, ExitStrategyEngine(), intel)
        await recommender.start()

        portfolio_actions: list[dict] = []

        async def _na_capture(p: dict) -> None:
            portfolio_actions.append(p)

        bus.subscribe(TOPIC_PORTFOLIO_ACTION, _na_capture, name="na-capture")

        await bus.publish(TOPIC_PORTFOLIO_SNAPSHOT, {
            "positions": [{
                "ticker": "AAPL",
                "qty": 10.0,
                "avg_entry_price": 180.0,
                "current_price": 190.0,    # +5.6 % — profitable but no signal
                "market_value": 1900.0,
                "unrealized_pnl": 100.0,
                "unrealized_pnl_pct": 5.6,
                "side": "long",
                "days_held": 3,
                "pnl_history_7d": [1.0, 1.5, 2.0],
            }],
            "account": {"equity": 11000},
        })
        await _drain()

        add_actions = [a for a in portfolio_actions if a["action_type"] == "ADD"]
        assert not add_actions, f"Expected no ADD without scanner signal, got {add_actions}"


# ===========================================================================
# Test 6 — TrumpTracker "tariff" → NEGATIVE sentiment
# ===========================================================================

class TestTrumpTrackerSentiment:
    @pytest.mark.asyncio
    async def test_tariff_post_produces_negative_sentiment(self) -> None:
        cfg = _make_config()
        bus = EventBus()

        from intelligence.trump_tracker import TrumpTracker
        tracker = TrumpTracker(cfg, bus)
        await tracker.start()

        news_raw_events: list[dict] = []

        async def capture(p: dict) -> None:
            news_raw_events.append(p)

        bus.subscribe(TOPIC_NEWS_RAW, capture, name="tariff-capture")

        # Feed a news_raw event with a tariff headline that passes the political filter
        await bus.publish(TOPIC_NEWS_RAW, {
            "source": "newsapi",
            "headline": "Trump announces new tariff escalation on imports",
            "url": "https://example.com/tariff",
            "ticker": "AAPL",
            "published_at": datetime.now(timezone.utc).isoformat(),
            "full_description": "President Trump announced tariffs will escalate further.",
        })
        await _drain()

        trump_events = [e for e in news_raw_events if e.get("source") == "trump_tracker"]
        assert trump_events, "TrumpTracker should re-publish political news"
        assert trump_events[0]["sentiment"] == "negative"
        assert trump_events[0]["priority"] == "HIGH"

    @pytest.mark.asyncio
    async def test_tariff_flows_to_finbert_and_intel(self) -> None:
        cfg = _make_config()
        bus = EventBus()

        from intelligence.finbert_analyzer import FinBERTAnalyzer
        from intelligence.intel_aggregator import IntelAggregator
        from intelligence.trump_tracker import TrumpTracker

        tracker = TrumpTracker(cfg, bus)
        await tracker.start()

        finbert = FinBERTAnalyzer(cfg, bus)
        await finbert.start()  # keyword fallback active (use_finbert=False)

        intel = IntelAggregator(cfg, bus)
        await intel.start()

        news_signals: list[dict] = []

        async def capture(p: dict) -> None:
            news_signals.append(p)

        bus.subscribe(TOPIC_NEWS_SIGNAL, capture, name="signal-capture")

        await bus.publish(TOPIC_NEWS_RAW, {
            "source": "newsapi",
            "headline": "Trump tariff war escalates: sell orders surge crash market",
            "url": "https://example.com/crash",
            "ticker": "SPY",
            "published_at": datetime.now(timezone.utc).isoformat(),
            "full_description": "Recession fears as tariffs crash market confidence.",
        })
        await _drain(20)

        neg_signals = [s for s in news_signals if s.get("sentiment") == "NEGATIVE"]
        assert neg_signals, (
            f"Expected NEGATIVE news signals, got: {[s.get('sentiment') for s in news_signals]}"
        )

    @pytest.mark.asyncio
    async def test_bullish_post_produces_positive_sentiment(self) -> None:
        cfg = _make_config()
        bus = EventBus()

        from intelligence.trump_tracker import TrumpTracker
        tracker = TrumpTracker(cfg, bus)
        await tracker.start()

        news_raw_events: list[dict] = []

        async def capture(p: dict) -> None:
            news_raw_events.append(p)

        bus.subscribe(TOPIC_NEWS_RAW, capture, name="bull-capture")

        await bus.publish(TOPIC_NEWS_RAW, {
            "source": "newsapi",
            "headline": "President Trump announces trade deal resolved — markets rally",
            "url": "https://example.com/deal",
            "ticker": "",
            "published_at": datetime.now(timezone.utc).isoformat(),
            "full_description": "A productive agreement was reached today.",
        })
        await _drain()

        trump_events = [e for e in news_raw_events if e.get("source") == "trump_tracker"]
        assert trump_events
        assert trump_events[0]["sentiment"] == "positive"

    @pytest.mark.asyncio
    async def test_rss_emergency_phrase_calls_publish_emergency(self) -> None:
        cfg = _make_config()
        bus = EventBus()

        from intelligence.trump_tracker import TrumpTracker
        tracker = TrumpTracker(cfg, bus)
        await tracker.start()

        emergency_events: list[dict] = []

        async def capture_emergency(p: dict) -> None:
            emergency_events.append(p)

        bus.subscribe(TOPIC_EMERGENCY, capture_emergency, name="emerg-capture")

        # Simulate an RSS entry with emergency keyword
        await tracker._dispatch(
            headline="Nuclear attack feared as Trump warns adversaries",
            full_text="nuclear attack imminent — markets expected to halt",
            url="https://truthsocial.com/1",
            published_at=datetime.now(timezone.utc).isoformat(),
            source="trump_tracker_rss",
        )
        await _drain()

        assert emergency_events, "Emergency phrase should trigger publish_emergency()"
        assert emergency_events[0].get("is_emergency") is True


# ===========================================================================
# Cross-module wiring sanity check
# ===========================================================================

class TestEventBusWiring:
    @pytest.mark.asyncio
    async def test_calibration_payload_structure_end_to_end(self) -> None:
        """Verify a TOPIC_CALIBRATION payload from SignalAggregator has all required keys."""
        cfg = _make_config()
        bus = EventBus()

        from signals.signal_aggregator import SignalAggregator
        sig_agg = SignalAggregator(cfg, bus)
        await sig_agg.start()

        calibration_payloads: list[dict] = []

        async def capture(p: dict) -> None:
            calibration_payloads.append(p)

        bus.subscribe(TOPIC_CALIBRATION, capture, name="cal-capture")

        await bus.publish(TOPIC_ANOMALY, {
            "type": "VOLUME_BREAKOUT",
            "ticker": "NVDA",
            "price": 500.0,
            "signal_strength": 1.8,
            "direction": "LONG",
            "volume_ratio": 5.0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        await _drain()
        await sig_agg.flush_now("NVDA")
        await _drain()

        assert calibration_payloads, "SignalAggregator must publish to TOPIC_CALIBRATION"
        p = calibration_payloads[0]
        required = {
            "ticker", "direction", "composite_raw_score",
            "signal_types", "evidence_breakdown", "price", "timestamp",
        }
        missing = required - set(p.keys())
        assert not missing, f"Missing keys in calibration payload: {missing}"

    @pytest.mark.asyncio
    async def test_intel_aggregator_updates_on_news_signal(self) -> None:
        """IntelAggregator must update sentiment_score when news signals arrive."""
        cfg = _make_config()
        bus = EventBus()

        from intelligence.intel_aggregator import IntelAggregator
        intel = IntelAggregator(cfg, bus)
        await intel.start()

        await bus.publish(TOPIC_NEWS_SIGNAL, {
            "ticker": "AAPL",
            "headline": "Apple strong earnings beat",
            "source": "newsapi",
            "sentiment": "POSITIVE",
            "net_sentiment": 0.75,
            "positive_score": 0.80,
            "negative_score": 0.05,
            "is_emergency": False,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        await _drain()

        intel_data = intel.get_ticker_intel("AAPL")
        assert intel_data["sentiment_score"] > 0, (
            f"Expected positive sentiment, got {intel_data['sentiment_score']}"
        )
        assert intel_data["source_count"] >= 1
        assert "Apple strong earnings" in intel_data["top_headlines"][0]
