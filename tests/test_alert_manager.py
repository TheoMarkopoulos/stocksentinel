"""
tests/test_alert_manager.py

Covers:
  - format_scanner_sms / format_portfolio_sms / format_emergency_sms
  - AlertManager scanner flow: threshold gate, cooldown, sms_sent flag
  - AlertManager portfolio flow: TRIM/SELL bypass, ADD gate
  - Emergency: bypasses cooldown and threshold
  - --no-sms: prints to console, does not call Twilio
  - --paper: prefixes message
  - Intel supplement payloads are cached, not alerted
  - Daily summary format
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.alert_manager import (
    AlertManager,
    format_daily_summary_sms,
    format_emergency_sms,
    format_portfolio_sms,
    format_scanner_sms,
)
from core.event_bus import (
    TOPIC_CALIBRATION,
    TOPIC_EMERGENCY,
    TOPIC_PORTFOLIO_ACTION,
    EventBus,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _drain() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


def _make_manager(
    paper: bool = False,
    no_sms: bool = True,  # default to no-sms in tests
    calibrate_prob: float = 0.80,
) -> tuple[AlertManager, EventBus, MagicMock]:
    from config import Config

    cfg = MagicMock(spec=Config)
    cfg.signal_score_threshold = 7
    cfg.twilio_account_sid = "ACtest"
    cfg.twilio_auth_token = "token"
    cfg.twilio_from_number = "+10000000000"
    cfg.twilio_to_number = "+19999999999"
    cfg.fomc_2026_dates = ["2026-04-28", "2026-04-29"]
    cfg.kelly_fraction_multiplier = 0.5

    calibrator = MagicMock()
    calibrator.calibrate = AsyncMock(return_value=calibrate_prob)

    from calibration.kelly_sizer import KellySizer
    kelly = KellySizer(cfg)

    bus = EventBus()
    mgr = AlertManager(
        config=cfg,
        bus=bus,
        calibrator=calibrator,
        kelly_sizer=kelly,
        paper=paper,
        no_sms=no_sms,
    )
    return mgr, bus, calibrator


def _scanner_payload(
    ticker: str = "AAPL",
    direction: str = "LONG",
    price: float = 190.0,
    composite_raw_score: float = 8.0,
    signal_types: list | None = None,
) -> dict:
    return {
        "ticker": ticker,
        "direction": direction,
        "price": price,
        "composite_raw_score": composite_raw_score,
        "signal_types": signal_types or ["VOLUME_BREAKOUT", "MOMENTUM"],
        "evidence_breakdown": {"VOLUME_BREAKOUT": 2.5, "MOMENTUM": 1.5},
        "conflicted": False,
        "fomc_active": False,
        "timestamp": "2026-04-10T14:00:00+00:00",
    }


def _portfolio_payload(
    ticker: str = "TSLA",
    action_type: str = "TRIM",
    confidence_score: float = 0.75,
    pnl_pct: float = 12.5,
    reason: str = "Gain target reached",
) -> dict:
    return {
        "ticker": ticker,
        "action_type": action_type,
        "confidence_score": confidence_score,
        "pnl_pct": pnl_pct,
        "reason": reason,
        "price": 250.0,
    }


def _emergency_payload(
    ticker: str = "",
    headline: str = "Market circuit breaker triggered",
    source: str = "gdelt",
    action_hint: str = "Broad market risk event",
) -> dict:
    return {
        "ticker": ticker,
        "headline": headline,
        "source": source,
        "action_hint": action_hint,
        "is_emergency": True,
    }


# ---------------------------------------------------------------------------
# SMS formatters (pure)
# ---------------------------------------------------------------------------

class TestFormatScannerSms:
    def test_contains_required_fields(self) -> None:
        msg = format_scanner_sms(
            ticker="AAPL", direction="LONG", price=190.0, score=8,
            score_label="High Confidence",
            signal_types=["VOLUME_BREAKOUT", "MOMENTUM"],
            kelly_recommendation="Suggest: 10.0% of capital (~$1,000 at $10,000 account)",
            evidence_breakdown={"VOLUME_BREAKOUT": 2.5, "MOMENTUM": 1.5},
            top_headline="Apple beats earnings",
        )
        assert "AAPL" in msg
        assert "LONG" in msg
        assert "8/10" in msg
        assert "$190.00" in msg
        assert "High Confidence" in msg
        assert "VOLUME_BREAKOUT" in msg
        assert "Apple beats earnings" in msg

    def test_paper_prefix(self) -> None:
        msg = format_scanner_sms(
            ticker="AAPL", direction="LONG", price=100.0, score=8,
            score_label="High Confidence", signal_types=[],
            kelly_recommendation="Suggest: 5.0%",
            evidence_breakdown={}, top_headline="", paper=True,
        )
        assert msg.startswith("[PAPER]")

    def test_no_paper_prefix_by_default(self) -> None:
        msg = format_scanner_sms(
            ticker="AAPL", direction="LONG", price=100.0, score=8,
            score_label="High", signal_types=[], kelly_recommendation="",
            evidence_breakdown={}, top_headline="",
        )
        assert not msg.startswith("[PAPER]")

    def test_no_news_line_when_empty_headline(self) -> None:
        msg = format_scanner_sms(
            ticker="MSFT", direction="SHORT", price=300.0, score=9,
            score_label="High Confidence", signal_types=[],
            kelly_recommendation="", evidence_breakdown={}, top_headline="",
        )
        assert "News:" not in msg

    def test_top_3_evidence_items(self) -> None:
        bd = {"A": 3.0, "B": 1.0, "C": 2.0, "D": 0.5}
        msg = format_scanner_sms(
            ticker="X", direction="LONG", price=50.0, score=8,
            score_label="H", signal_types=[], kelly_recommendation="",
            evidence_breakdown=bd, top_headline="",
        )
        # Top 3 by abs value: A(3.0), C(2.0), B(1.0) — D should not appear
        assert "A:" in msg
        assert "C:" in msg
        assert "D:" not in msg


class TestFormatPortfolioSms:
    def test_trim_format(self) -> None:
        msg = format_portfolio_sms(
            action_type="TRIM", ticker="TSLA", pnl_pct=12.5,
            confidence_score=8, reason="Gain target reached",
            top_headline="Tesla quarterly report",
        )
        assert "TRIM" in msg
        assert "TSLA" in msg
        assert "+12.50%" in msg
        assert "Gain target reached" in msg
        assert "Tesla quarterly report" in msg

    def test_pnl_none_shows_na(self) -> None:
        msg = format_portfolio_sms(
            action_type="HOLD", ticker="AAPL", pnl_pct=None,
            confidence_score=5, reason="", top_headline="",
        )
        assert "N/A" in msg

    def test_paper_prefix(self) -> None:
        msg = format_portfolio_sms(
            action_type="SELL", ticker="X", pnl_pct=-5.0,
            confidence_score=6, reason="", top_headline="", paper=True,
        )
        assert msg.startswith("[PAPER]")


class TestFormatEmergencySms:
    def test_contains_required_fields(self) -> None:
        msg = format_emergency_sms(
            headline="Nuclear threat detected",
            source="gdelt",
            action_hint="Close all positions",
        )
        assert "EMERGENCY" in msg
        assert "Nuclear threat" in msg
        assert "gdelt" in msg
        assert "Close all positions" in msg

    def test_paper_prefix(self) -> None:
        msg = format_emergency_sms(headline="", source="", action_hint="", paper=True)
        assert msg.startswith("[PAPER]")


class TestFormatDailySummary:
    def test_summary_format(self) -> None:
        signals = [
            {"ticker": "AAPL", "direction": "LONG", "score": 9},
            {"ticker": "MSFT", "direction": "SHORT", "score": 7},
        ]
        portfolio = [{"action_type": "TRIM", "ticker": "TSLA", "pnl_pct": "+12.50%"}]
        msg = format_daily_summary_sms(signals, portfolio, ["2026-04-28"])
        assert "Signals fired: 2" in msg
        assert "AAPL" in msg
        assert "TRIM" in msg
        assert "2026-04-28" in msg

    def test_empty_day(self) -> None:
        msg = format_daily_summary_sms([], [], [])
        assert "Signals fired: 0" in msg
        assert "None" in msg


# ---------------------------------------------------------------------------
# AlertManager — scanner flow
# ---------------------------------------------------------------------------

class TestScannerAlertFlow:
    @pytest.mark.asyncio
    async def test_alert_sent_when_score_above_threshold(self) -> None:
        mgr, bus, calibrator = _make_manager(calibrate_prob=0.80)  # score=8
        await mgr.start()

        with patch("builtins.print") as mock_print:
            await bus.publish(TOPIC_CALIBRATION, _scanner_payload())
            await _drain()

        calibrator.calibrate.assert_awaited_once()
        mock_print.assert_called_once()
        printed = mock_print.call_args[0][0]
        assert "AAPL" in printed
        assert "8/10" in printed

    @pytest.mark.asyncio
    async def test_no_alert_when_score_below_threshold(self) -> None:
        mgr, bus, calibrator = _make_manager(calibrate_prob=0.55)  # score=6 < 7
        await mgr.start()

        with patch("builtins.print") as mock_print:
            await bus.publish(TOPIC_CALIBRATION, _scanner_payload())
            await _drain()

        mock_print.assert_not_called()

    @pytest.mark.asyncio
    async def test_cooldown_blocks_second_alert(self) -> None:
        mgr, bus, calibrator = _make_manager(calibrate_prob=0.80)
        await mgr.start()

        printed_calls = []
        with patch("builtins.print", side_effect=lambda x: printed_calls.append(x)):
            await bus.publish(TOPIC_CALIBRATION, _scanner_payload())
            await _drain()
            await bus.publish(TOPIC_CALIBRATION, _scanner_payload())
            await _drain()

        # Only one alert should have fired
        assert len(printed_calls) == 1

    @pytest.mark.asyncio
    async def test_different_tickers_independent_cooldowns(self) -> None:
        mgr, bus, calibrator = _make_manager(calibrate_prob=0.80)
        await mgr.start()

        printed_calls = []
        with patch("builtins.print", side_effect=lambda x: printed_calls.append(x)):
            await bus.publish(TOPIC_CALIBRATION, _scanner_payload(ticker="AAPL"))
            await _drain()
            await bus.publish(TOPIC_CALIBRATION, _scanner_payload(ticker="MSFT"))
            await _drain()

        assert len(printed_calls) == 2

    @pytest.mark.asyncio
    async def test_intel_supplement_not_alerted(self) -> None:
        mgr, bus, calibrator = _make_manager(calibrate_prob=0.90)
        await mgr.start()

        with patch("builtins.print") as mock_print:
            await bus.publish(TOPIC_CALIBRATION, {
                "source": "intel_aggregator",
                "ticker": "AAPL",
                "sentiment_score": 0.8,
                "top_headlines": ["Apple up 5%"],
            })
            await _drain()

        mock_print.assert_not_called()
        calibrator.calibrate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_intel_headlines_cached_and_used(self) -> None:
        mgr, bus, calibrator = _make_manager(calibrate_prob=0.80)
        await mgr.start()

        # Cache a headline via intel supplement
        await bus.publish(TOPIC_CALIBRATION, {
            "source": "intel_aggregator",
            "ticker": "AAPL",
            "sentiment_score": 0.9,
            "top_headlines": ["Apple reports record profits"],
        })
        await _drain()

        printed_calls = []
        with patch("builtins.print", side_effect=lambda x: printed_calls.append(x)):
            await bus.publish(TOPIC_CALIBRATION, _scanner_payload(ticker="AAPL"))
            await _drain()

        assert len(printed_calls) == 1
        assert "Apple reports record profits" in printed_calls[0]

    @pytest.mark.asyncio
    async def test_neutral_direction_not_alerted(self) -> None:
        mgr, bus, calibrator = _make_manager(calibrate_prob=0.90)
        await mgr.start()

        with patch("builtins.print") as mock_print:
            payload = _scanner_payload()
            payload["direction"] = "NEUTRAL"
            await bus.publish(TOPIC_CALIBRATION, payload)
            await _drain()

        mock_print.assert_not_called()


# ---------------------------------------------------------------------------
# AlertManager — portfolio flow
# ---------------------------------------------------------------------------

class TestPortfolioAlertFlow:
    @pytest.mark.asyncio
    async def test_trim_sent_immediately(self) -> None:
        mgr, bus, _ = _make_manager(calibrate_prob=0.40)  # low calibrator prob irrelevant
        await mgr.start()

        with patch("builtins.print") as mock_print:
            await bus.publish(TOPIC_PORTFOLIO_ACTION, _portfolio_payload("TSLA", "TRIM"))
            await _drain()

        mock_print.assert_called_once()
        assert "TRIM" in mock_print.call_args[0][0]

    @pytest.mark.asyncio
    async def test_sell_sent_immediately(self) -> None:
        mgr, bus, _ = _make_manager()
        await mgr.start()

        with patch("builtins.print") as mock_print:
            await bus.publish(TOPIC_PORTFOLIO_ACTION, _portfolio_payload("TSLA", "SELL", confidence_score=0.30))
            await _drain()

        mock_print.assert_called_once()

    @pytest.mark.asyncio
    async def test_add_blocked_when_score_below_6(self) -> None:
        mgr, bus, _ = _make_manager()
        await mgr.start()

        with patch("builtins.print") as mock_print:
            # confidence_score=0.45 → to_1_10_score(0.45) = 4 or 5 < 6
            await bus.publish(TOPIC_PORTFOLIO_ACTION, _portfolio_payload(
                "AAPL", "ADD", confidence_score=0.45
            ))
            await _drain()

        mock_print.assert_not_called()

    @pytest.mark.asyncio
    async def test_add_allowed_when_score_at_or_above_6(self) -> None:
        mgr, bus, _ = _make_manager()
        await mgr.start()

        with patch("builtins.print") as mock_print:
            # confidence_score=0.65 → round(0.65 * 10) = 6 (banker's) or 7
            # Use 0.70 to be safe: round(7.0) = 7 ≥ 6
            await bus.publish(TOPIC_PORTFOLIO_ACTION, _portfolio_payload(
                "AAPL", "ADD", confidence_score=0.70
            ))
            await _drain()

        mock_print.assert_called_once()


# ---------------------------------------------------------------------------
# AlertManager — emergency flow
# ---------------------------------------------------------------------------

class TestEmergencyFlow:
    @pytest.mark.asyncio
    async def test_emergency_bypasses_cooldown(self) -> None:
        mgr, bus, calibrator = _make_manager(calibrate_prob=0.80)
        await mgr.start()

        # Exhaust cooldown with a scanner signal
        with patch("builtins.print"):
            await bus.publish(TOPIC_CALIBRATION, _scanner_payload("AAPL"))
            await _drain()

        # Emergency should still fire
        with patch("builtins.print") as mock_print:
            await bus.publish(TOPIC_EMERGENCY, _emergency_payload())
            await _drain()

        mock_print.assert_called_once()
        assert "EMERGENCY" in mock_print.call_args[0][0]

    @pytest.mark.asyncio
    async def test_emergency_format(self) -> None:
        mgr, bus, _ = _make_manager()
        await mgr.start()

        with patch("builtins.print") as mock_print:
            await bus.publish(TOPIC_EMERGENCY, _emergency_payload(
                headline="Nuclear alert issued",
                source="gdelt",
                action_hint="Close all positions",
            ))
            await _drain()

        msg = mock_print.call_args[0][0]
        assert "Nuclear alert issued" in msg
        assert "gdelt" in msg
        assert "Close all positions" in msg


# ---------------------------------------------------------------------------
# --paper mode
# ---------------------------------------------------------------------------

class TestPaperMode:
    @pytest.mark.asyncio
    async def test_scanner_prefixed_with_paper(self) -> None:
        mgr, bus, _ = _make_manager(paper=True, calibrate_prob=0.80)
        await mgr.start()

        with patch("builtins.print") as mock_print:
            await bus.publish(TOPIC_CALIBRATION, _scanner_payload())
            await _drain()

        mock_print.assert_called_once()
        assert "[PAPER]" in mock_print.call_args[0][0]

    @pytest.mark.asyncio
    async def test_emergency_prefixed_with_paper(self) -> None:
        mgr, bus, _ = _make_manager(paper=True)
        await mgr.start()

        with patch("builtins.print") as mock_print:
            await bus.publish(TOPIC_EMERGENCY, _emergency_payload())
            await _drain()

        assert "[PAPER]" in mock_print.call_args[0][0]


# ---------------------------------------------------------------------------
# --no-sms vs Twilio
# ---------------------------------------------------------------------------

class TestNoSmsMode:
    @pytest.mark.asyncio
    async def test_no_sms_prints_not_calls_twilio(self) -> None:
        mgr, bus, _ = _make_manager(no_sms=True, calibrate_prob=0.80)
        await mgr.start()

        with (
            patch("builtins.print") as mock_print,
            patch("core.alert_manager.AlertManager._send_twilio") as mock_twilio,
        ):
            await bus.publish(TOPIC_CALIBRATION, _scanner_payload())
            await _drain()

        mock_print.assert_called_once()
        mock_twilio.assert_not_called()

    @pytest.mark.asyncio
    async def test_sms_mode_calls_twilio(self) -> None:
        mgr, bus, _ = _make_manager(no_sms=False, calibrate_prob=0.80)
        await mgr.start()

        with (
            patch("core.alert_manager.AlertManager._send_twilio") as mock_twilio,
            patch("core.db.insert_signal"),
        ):
            await bus.publish(TOPIC_CALIBRATION, _scanner_payload())
            await _drain()

        mock_twilio.assert_called_once()
        sms_body = mock_twilio.call_args[0][0]
        assert "AAPL" in sms_body

    @pytest.mark.asyncio
    async def test_twilio_failure_falls_back_to_console(self) -> None:
        mgr, bus, _ = _make_manager(no_sms=False, calibrate_prob=0.80)
        await mgr.start()

        with (
            patch(
                "core.alert_manager.AlertManager._send_twilio",
                side_effect=RuntimeError("Twilio down"),
            ),
            patch("builtins.print") as mock_print,
            patch("core.db.insert_signal"),
        ):
            await bus.publish(TOPIC_CALIBRATION, _scanner_payload())
            await _drain()

        # Should have printed fallback message
        mock_print.assert_called_once()
        assert "SMS FAILED" in mock_print.call_args[0][0]
