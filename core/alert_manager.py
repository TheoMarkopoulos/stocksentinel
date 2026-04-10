"""
core/alert_manager.py — Central alert router.

Receives scored signals from TOPIC_CALIBRATION, portfolio actions from
TOPIC_PORTFOLIO_ACTION, and emergencies from TOPIC_EMERGENCY.  Converts
each to a human-readable SMS (or console print in --no-sms mode) and logs
to the database.

APScheduler fires a daily summary at 4:15 PM ET.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import pytz

from calibration.kelly_sizer import KellySizer
from calibration.platt_calibrator import ProbabilityCalibrator
from calibration.score_converter import get_score_label, score_to_action, to_1_10_score
from config import Config
from core.db import insert_portfolio_action, insert_signal
from core.event_bus import (
    TOPIC_CALIBRATION,
    TOPIC_EMERGENCY,
    TOPIC_PORTFOLIO_ACTION,
    EventBus,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

ET = pytz.timezone("America/New_York")

_COOLDOWN_SECONDS = 15 * 60          # 15-minute per-ticker cooldown
_KELLY_DEFAULT_WIN = 0.08
_KELLY_DEFAULT_LOSS = 0.04
_PORTFOLIO_ADD_MIN_SCORE = 6          # ADD requires score >= 6/10


# ---------------------------------------------------------------------------
# SMS formatters (pure functions — easy to test)
# ---------------------------------------------------------------------------

def format_scanner_sms(
    ticker: str,
    direction: str,
    price: float,
    score: int,
    score_label: str,
    signal_types: list[str],
    kelly_recommendation: str,
    evidence_breakdown: dict[str, float],
    top_headline: str,
    paper: bool = False,
) -> str:
    top_evidence = sorted(
        evidence_breakdown.items(), key=lambda kv: abs(kv[1]), reverse=True
    )[:3]
    evidence_str = "  ".join(
        f"{k}: {'+' if v >= 0 else ''}{v:.2f}" for k, v in top_evidence
    )
    signals_str = " | ".join(signal_types) if signal_types else "—"
    prefix = "[PAPER] " if paper else ""
    news_line = f"\nNews: {top_headline[:80]}" if top_headline else ""

    return (
        f"{prefix}STOCKSENTINEL {score}/10\n"
        f"${ticker} {direction} SIGNAL\n"
        f"Price: ${price:,.2f}\n"
        f"Confidence: {score_label}\n"
        f"Signals fired: {signals_str}\n"
        f"Suggested size: {kelly_recommendation}\n"
        f"Evidence: {evidence_str}"
        f"{news_line}"
    )


def format_portfolio_sms(
    action_type: str,
    ticker: str,
    pnl_pct: float | None,
    confidence_score: int,
    reason: str,
    top_headline: str,
    paper: bool = False,
) -> str:
    prefix = "[PAPER] " if paper else ""
    pnl_str = f"{pnl_pct:+.2f}%" if pnl_pct is not None else "N/A"
    news_line = f"\nNews: {top_headline[:80]}" if top_headline else ""

    return (
        f"{prefix}PORTFOLIO ALERT\n"
        f"{action_type}: ${ticker}\n"
        f"P&L: {pnl_str}\n"
        f"Confidence: {confidence_score}/10\n"
        f"Reason: {(reason or '—')[:120]}"
        f"{news_line}"
    )


def format_emergency_sms(
    headline: str,
    source: str,
    action_hint: str,
    paper: bool = False,
) -> str:
    prefix = "[PAPER] " if paper else ""
    return (
        f"{prefix}EMERGENCY — CHECK POSITIONS\n"
        f"Event: {headline[:120]}\n"
        f"Source: {source}\n"
        f"Market impact: {action_hint or 'Broad market risk event'}\n"
        f"Review all open positions NOW."
    )


def format_daily_summary_sms(
    today_signals: list[dict],
    today_portfolio: list[dict],
    tomorrow_fomc: list[str],
    paper: bool = False,
) -> str:
    prefix = "[PAPER] " if paper else ""
    total = len(today_signals)
    top3 = sorted(today_signals, key=lambda s: s.get("score", 0), reverse=True)[:3]
    top3_lines = "\n".join(
        f"  ${s['ticker']} {s['direction']} ({s['score']}/10)"
        for s in top3
    ) or "  None"

    pa_lines = "\n".join(
        f"  {a['action_type']}: ${a['ticker']} ({a.get('pnl_pct', 'N/A')})"
        for a in today_portfolio[-5:]
    ) or "  None"

    fomc_line = (
        "  " + ", ".join(tomorrow_fomc)
        if tomorrow_fomc
        else "  None"
    )

    return (
        f"{prefix}STOCKSENTINEL DAILY SUMMARY\n"
        f"Signals fired: {total}\n"
        f"Top opportunities:\n{top3_lines}\n"
        f"Portfolio actions:\n{pa_lines}\n"
        f"Tomorrow FOMC/events:\n{fomc_line}"
    )


# ---------------------------------------------------------------------------
# AlertManager
# ---------------------------------------------------------------------------

class AlertManager:
    """
    Central alert dispatcher.  Translates scored signals into SMS alerts,
    enforces cooldowns, logs to DB, and fires a daily summary.
    """

    def __init__(
        self,
        config: Config,
        bus: EventBus,
        calibrator: ProbabilityCalibrator,
        kelly_sizer: KellySizer,
        paper: bool = False,
        no_sms: bool = False,
    ) -> None:
        self._config = config
        self._bus = bus
        self._calibrator = calibrator
        self._kelly = kelly_sizer
        self._paper = paper
        self._no_sms = no_sms

        # Per-ticker cooldown: monotonic time of last alert
        self._last_alert: dict[str, float] = {}

        # Daily tracking (reset at midnight)
        self._today_signals: list[dict] = []
        self._today_portfolio: list[dict] = []

        # Headline cache populated from intel_aggregator payloads
        self._headlines: dict[str, list[str]] = {}

        self._scheduler: Any = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._bus.subscribe(TOPIC_CALIBRATION, self._on_calibration, name="AlertMgr:cal")
        self._bus.subscribe(TOPIC_PORTFOLIO_ACTION, self._on_portfolio_action, name="AlertMgr:port")
        self._bus.subscribe(TOPIC_EMERGENCY, self._on_emergency, name="AlertMgr:emerg")

        try:
            from apscheduler.schedulers.asyncio import AsyncIOScheduler  # noqa: PLC0415
            self._scheduler = AsyncIOScheduler(timezone="America/New_York")
            self._scheduler.add_job(
                self._send_daily_summary, "cron", hour=16, minute=15, id="daily_summary"
            )
            self._scheduler.add_job(
                self._reset_daily_tracking, "cron", hour=0, minute=0, id="daily_reset"
            )
            self._scheduler.start()
        except Exception:
            logger.exception("APScheduler failed to start — daily summary disabled.")

        mode = "PAPER" if self._paper else "LIVE"
        delivery = "console" if self._no_sms else "SMS"
        logger.info("AlertManager ready (mode=%s, delivery=%s).", mode, delivery)

    async def stop(self) -> None:
        if self._scheduler:
            self._scheduler.shutdown(wait=False)

    def _reset_daily_tracking(self) -> None:
        self._today_signals = []
        self._today_portfolio = []
        logger.info("Daily tracking reset.")

    # ------------------------------------------------------------------
    # TOPIC_CALIBRATION — scanner alert flow
    # ------------------------------------------------------------------

    async def _on_calibration(self, payload: dict) -> None:
        # Intel supplement from IntelAggregator — cache headlines, skip alerts
        if payload.get("source") == "intel_aggregator":
            ticker = payload.get("ticker") or ""
            headlines = payload.get("top_headlines") or []
            if ticker and headlines:
                self._headlines[ticker] = headlines
            return

        try:
            await self._process_scanner_signal(payload)
        except Exception:
            logger.exception("AlertManager: error processing calibration payload.")

    async def _process_scanner_signal(self, payload: dict) -> None:
        ticker: str = payload.get("ticker") or ""
        direction: str = payload.get("direction") or "NEUTRAL"
        price: float = float(payload.get("price") or 0)
        signal_types: list[str] = payload.get("signal_types") or []
        evidence: dict = payload.get("evidence_breakdown") or {}

        if direction == "NEUTRAL" or not ticker:
            return

        # Step 1 — calibrate
        probability = await self._calibrator.calibrate(payload)
        score = to_1_10_score(probability)

        # Step 2 — threshold gate
        if score < self._config.signal_score_threshold:
            logger.debug(
                "Signal %s %s score=%d below threshold %d — discarding.",
                ticker, direction, score, self._config.signal_score_threshold,
            )
            return

        # Step 3 — cooldown gate
        now = asyncio.get_event_loop().time()
        if not self._check_cooldown(ticker, now):
            logger.info("Cooldown active for %s — skipping alert.", ticker)
            return

        # Step 4 — build message
        kelly_fraction = self._kelly.compute_kelly(
            probability, _KELLY_DEFAULT_WIN, _KELLY_DEFAULT_LOSS
        )
        kelly_rec = KellySizer.format_size_recommendation(kelly_fraction)
        score_label = get_score_label(score)
        top_headline = (self._headlines.get(ticker) or [""])[0]

        msg = format_scanner_sms(
            ticker=ticker,
            direction=direction,
            price=price,
            score=score,
            score_label=score_label,
            signal_types=signal_types,
            kelly_recommendation=kelly_rec,
            evidence_breakdown=evidence,
            top_headline=top_headline,
            paper=self._paper,
        )

        # Step 5 — send
        sms_sent = await self._deliver(msg)

        # Step 6 — persist
        insert_signal(
            ticker=ticker,
            signal_type="|".join(signal_types),
            raw_score=float(payload.get("composite_raw_score") or 0),
            action=score_to_action(score, direction),
            calibrated_score_1_10=float(score),
            price=price,
            kelly_fraction=kelly_fraction,
            evidence_breakdown=evidence,
            sms_sent=sms_sent,
        )

        self._today_signals.append({
            "ticker": ticker,
            "direction": direction,
            "score": score,
        })
        logger.info("Scanner alert: %s %s score=%d sent=%s", direction, ticker, score, sms_sent)

    # ------------------------------------------------------------------
    # TOPIC_PORTFOLIO_ACTION
    # ------------------------------------------------------------------

    async def _on_portfolio_action(self, payload: dict) -> None:
        try:
            await self._process_portfolio_action(payload)
        except Exception:
            logger.exception("AlertManager: error processing portfolio action.")

    async def _process_portfolio_action(self, payload: dict) -> None:
        ticker: str = payload.get("ticker") or ""
        action_type: str = (payload.get("action_type") or "").upper()
        confidence_raw: float = float(payload.get("confidence_score") or 0)
        pnl_pct: float | None = payload.get("pnl_pct")
        reason: str = payload.get("reason") or ""
        price: float = float(payload.get("price") or 0)

        if not ticker or not action_type:
            return

        score = to_1_10_score(confidence_raw)

        # ADD requires minimum score; TRIM/SELL bypass filter (safety first)
        if action_type == "ADD" and score < _PORTFOLIO_ADD_MIN_SCORE:
            logger.debug("Portfolio ADD %s score=%d below minimum — skipping.", ticker, score)
            return

        top_headline = (self._headlines.get(ticker) or [""])[0]

        msg = format_portfolio_sms(
            action_type=action_type,
            ticker=ticker,
            pnl_pct=pnl_pct,
            confidence_score=score,
            reason=reason,
            top_headline=top_headline,
            paper=self._paper,
        )

        sms_sent = await self._deliver(msg)

        self._today_portfolio.append({
            "action_type": action_type,
            "ticker": ticker,
            "pnl_pct": f"{pnl_pct:+.2f}%" if pnl_pct is not None else "N/A",
        })
        logger.info("Portfolio alert: %s %s sms_sent=%s", action_type, ticker, sms_sent)

    # ------------------------------------------------------------------
    # TOPIC_EMERGENCY
    # ------------------------------------------------------------------

    async def _on_emergency(self, payload: dict) -> None:
        try:
            headline: str = payload.get("headline") or "Emergency market event"
            source: str = payload.get("source") or "unknown"
            action_hint: str = payload.get("action_hint") or "Broad market risk event"

            msg = format_emergency_sms(
                headline=headline,
                source=source,
                action_hint=action_hint,
                paper=self._paper,
            )
            await self._deliver(msg)
            logger.warning("EMERGENCY alert sent: '%s'", headline[:80])
        except Exception:
            logger.exception("AlertManager: error processing emergency.")

    # ------------------------------------------------------------------
    # Daily summary (APScheduler 4:15 PM ET)
    # ------------------------------------------------------------------

    async def _send_daily_summary(self) -> None:
        tomorrow = date.today() + timedelta(days=1)
        tomorrow_str = tomorrow.isoformat()
        fomc_tomorrow = [d for d in self._config.fomc_2026_dates if d == tomorrow_str]

        msg = format_daily_summary_sms(
            today_signals=list(self._today_signals),
            today_portfolio=list(self._today_portfolio),
            tomorrow_fomc=fomc_tomorrow,
            paper=self._paper,
        )
        await self._deliver(msg)
        logger.info("Daily summary sent.")

    # ------------------------------------------------------------------
    # Cooldown helper
    # ------------------------------------------------------------------

    def _check_cooldown(self, ticker: str, now: float) -> bool:
        """Return True (allowed) and record the time; False (blocked)."""
        last = self._last_alert.get(ticker, 0.0)
        if now - last < _COOLDOWN_SECONDS:
            return False
        self._last_alert[ticker] = now
        return True

    # ------------------------------------------------------------------
    # Delivery — SMS or console
    # ------------------------------------------------------------------

    async def _deliver(self, message: str) -> bool:
        """
        Send message via Twilio or print to console.
        Returns True if delivered, False on error.
        """
        if self._no_sms:
            print(f"\n{'='*50}\n{message}\n{'='*50}")
            return True

        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, self._send_twilio, message)
            return True
        except Exception as exc:
            logger.error("Twilio send failed: %s", exc)
            # Degrade gracefully to console
            print(f"[SMS FAILED — console fallback]\n{message}")
            return False

    def _send_twilio(self, message: str) -> None:
        """Blocking Twilio call — run in executor."""
        from twilio.rest import Client  # noqa: PLC0415

        client = Client(
            self._config.twilio_account_sid,
            self._config.twilio_auth_token,
        )
        client.messages.create(
            to=self._config.twilio_to_number,
            from_=self._config.twilio_from_number,
            body=message,
        )
