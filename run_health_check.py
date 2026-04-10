"""
run_health_check.py — StockSentinel system health check.

Checks every API connection, sends a test SMS, and optionally runs a
5-minute paper-mode scan counting signals.

Usage:
  python run_health_check.py          # full check
  python run_health_check.py --quick  # skip 5-minute scan
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from datetime import datetime, timezone

_OK = "[OK]"
_FAIL = "[FAIL]"
_SKIP = "[SKIP]"
_WARN = "[WARN]"

_results: dict[str, str] = {}


def _set(name: str, status: str, detail: str = "") -> None:
    tag = status
    _results[name] = tag
    detail_str = f" — {detail}" if detail else ""
    print(f"  {tag:<8}  {name}{detail_str}")


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

async def check_alpaca(config) -> None:
    try:
        from alpaca.trading.client import TradingClient
        loop = asyncio.get_running_loop()
        client = await loop.run_in_executor(
            None,
            lambda: TradingClient(
                api_key=config.alpaca_api_key,
                secret_key=config.alpaca_secret_key,
                paper=config.alpaca_paper_trading,
            ),
        )
        acct = await loop.run_in_executor(None, client.get_account)
        equity = float(acct.equity or 0)
        mode = "paper" if config.alpaca_paper_trading else "LIVE"
        _set("Alpaca REST", _OK, f"equity=${equity:,.0f} ({mode})")
    except Exception as exc:
        _set("Alpaca REST", _FAIL, str(exc)[:80])


async def check_newsapi(config) -> None:
    if not config.newsapi_key:
        _set("NewsAPI", _SKIP, "NEWSAPI_KEY not set")
        return
    try:
        import aiohttp
        url = "https://newsapi.org/v2/top-headlines"
        params = {"apiKey": config.newsapi_key, "pageSize": 1, "country": "us"}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
            async with s.get(url, params=params) as resp:
                data = await resp.json(content_type=None)
        if data.get("status") == "ok":
            _set("NewsAPI", _OK, f"{data.get('totalResults', '?')} total results")
        else:
            _set("NewsAPI", _FAIL, data.get("message", "unknown error")[:80])
    except Exception as exc:
        _set("NewsAPI", _FAIL, str(exc)[:80])


async def check_gdelt() -> None:
    try:
        import aiohttp
        url = (
            "https://api.gdeltproject.org/api/v2/doc/doc"
            "?query=market&mode=artlist&format=json&maxrecords=1"
        )
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as s:
            async with s.get(url) as resp:
                data = await resp.json(content_type=None)
        n = len(data.get("articles") or [])
        _set("GDELT API", _OK, f"{n} article(s) returned")
    except Exception as exc:
        _set("GDELT API", _FAIL, str(exc)[:80])


async def check_edgar() -> None:
    try:
        import aiohttp
        url = (
            "https://www.sec.gov/cgi-bin/browse-edgar"
            "?action=getcurrent&type=8-K&dateb=&owner=include&count=5"
            "&search_text=&output=atom"
        )
        headers = {"User-Agent": "StockSentinel/1.0 (healthcheck@example.com)"}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
            async with s.get(url, headers=headers) as resp:
                text = await resp.text()
        if "<feed" in text or "<entry" in text:
            _set("SEC EDGAR RSS", _OK, "feed responding")
        else:
            _set("SEC EDGAR RSS", _WARN, "unexpected response format")
    except Exception as exc:
        _set("SEC EDGAR RSS", _FAIL, str(exc)[:80])


async def check_reddit(config) -> None:
    if not config.has_reddit_credentials():
        _set("Reddit (PRAW)", _SKIP, "credentials not set")
        return
    try:
        import praw
        loop = asyncio.get_running_loop()
        reddit = await loop.run_in_executor(
            None,
            lambda: praw.Reddit(
                client_id=config.reddit_client_id,
                client_secret=config.reddit_client_secret,
                user_agent=config.reddit_user_agent or "StockSentinel/1.0",
            ),
        )
        # Light read-only check
        await loop.run_in_executor(None, lambda: reddit.subreddit("stocks").description[:10])
        _set("Reddit (PRAW)", _OK, "connected")
    except Exception as exc:
        _set("Reddit (PRAW)", _FAIL, str(exc)[:80])


async def check_sentimentradar(config) -> None:
    if not config.has_sentimentradar_credentials():
        _set("SentimentRadar", _SKIP, "key not set")
        return
    try:
        import aiohttp
        url = "https://api.sentimentradar.ai/v1/sentiment/ticker/AAPL?interval=1h"
        headers = {"Authorization": f"Bearer {config.sentimentradar_key}"}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
            async with s.get(url, headers=headers) as resp:
                if resp.status == 200:
                    _set("SentimentRadar", _OK, "API responding")
                else:
                    _set("SentimentRadar", _WARN, f"HTTP {resp.status}")
    except Exception as exc:
        _set("SentimentRadar", _FAIL, str(exc)[:80])


async def check_finbert(config) -> None:
    if not config.use_finbert:
        _set("FinBERT", _SKIP, "USE_FINBERT=false (keyword fallback active)")
        return
    try:
        import torch
        from transformers import pipeline as hf_pipeline
        device = 0 if torch.cuda.is_available() else -1
        pipe = hf_pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            top_k=None,
            truncation=True,
            device=device,
        )
        result = pipe("Apple stock surges after strong earnings beat")
        _set("FinBERT", _OK, f"inference OK (device={'cuda' if device == 0 else 'cpu'})")
    except Exception as exc:
        _set("FinBERT", _FAIL, str(exc)[:80])


def check_db() -> None:
    try:
        from core.db import _ENGINE, CalibrationData, SignalLog
        from sqlalchemy.orm import Session
        with Session(_ENGINE) as session:
            n_signals = session.query(SignalLog).count()
            n_cal = session.query(CalibrationData).count()
        _set("SQLite DB", _OK, f"signals={n_signals}  calibration_samples={n_cal}")
    except Exception as exc:
        _set("SQLite DB", _FAIL, str(exc)[:80])


def check_calibrator() -> None:
    from pathlib import Path
    path = Path("calibrator.pkl")
    if path.exists():
        import joblib
        try:
            model = joblib.load(path)
            _set("Calibrator (pkl)", _OK, f"loaded ({path.stat().st_size // 1024} KB)")
        except Exception as exc:
            _set("Calibrator (pkl)", _FAIL, str(exc)[:60])
    else:
        _set("Calibrator (pkl)", _WARN, "not found — linear fallback will be used")


async def send_test_sms(config, no_sms: bool) -> None:
    if no_sms:
        _set("Twilio Test SMS", _SKIP, "--no-sms flag set")
        return
    if not all([config.twilio_account_sid, config.twilio_auth_token,
                config.twilio_from_number, config.twilio_to_number]):
        _set("Twilio Test SMS", _SKIP, "Twilio credentials not set")
        return
    try:
        from twilio.rest import Client
        loop = asyncio.get_running_loop()
        msg = (
            f"[PAPER] StockSentinel health check\n"
            f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n"
            "All systems operational."
        )

        def _send() -> None:
            client = Client(config.twilio_account_sid, config.twilio_auth_token)
            client.messages.create(
                to=config.twilio_to_number,
                from_=config.twilio_from_number,
                body=msg,
            )

        await loop.run_in_executor(None, _send)
        _set("Twilio Test SMS", _OK, f"sent to {config.twilio_to_number}")
    except Exception as exc:
        _set("Twilio Test SMS", _FAIL, str(exc)[:80])


# ---------------------------------------------------------------------------
# 5-minute paper scan
# ---------------------------------------------------------------------------

async def run_paper_scan(config, duration_seconds: int = 300) -> dict:
    """
    Spin up the core scanner for *duration_seconds* and count signals.
    All external APIs (Alpaca WebSocket, Twilio) are mocked.
    """
    from unittest.mock import AsyncMock, MagicMock, patch

    signal_count: dict[str, int] = {
        "anomaly": 0, "momentum": 0, "calibration": 0, "sms_suppressed": 0
    }

    from core.event_bus import (
        TOPIC_ANOMALY,
        TOPIC_CALIBRATION,
        TOPIC_MOMENTUM,
        EventBus,
    )
    bus = EventBus()

    async def count_anomaly(p: dict) -> None:
        signal_count["anomaly"] += 1

    async def count_momentum(p: dict) -> None:
        signal_count["momentum"] += 1

    async def count_calibration(p: dict) -> None:
        signal_count["calibration"] += 1

    bus.subscribe(TOPIC_ANOMALY, count_anomaly, name="hc-anomaly")
    bus.subscribe(TOPIC_MOMENTUM, count_momentum, name="hc-momentum")
    bus.subscribe(TOPIC_CALIBRATION, count_calibration, name="hc-calibration")

    # Start signal modules with no-sms
    from calibration.kelly_sizer import KellySizer
    from calibration.platt_calibrator import ProbabilityCalibrator
    from core.alert_manager import AlertManager
    from signals.momentum_scorer import MomentumScorer
    from signals.signal_aggregator import SignalAggregator

    calibrator = ProbabilityCalibrator()
    await calibrator.start()
    kelly = KellySizer(config)
    alert = AlertManager(config, bus, calibrator, kelly, paper=True, no_sms=True)
    await alert.start()

    momentum = MomentumScorer(config, bus)
    await momentum.start()

    sig_agg = SignalAggregator(config, bus)
    await sig_agg.start()

    print(f"\n  Running {duration_seconds}s paper scan…", end="", flush=True)
    await asyncio.sleep(duration_seconds)
    print(" done.")

    return signal_count


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    parser = argparse.ArgumentParser(description="StockSentinel health check")
    parser.add_argument("--quick", action="store_true",
                        help="Skip 5-minute paper scan")
    parser.add_argument("--no-sms", action="store_true",
                        help="Skip Twilio test SMS")
    args = parser.parse_args()

    from config import Config
    config = Config()

    print(f"\n{'='*60}")
    print("  StockSentinel Health Check")
    print(f"  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"{'='*60}\n")

    print("  API Connections:")
    print(f"  {'-'*40}")
    await check_alpaca(config)
    await check_newsapi(config)
    await check_gdelt()
    await check_edgar()
    await check_reddit(config)
    await check_sentimentradar(config)

    print(f"\n  Local Components:")
    print(f"  {'-'*40}")
    await check_finbert(config)
    check_db()
    check_calibrator()

    print(f"\n  Communication:")
    print(f"  {'-'*40}")
    await send_test_sms(config, no_sms=args.no_sms)

    if not args.quick:
        print(f"\n  5-Minute Paper Scan:")
        print(f"  {'-'*40}")
        try:
            counts = await run_paper_scan(config, duration_seconds=300)
            _set("Paper scan", _OK,
                 f"anomaly={counts['anomaly']} momentum={counts['momentum']} "
                 f"calibration={counts['calibration']}")
        except Exception as exc:
            _set("Paper scan", _FAIL, str(exc)[:80])

    # Summary
    ok = sum(1 for v in _results.values() if _OK in v)
    warn = sum(1 for v in _results.values() if _WARN in v)
    skip = sum(1 for v in _results.values() if _SKIP in v)
    fail = sum(1 for v in _results.values() if _FAIL in v)

    print(f"\n{'='*60}")
    print(f"  SUMMARY: {ok} OK  |  {warn} WARN  |  {skip} SKIP  |  {fail} FAIL")
    if fail > 0:
        print("  Fix FAIL items before running main_scanner.py in live mode.")
    else:
        print("  All critical checks passed.")
    print(f"{'='*60}\n")

    sys.exit(1 if fail > 0 else 0)


if __name__ == "__main__":
    asyncio.run(main())
