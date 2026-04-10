"""
main_scanner.py — StockSentinel Tool A: Signal Scanner

Orchestrates all signal-detection, intelligence, calibration, and
alerting modules.  Default mode is --paper (paper trading).
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from datetime import datetime, timezone

import pytz

# ---------------------------------------------------------------------------
# Logging — configure before any project imports
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("stocksentinel")

ET = pytz.timezone("America/New_York")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="StockSentinel scanner — default mode is paper trading.",
    )
    p.add_argument(
        "--paper",
        action="store_true",
        default=True,
        help="Paper-trading mode (default). Prefix SMS with [PAPER].",
    )
    p.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="LIVE trading mode — override the paper default.",
    )
    p.add_argument(
        "--symbols",
        type=str,
        default=None,
        help="Comma-separated watchlist override, e.g. AAPL,MSFT,NVDA",
    )
    p.add_argument(
        "--no-sms",
        action="store_true",
        default=False,
        help="Disable Twilio SMS — print alerts to console instead.",
    )
    p.add_argument(
        "--test-alert",
        action="store_true",
        default=False,
        help="Send one test SMS/console alert and exit.",
    )
    p.add_argument(
        "--backtest",
        nargs=2,
        metavar=("START", "END"),
        default=None,
        help="Backtesting mode: --backtest 2025-01-01 2025-12-31",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def _validate_config(config, no_sms: bool, is_live: bool) -> bool:
    errors: list[str] = []

    if not config.alpaca_api_key:
        errors.append("  ALPACA_API_KEY is not set")
    if not config.alpaca_secret_key:
        errors.append("  ALPACA_SECRET_KEY is not set")

    if not no_sms:
        for key, name in [
            (config.twilio_account_sid, "TWILIO_ACCOUNT_SID"),
            (config.twilio_auth_token, "TWILIO_AUTH_TOKEN"),
            (config.twilio_from_number, "TWILIO_FROM_NUMBER"),
            (config.twilio_to_number, "TWILIO_TO_NUMBER"),
        ]:
            if not key:
                errors.append(f"  {name} is not set (required unless --no-sms)")

    if is_live and config.alpaca_paper_trading:
        errors.append(
            "  --live requested but ALPACA_PAPER_TRADING=true in .env — "
            "set ALPACA_PAPER_TRADING=false to go live"
        )

    if errors:
        print("ERROR: StockSentinel cannot start — missing required configuration:")
        for e in errors:
            print(e)
        print("\nCheck your .env file or set the environment variables above.")
        return False

    # Soft warnings for optional services
    if not config.newsapi_key:
        logger.warning("NEWSAPI_KEY not set — NewsAPI polling disabled.")
    if not config.use_finbert:
        logger.info("USE_FINBERT=false — keyword-based sentiment active.")
    if not config.has_reddit_credentials():
        logger.info("Reddit credentials absent — Reddit monitoring disabled.")
    if not config.has_sentimentradar_credentials():
        logger.info("SentimentRadar key absent — social polling disabled.")

    return True


# ---------------------------------------------------------------------------
# Status display
# ---------------------------------------------------------------------------

async def _status_loop(
    start_time: datetime,
    alert_manager,
    pairs_scanner,
    bus,
) -> None:
    while True:
        await asyncio.sleep(30)
        now = datetime.now(timezone.utc)
        uptime = now - start_time
        hours, rem = divmod(int(uptime.total_seconds()), 3600)
        minutes, seconds = divmod(rem, 60)

        active_pairs = sum(
            1 for s in pairs_scanner._pairs.values() if s.cointegrated
        )
        signals_today = len(getattr(alert_manager, "_today_signals", []))
        bus_stats = bus.stats()
        total_published = sum(v["published"] for v in bus_stats.values())

        print(
            f"\n{'─'*60}\n"
            f"  StockSentinel  uptime={hours:02d}h{minutes:02d}m{seconds:02d}s\n"
            f"  Signals today : {signals_today}\n"
            f"  Active pairs  : {active_pairs}\n"
            f"  Bus events    : {total_published}\n"
            f"  Time (ET)     : {datetime.now(ET).strftime('%H:%M:%S')}\n"
            f"{'─'*60}"
        )


# ---------------------------------------------------------------------------
# Test-alert helper
# ---------------------------------------------------------------------------

async def _send_test_alert(alert_manager, config) -> None:
    from core.event_bus import TOPIC_CALIBRATION

    test_payload = {
        "ticker": "TEST",
        "direction": "LONG",
        "price": 100.0,
        "composite_raw_score": 8.0,
        "signal_types": ["TEST_SIGNAL"],
        "evidence_breakdown": {"TEST": 8.0},
        "conflicted": False,
        "fomc_active": False,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    print("\n=== StockSentinel test alert ===")
    await alert_manager._bus.publish(TOPIC_CALIBRATION, test_payload)
    await asyncio.sleep(2)
    print("Test alert dispatched.")


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------

async def _shutdown(modules_to_stop: list, task_group: list[asyncio.Task]) -> None:
    logger.info("Shutting down…")
    for mod in reversed(modules_to_stop):
        try:
            stop = getattr(mod, "stop", None)
            if stop:
                await stop()
        except Exception:
            pass
    for t in task_group:
        t.cancel()
        try:
            await t
        except (asyncio.CancelledError, Exception):
            pass
    logger.info("Shutdown complete.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    args = _parse_args()
    paper = not args.live      # --live disables paper mode; default is paper
    no_sms = args.no_sms

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------
    from config import Config
    config = Config()

    # CLI overrides
    if args.live:
        config.alpaca_paper_trading = False

    if args.symbols:
        config.watchlist = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        logger.info("Watchlist overridden: %s", config.watchlist)

    if not _validate_config(config, no_sms=no_sms, is_live=args.live):
        sys.exit(1)

    # Backtesting stub
    if args.backtest:
        print(
            f"Backtesting from {args.backtest[0]} to {args.backtest[1]} — "
            "see backtesting/ module (not yet wired into this entry point)."
        )
        sys.exit(0)

    mode_tag = "PAPER" if paper else "LIVE [!]"
    print(f"\n{'='*60}")
    print(f"  StockSentinel Scanner  [{mode_tag}]")
    print(f"  Watchlist: {', '.join(config.watchlist[:8])}{'…' if len(config.watchlist) > 8 else ''}")
    print(f"  SMS: {'disabled (console only)' if no_sms else 'enabled via Twilio'}")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------
    # (a) DB — initialises automatically on first import via SQLAlchemy
    # ------------------------------------------------------------------
    from core.db import _ENGINE  # noqa: F401 — triggers table creation

    # ------------------------------------------------------------------
    # (b) EventBus
    # ------------------------------------------------------------------
    from core.event_bus import EventBus
    bus = EventBus()

    # ------------------------------------------------------------------
    # (c) ProbabilityCalibrator
    # ------------------------------------------------------------------
    from calibration.platt_calibrator import ProbabilityCalibrator
    calibrator = ProbabilityCalibrator()
    await calibrator.start()

    # ------------------------------------------------------------------
    # (d) ScoreConverter + KellySizer
    # ------------------------------------------------------------------
    from calibration.kelly_sizer import KellySizer
    kelly_sizer = KellySizer(config)

    # ------------------------------------------------------------------
    # (e) AlertManager
    # ------------------------------------------------------------------
    from core.alert_manager import AlertManager
    alert_manager = AlertManager(
        config=config,
        bus=bus,
        calibrator=calibrator,
        kelly_sizer=kelly_sizer,
        paper=paper,
        no_sms=no_sms,
    )
    await alert_manager.start()

    # ------------------------------------------------------------------
    # (f) MarketStreamModule — runs as a background task (infinite loop)
    # ------------------------------------------------------------------
    from data.market_stream import MarketStreamModule
    market_stream = MarketStreamModule(config=config, bus=bus)
    stream_task = asyncio.create_task(market_stream.start(), name="market-stream")

    # ------------------------------------------------------------------
    # (g) HistoricalLoader
    # ------------------------------------------------------------------
    from data.historical_loader import HistoricalLoader
    loader = HistoricalLoader(config=config)

    # ------------------------------------------------------------------
    # (h) VolumeSpikeDetector (loads historical volume baselines)
    # ------------------------------------------------------------------
    from signals.volume_breakout import VolumeSpikeDetector
    vol_detector = VolumeSpikeDetector(config=config, bus=bus, loader=loader)
    logger.info("Loading volume baselines…")
    await vol_detector.start()

    # ------------------------------------------------------------------
    # (i) MomentumScorer
    # ------------------------------------------------------------------
    from signals.momentum_scorer import MomentumScorer
    momentum_scorer = MomentumScorer(config=config, bus=bus)
    await momentum_scorer.start()

    # ------------------------------------------------------------------
    # (j) AnomalyDetector
    # ------------------------------------------------------------------
    from signals.anomaly_detector import AnomalyDetector
    anomaly_detector = AnomalyDetector(config=config, bus=bus)
    await anomaly_detector.start()

    # ------------------------------------------------------------------
    # (k) PairsArbitrageScanner (loads history + runs ADF cointegration)
    # ------------------------------------------------------------------
    from signals.pairs_arbitrage import PairsArbitrageScanner
    pairs_scanner = PairsArbitrageScanner(
        config=config, bus=bus, loader=loader, stream=market_stream
    )
    logger.info("Initialising pairs (ADF cointegration tests)…")
    await pairs_scanner.start()

    # ------------------------------------------------------------------
    # (l) NewsFetcher
    # ------------------------------------------------------------------
    from intelligence.news_fetcher import NewsFetcher
    news_fetcher = NewsFetcher(config=config, bus=bus)
    await news_fetcher.start()

    # ------------------------------------------------------------------
    # (m) GDELTMonitor
    # ------------------------------------------------------------------
    from intelligence.gdelt_monitor import GDELTMonitor
    gdelt_monitor = GDELTMonitor(config=config, bus=bus)
    await gdelt_monitor.start()

    # ------------------------------------------------------------------
    # (n) TrumpTracker
    # ------------------------------------------------------------------
    from intelligence.trump_tracker import TrumpTracker
    trump_tracker = TrumpTracker(config=config, bus=bus)
    await trump_tracker.start()

    # ------------------------------------------------------------------
    # (o) FinBERTAnalyzer
    # ------------------------------------------------------------------
    from intelligence.finbert_analyzer import FinBERTAnalyzer
    finbert = FinBERTAnalyzer(config=config, bus=bus)
    await finbert.start()

    # ------------------------------------------------------------------
    # (p) IntelAggregator
    # ------------------------------------------------------------------
    from intelligence.intel_aggregator import IntelAggregator
    intel_agg = IntelAggregator(config=config, bus=bus)
    await intel_agg.start()

    # ------------------------------------------------------------------
    # (q) SocialMonitor (self-checks credentials)
    # ------------------------------------------------------------------
    from intelligence.social_monitor import SocialMonitor
    social_monitor = SocialMonitor(config=config, bus=bus)
    await social_monitor.start()

    # ------------------------------------------------------------------
    # (r) SignalAggregator
    # ------------------------------------------------------------------
    from signals.signal_aggregator import SignalAggregator
    signal_agg = SignalAggregator(config=config, bus=bus)
    await signal_agg.start()

    # ------------------------------------------------------------------
    # Test-alert mode — fire one alert and exit
    # ------------------------------------------------------------------
    if args.test_alert:
        await _send_test_alert(alert_manager, config)
        await _shutdown(
            [social_monitor, intel_agg, finbert, trump_tracker, gdelt_monitor,
             news_fetcher, pairs_scanner, anomaly_detector, momentum_scorer,
             vol_detector, market_stream, alert_manager],
            [stream_task],
        )
        return

    # ------------------------------------------------------------------
    # Background status display
    # ------------------------------------------------------------------
    start_time = datetime.now(timezone.utc)
    status_task = asyncio.create_task(
        _status_loop(start_time, alert_manager, pairs_scanner, bus),
        name="status-loop",
    )

    # Periodic calibrator retrain (every 24 h)
    async def _calibrator_retrain_loop() -> None:
        while True:
            await asyncio.sleep(24 * 3600)
            try:
                await calibrator.maybe_retrain()
            except Exception:
                logger.exception("Calibrator retrain failed.")

    retrain_task = asyncio.create_task(
        _calibrator_retrain_loop(), name="calibrator-retrain"
    )

    # ------------------------------------------------------------------
    # Graceful shutdown wiring
    # ------------------------------------------------------------------
    shutdown_event = asyncio.Event()

    def _request_shutdown(*_) -> None:
        logger.info("Shutdown requested.")
        shutdown_event.set()

    loop = asyncio.get_running_loop()
    try:
        loop.add_signal_handler(signal.SIGTERM, _request_shutdown)
        loop.add_signal_handler(signal.SIGINT, _request_shutdown)
    except (NotImplementedError, AttributeError):
        # Windows: asyncio signal handlers not supported
        signal.signal(signal.SIGTERM, _request_shutdown)
        signal.signal(signal.SIGINT, _request_shutdown)

    logger.info("StockSentinel scanner running.  Press Ctrl+C to stop.")
    await shutdown_event.wait()

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------
    await _shutdown(
        modules_to_stop=[
            signal_agg, social_monitor, intel_agg, finbert,
            trump_tracker, gdelt_monitor, news_fetcher,
            pairs_scanner, anomaly_detector, momentum_scorer,
            vol_detector, market_stream, alert_manager,
        ],
        task_group=[stream_task, status_task, retrain_task],
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
