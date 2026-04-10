"""
main_portfolio.py — StockSentinel Tool B: Portfolio Monitor

Tracks open positions, runs the exit-strategy engine on each snapshot,
and sends portfolio action alerts.  Streams market data only for
currently held tickers (dynamic watchlist).  Default is paper mode.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from datetime import date, datetime, timezone

import pytz

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("stocksentinel.portfolio")

ET = pytz.timezone("America/New_York")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="StockSentinel portfolio monitor — default is paper mode.",
    )
    p.add_argument("--no-sms", action="store_true", default=False,
                   help="Print alerts to console instead of SMS.")
    p.add_argument("--live", action="store_true", default=False,
                   help="Live trading mode (default is paper).")
    p.add_argument("--test", action="store_true", default=False,
                   help="Fetch positions once, print recommendations, exit.")
    p.add_argument(
        "--add-position", nargs=3,
        metavar=("TICKER", "ENTRY_PRICE", "QTY"),
        action="append", default=[],
        help="Manually inject a position: --add-position AAPL 185.00 50",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Dynamic stream manager
# ---------------------------------------------------------------------------

class _DynamicStreamManager:
    """
    Wraps MarketStreamModule so the watched symbol list can be updated
    when the portfolio changes between snapshots.

    Restarts the WebSocket only when the ticker set actually changes.
    """

    def __init__(self, bus) -> None:
        self._bus = bus
        self._current: set[str] = set()
        self._stream = None
        self._task: asyncio.Task | None = None

    async def update(self, tickers: list[str]) -> None:
        from data.market_stream import MarketStreamModule
        from config import Config

        new_set = set(t.upper() for t in tickers if t)
        if new_set == self._current:
            return

        added = new_set - self._current
        removed = self._current - new_set
        if added or removed:
            logger.info(
                "Portfolio stream update — +%s -%s", sorted(added), sorted(removed)
            )

        self._current = new_set

        # Stop existing stream
        if self._stream:
            await self._stream.stop()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
            self._stream = None

        if not new_set:
            return

        # Fresh config with only the portfolio tickers
        cfg = Config()
        cfg.watchlist = sorted(new_set)

        self._stream = MarketStreamModule(config=cfg, bus=self._bus)
        self._task = asyncio.create_task(
            self._stream.start(), name="portfolio-market-stream"
        )

    def get_state(self, ticker: str):
        if self._stream is None:
            return None
        return self._stream.get_state(ticker)

    async def stop(self) -> None:
        if self._stream:
            await self._stream.stop()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass


# ---------------------------------------------------------------------------
# Last-alert tracker (for terminal display)
# ---------------------------------------------------------------------------

class _LastAlertTracker:
    def __init__(self) -> None:
        self._alerts: dict[str, tuple[str, float]] = {}

    async def on_portfolio_action(self, payload: dict) -> None:
        ticker = payload.get("ticker") or ""
        action = payload.get("action_type") or ""
        if ticker and action:
            self._alerts[ticker] = (action, asyncio.get_event_loop().time())

    def get(self, ticker: str) -> str:
        if ticker not in self._alerts:
            return "-"
        action, t = self._alerts[ticker]
        elapsed = int((asyncio.get_event_loop().time() - t) / 60)
        return f"{action} {elapsed}m ago"


# ---------------------------------------------------------------------------
# Terminal display
# ---------------------------------------------------------------------------

async def _display_loop(
    position_tracker,
    alert_tracker: _LastAlertTracker,
    account_snapshot: dict,
) -> None:
    while True:
        await asyncio.sleep(60)
        _print_table(position_tracker, alert_tracker, account_snapshot)


def _print_table(
    position_tracker,
    alert_tracker: _LastAlertTracker,
    account_snapshot: dict,
) -> None:
    positions = position_tracker.get_all_positions()
    now_et = datetime.now(ET).strftime("%H:%M:%S ET")

    equity = account_snapshot.get("equity", 0)
    cash = account_snapshot.get("cash", 0)
    pv = account_snapshot.get("portfolio_value", 0)

    print(f"\n{'='*74}")
    print(f"  Portfolio Monitor  {now_et}  |  Equity ${equity:,.0f}  Cash ${cash:,.0f}")
    print(f"{'='*74}")

    if not positions:
        print("  No open positions.")
    else:
        header = (
            f"  {'Ticker':<8} {'Entry':>8} {'Current':>8} "
            f"{'P&L%':>7} {'Days':>5}  {'Stop':>8}  Last Alert"
        )
        print(header)
        print(f"  {'-'*70}")
        for ticker, state in sorted(positions.items()):
            pnl_str = f"{state.unrealized_pnl_pct:+.2f}%"
            stop_str = f"${state.trailing_stop_price:,.2f}"
            alert_str = alert_tracker.get(ticker)
            print(
                f"  {ticker:<8} ${state.entry_price:>7,.2f} "
                f"${state.current_price:>7,.2f} "
                f"{pnl_str:>7} {state.days_held:>4}d "
                f"{stop_str:>9}  {alert_str}"
            )

    print(f"{'='*74}")


# ---------------------------------------------------------------------------
# --test mode
# ---------------------------------------------------------------------------

async def _run_test_mode(
    portfolio_feed,
    exit_engine,
    intel_agg,
    add_positions: list[tuple[str, float, float]],
) -> None:
    print("\n=== Portfolio Monitor Test Mode ===\n")

    positions = await portfolio_feed.get_positions()

    # Inject manually added positions
    for ticker, entry, qty in add_positions:
        positions.append({
            "ticker": ticker,
            "qty": qty,
            "avg_entry_price": entry,
            "current_price": entry,   # use entry as current (no live data yet)
            "market_value": entry * qty,
            "unrealized_pnl": 0.0,
            "unrealized_pnl_pct": 0.0,
            "side": "long",
            "days_held": 0,
            "pnl_history_7d": [],
        })

    if not positions:
        print("  No open positions found.")
        return

    header = f"  {'Ticker':<8} {'P&L%':>7}  Recommendation"
    print(header)
    print(f"  {'-'*50}")
    for pos in positions:
        ticker = pos.get("ticker", "")
        intel = intel_agg.get_ticker_intel(ticker)
        rec = exit_engine.evaluate(
            pos,
            emergency_flag=intel.get("emergency_flag", False),
            sentiment_score=intel.get("sentiment_score", 0.0),
        )
        pnl = pos.get("unrealized_pnl_pct", 0)
        print(
            f"  {ticker:<8} {pnl:>+6.2f}%  "
            f"[{rec.action.value}] {rec.reason}"
        )

    print()


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------

async def _shutdown(
    modules_to_stop: list,
    dynamic_stream: _DynamicStreamManager,
    tasks: list[asyncio.Task],
) -> None:
    logger.info("Shutting down portfolio monitor…")
    for mod in reversed(modules_to_stop):
        try:
            stop = getattr(mod, "stop", None)
            if stop:
                await stop()
        except Exception:
            pass
    await dynamic_stream.stop()
    for t in tasks:
        t.cancel()
        try:
            await t
        except (asyncio.CancelledError, Exception):
            pass
    logger.info("Portfolio monitor stopped.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    args = _parse_args()
    paper = not args.live
    no_sms = args.no_sms

    # Parse manually added positions
    extra_positions: list[tuple[str, float, float]] = []
    for raw in args.add_position:
        ticker, entry_str, qty_str = raw
        try:
            extra_positions.append((ticker.upper(), float(entry_str), float(qty_str)))
        except ValueError:
            print(f"ERROR: Invalid --add-position args: {raw}")
            sys.exit(1)

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------
    from config import Config
    config = Config()

    if args.live:
        config.alpaca_paper_trading = False

    if not config.alpaca_api_key or not config.alpaca_secret_key:
        print("ERROR: ALPACA_API_KEY and ALPACA_SECRET_KEY are required.")
        sys.exit(1)

    mode_tag = "PAPER" if paper else "LIVE [!]"
    print(f"\n{'='*60}")
    print(f"  StockSentinel Portfolio Monitor  [{mode_tag}]")
    print(f"  SMS: {'disabled (console)' if no_sms else 'enabled via Twilio'}")
    if extra_positions:
        for t, e, q in extra_positions:
            print(f"  Manual position: {t} @ ${e:.2f} x {q:.0f}")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------
    # (a) DB
    # ------------------------------------------------------------------
    from core.db import _ENGINE  # noqa: F401

    # ------------------------------------------------------------------
    # (b) EventBus
    # ------------------------------------------------------------------
    from core.event_bus import EventBus, TOPIC_PORTFOLIO_ACTION, TOPIC_PORTFOLIO_SNAPSHOT
    bus = EventBus()

    # ------------------------------------------------------------------
    # Last-alert tracker (subscribes before other modules)
    # ------------------------------------------------------------------
    alert_tracker = _LastAlertTracker()
    bus.subscribe(
        TOPIC_PORTFOLIO_ACTION, alert_tracker.on_portfolio_action, name="AlertTracker"
    )

    # ------------------------------------------------------------------
    # (c) AlertManager
    # ------------------------------------------------------------------
    from calibration.platt_calibrator import ProbabilityCalibrator
    from calibration.kelly_sizer import KellySizer
    from core.alert_manager import AlertManager

    calibrator = ProbabilityCalibrator()
    await calibrator.start()

    kelly_sizer = KellySizer(config)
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
    # (d) PortfolioFeed
    # ------------------------------------------------------------------
    from data.portfolio_feed import PortfolioFeed
    portfolio_feed = PortfolioFeed(config=config, bus=bus)
    await portfolio_feed.start()

    # ------------------------------------------------------------------
    # Dynamic stream manager (starts empty, updated on first snapshot)
    # ------------------------------------------------------------------
    dynamic_stream = _DynamicStreamManager(bus)

    # ------------------------------------------------------------------
    # (e) PositionTracker
    # ------------------------------------------------------------------
    from portfolio.position_tracker import PositionTracker
    position_tracker = PositionTracker(
        config=config,
        bus=bus,
        stream=dynamic_stream,  # type: ignore[arg-type]
    )
    await position_tracker.start()

    # ------------------------------------------------------------------
    # (f) ExitStrategyEngine
    # ------------------------------------------------------------------
    from portfolio.exit_strategy import ExitStrategyEngine
    exit_engine = ExitStrategyEngine()

    # ------------------------------------------------------------------
    # (h) IntelAggregator — before intelligence modules so it's ready
    # ------------------------------------------------------------------
    from intelligence.intel_aggregator import IntelAggregator
    intel_agg = IntelAggregator(config=config, bus=bus)
    await intel_agg.start()

    # ------------------------------------------------------------------
    # (g) ActionRecommender
    # ------------------------------------------------------------------
    from portfolio.action_recommender import ActionRecommender
    action_recommender = ActionRecommender(
        config=config,
        bus=bus,
        engine=exit_engine,
        intel=intel_agg,
    )
    await action_recommender.start()

    # ------------------------------------------------------------------
    # (i) Intelligence modules
    # ------------------------------------------------------------------
    from intelligence.news_fetcher import NewsFetcher
    news_fetcher = NewsFetcher(config=config, bus=bus)
    await news_fetcher.start()

    from intelligence.gdelt_monitor import GDELTMonitor
    gdelt_monitor = GDELTMonitor(config=config, bus=bus)
    await gdelt_monitor.start()

    from intelligence.trump_tracker import TrumpTracker
    trump_tracker = TrumpTracker(config=config, bus=bus)
    await trump_tracker.start()

    from intelligence.finbert_analyzer import FinBERTAnalyzer
    finbert = FinBERTAnalyzer(config=config, bus=bus)
    await finbert.start()

    # ------------------------------------------------------------------
    # (j) SocialMonitor
    # ------------------------------------------------------------------
    from intelligence.social_monitor import SocialMonitor
    social_monitor = SocialMonitor(config=config, bus=bus)
    await social_monitor.start()

    # ------------------------------------------------------------------
    # Wire manual positions into PositionTracker
    # ------------------------------------------------------------------
    for ticker, entry_price, qty in extra_positions:
        synthetic_pos = {
            "ticker": ticker,
            "qty": qty,
            "avg_entry_price": entry_price,
            "current_price": entry_price,
            "market_value": entry_price * qty,
            "unrealized_pnl": 0.0,
            "unrealized_pnl_pct": 0.0,
            "side": "long",
            "days_held": 0,
            "pnl_history_7d": [],
        }
        position_tracker._update_position(synthetic_pos)
        logger.info("Injected manual position: %s @ $%.2f x %.0f", ticker, entry_price, qty)

    # ------------------------------------------------------------------
    # Wire portfolio snapshot to dynamic stream updater
    # ------------------------------------------------------------------
    async def _on_snapshot_for_stream(payload: dict) -> None:
        positions = payload.get("positions") or []
        tickers = [p["ticker"] for p in positions if p.get("ticker")]
        for t, _, _ in extra_positions:
            if t not in tickers:
                tickers.append(t)
        await dynamic_stream.update(tickers)

        # Also cache account info for display
        _account_cache.update(payload.get("account") or {})

    _account_cache: dict = {}
    bus.subscribe(
        TOPIC_PORTFOLIO_SNAPSHOT, _on_snapshot_for_stream, name="DynamicStreamWatcher"
    )

    # ------------------------------------------------------------------
    # --test mode
    # ------------------------------------------------------------------
    if args.test:
        await _run_test_mode(portfolio_feed, exit_engine, intel_agg, extra_positions)
        await _shutdown(
            [social_monitor, finbert, trump_tracker, gdelt_monitor, news_fetcher,
             action_recommender, intel_agg, position_tracker, portfolio_feed,
             alert_manager],
            dynamic_stream, [],
        )
        return

    # ------------------------------------------------------------------
    # Terminal display task
    # ------------------------------------------------------------------
    display_task = asyncio.create_task(
        _display_loop(position_tracker, alert_tracker, _account_cache),
        name="portfolio-display",
    )

    # ------------------------------------------------------------------
    # Graceful shutdown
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
        signal.signal(signal.SIGTERM, _request_shutdown)
        signal.signal(signal.SIGINT, _request_shutdown)

    logger.info("Portfolio monitor running.  Press Ctrl+C to stop.")
    await shutdown_event.wait()

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------
    await _shutdown(
        modules_to_stop=[
            social_monitor, finbert, trump_tracker, gdelt_monitor, news_fetcher,
            action_recommender, intel_agg, position_tracker, portfolio_feed,
            alert_manager,
        ],
        dynamic_stream=dynamic_stream,
        tasks=[display_task],
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
