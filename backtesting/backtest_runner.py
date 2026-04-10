"""
backtesting/backtest_runner.py — Backtrader-based signal replay.

Replays historical signals from signals_log against Alpaca price data
and computes performance metrics.

CLI:
  python backtesting/backtest_runner.py --from 2025-01-01 --to 2025-12-31 --min-score 7
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import backtrader as bt
import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

import os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from config import Config
from core.db import SignalLog, _ENGINE

logger = logging.getLogger(__name__)

_TRADE_LOG_CSV = Path("backtest_trades.csv")
_EQUITY_CURVE_PNG = Path("equity_curve.png")
_STARTING_CASH = 10_000.0


# ---------------------------------------------------------------------------
# Signal loader
# ---------------------------------------------------------------------------

def _load_signals(
    start: date,
    end: date,
    min_score: int,
) -> list[dict]:
    """Load signals from DB that pass the score filter and fall in the date range."""
    with Session(_ENGINE) as session:
        rows = session.scalars(
            select(SignalLog)
            .where(
                SignalLog.timestamp >= datetime(start.year, start.month, start.day, tzinfo=timezone.utc),
                SignalLog.timestamp <= datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=timezone.utc),
                SignalLog.calibrated_score_1_10 >= min_score,
            )
            .order_by(SignalLog.timestamp)
        ).all()

    signals = []
    for r in rows:
        action_str = (r.action or "").upper()
        direction = "LONG" if "LONG" in action_str or "BUY" in action_str else "SHORT"
        signals.append({
            "id": r.id,
            "timestamp": r.timestamp,
            "ticker": r.ticker,
            "direction": direction,
            "price": float(r.price or 0),
            "score": int(r.calibrated_score_1_10 or 0),
            "kelly": float(r.kelly_fraction or 0.05),
        })

    logger.info(
        "Loaded %d signals (score >= %d) from %s to %s.", len(signals), min_score, start, end
    )
    return signals


# ---------------------------------------------------------------------------
# Backtrader data feed adapter
# ---------------------------------------------------------------------------

async def _fetch_price_feed(
    tickers: list[str],
    start: date,
    end: date,
    config: Config,
) -> dict[str, pd.DataFrame]:
    """Fetch daily OHLCV for all unique tickers in the signal set."""
    from data.historical_loader import HistoricalLoader
    loader = HistoricalLoader(config)

    days_needed = (end - start).days + 30  # buffer for indicator warm-up
    feeds: dict[str, pd.DataFrame] = {}

    for ticker in tickers:
        try:
            df = await loader.get_daily_bars(ticker, days=days_needed)
            if not df.empty:
                feeds[ticker] = df
        except Exception:
            logger.warning("Could not fetch price data for %s.", ticker)

    return feeds


class _PandasData(bt.feeds.PandasData):
    params = (
        ("datetime", None),
        ("open", "open"),
        ("high", "high"),
        ("low", "low"),
        ("close", "close"),
        ("volume", "volume"),
        ("openinterest", -1),
    )


# ---------------------------------------------------------------------------
# Backtrader strategy
# ---------------------------------------------------------------------------

class SignalReplayStrategy(bt.Strategy):
    """
    Replays pre-computed signals.  Each signal opens a position sized
    by its Kelly fraction.  Positions are closed at +5 % gain, -8 % loss,
    or after 30 calendar days — whichever comes first.
    """
    params = dict(
        signals=None,         # list[dict] injected externally
        stop_loss=0.08,
        take_profit=0.05,
        max_hold_bars=30,     # trading days
    )

    def __init__(self) -> None:
        self._signals: list[dict] = self.params.signals or []
        self._signal_idx = 0
        self._trades: list[dict] = []
        self._open_orders: dict[str, dict] = {}  # ticker → {entry_date, price, direction, bar_count}

    def next(self) -> None:
        current_date = self.data.datetime.date(0)

        # Process any signals whose timestamp <= current bar date
        while self._signal_idx < len(self._signals):
            sig = self._signals[self._signal_idx]
            sig_date = sig["timestamp"].date() if isinstance(sig["timestamp"], datetime) else sig["timestamp"]
            if sig_date > current_date:
                break
            self._signal_idx += 1

            ticker = sig["ticker"]
            # Check if we already have this ticker loaded as a data feed
            data_feed = None
            for d in self.datas:
                if d._name == ticker:
                    data_feed = d
                    break
            if data_feed is None:
                continue

            # Skip if already in a position for this ticker
            pos = self.getposition(data_feed)
            if pos.size != 0:
                continue

            # Size by Kelly fraction (of current portfolio value)
            portfolio_val = self.broker.getvalue()
            alloc = portfolio_val * min(sig["kelly"], 0.25)
            price = data_feed.close[0]
            if price <= 0:
                continue
            size = int(alloc / price)
            if size <= 0:
                continue

            if sig["direction"] == "LONG":
                self.buy(data=data_feed, size=size)
            else:
                self.sell(data=data_feed, size=size)

            self._open_orders[ticker] = {
                "entry_date": current_date,
                "entry_price": price,
                "direction": sig["direction"],
                "size": size,
                "bar_count": 0,
                "score": sig["score"],
            }

        # Manage open positions
        for ticker in list(self._open_orders):
            order = self._open_orders[ticker]
            order["bar_count"] += 1

            data_feed = None
            for d in self.datas:
                if d._name == ticker:
                    data_feed = d
                    break
            if data_feed is None:
                continue

            current_price = data_feed.close[0]
            entry_price = order["entry_price"]
            if entry_price <= 0:
                continue

            if order["direction"] == "LONG":
                pnl_pct = (current_price - entry_price) / entry_price
            else:
                pnl_pct = (entry_price - current_price) / entry_price

            should_close = (
                pnl_pct >= self.params.take_profit
                or pnl_pct <= -self.params.stop_loss
                or order["bar_count"] >= self.params.max_hold_bars
            )

            if should_close:
                pos = self.getposition(data_feed)
                self.close(data=data_feed)

                reason = "take_profit" if pnl_pct >= self.params.take_profit \
                    else "stop_loss" if pnl_pct <= -self.params.stop_loss \
                    else "max_hold"

                self._trades.append({
                    "ticker": ticker,
                    "direction": order["direction"],
                    "entry_date": str(order["entry_date"]),
                    "exit_date": str(current_date),
                    "entry_price": round(entry_price, 4),
                    "exit_price": round(current_price, 4),
                    "pnl_pct": round(pnl_pct * 100, 3),
                    "bars_held": order["bar_count"],
                    "exit_reason": reason,
                    "score": order["score"],
                })
                del self._open_orders[ticker]

    def get_trades(self) -> list[dict]:
        return self._trades


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class BacktestRunner:
    """
    Orchestrates the full backtest: load signals, fetch data, run
    Backtrader, compute statistics, save outputs.
    """

    def __init__(self, config: Config) -> None:
        self._config = config

    async def run(
        self,
        start: date,
        end: date,
        min_score: int = 7,
    ) -> dict[str, Any]:
        signals = _load_signals(start, end, min_score)
        if not signals:
            print("No signals matched the criteria.")
            return {}

        tickers = sorted({s["ticker"] for s in signals})
        print(f"Fetching price data for {len(tickers)} tickers…")
        feeds = await _fetch_price_feed(tickers, start, end, self._config)
        if not feeds:
            print("No price data available.")
            return {}

        # Build Backtrader Cerebro
        cerebro = bt.Cerebro()
        cerebro.broker.setcash(_STARTING_CASH)
        cerebro.broker.setcommission(commission=0.0)

        for ticker, df in feeds.items():
            if df.empty:
                continue
            feed = _PandasData(dataname=df, name=ticker)
            cerebro.adddata(feed)

        cerebro.addstrategy(SignalReplayStrategy, signals=signals)
        cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe", riskfreerate=0.05)
        cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
        cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")

        print("Running backtest…")
        results = cerebro.run()
        strat = results[0]

        # Gather results
        trades = strat.get_trades()
        final_value = cerebro.broker.getvalue()
        total_return = (final_value - _STARTING_CASH) / _STARTING_CASH * 100

        sharpe_val = strat.analyzers.sharpe.get_analysis().get("sharperatio")
        dd_analysis = strat.analyzers.drawdown.get_analysis()
        max_dd = dd_analysis.get("max", {}).get("drawdown", 0)

        wins = sum(1 for t in trades if t["pnl_pct"] > 0)
        total = len(trades) or 1
        win_rate = wins / total * 100

        stats = {
            "start": str(start),
            "end": str(end),
            "min_score": min_score,
            "total_signals": len(signals),
            "trades_executed": len(trades),
            "total_return_pct": round(total_return, 2),
            "sharpe_ratio": round(sharpe_val, 4) if sharpe_val else None,
            "max_drawdown_pct": round(max_dd, 2),
            "win_rate_pct": round(win_rate, 1),
            "final_portfolio_value": round(final_value, 2),
        }

        self._print_summary(stats, trades)
        self._save_trade_log(trades)
        self._save_equity_curve(cerebro)

        # Win rate by score bucket
        self._print_score_buckets(trades)

        return stats

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _print_summary(stats: dict, trades: list[dict]) -> None:
        print(f"\n{'='*50}")
        print("  BACKTEST SUMMARY")
        print(f"{'='*50}")
        for k, v in stats.items():
            print(f"  {k:<25} {v}")
        print(f"{'='*50}")

    @staticmethod
    def _save_trade_log(trades: list[dict]) -> None:
        if not trades:
            return
        with open(_TRADE_LOG_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=trades[0].keys())
            writer.writeheader()
            writer.writerows(trades)
        print(f"Trade log saved to {_TRADE_LOG_CSV}")

    @staticmethod
    def _save_equity_curve(cerebro) -> None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            fig = cerebro.plot(style="candlestick", iplot=False, volume=False)[0][0]
            fig.savefig(str(_EQUITY_CURVE_PNG), dpi=100, bbox_inches="tight")
            import matplotlib.pyplot as plt
            plt.close("all")
            print(f"Equity curve saved to {_EQUITY_CURVE_PNG}")
        except Exception:
            logger.debug("Could not save equity curve plot.", exc_info=True)
            print("(Equity curve plot skipped — matplotlib issue.)")

    @staticmethod
    def _print_score_buckets(trades: list[dict]) -> None:
        if not trades:
            return

        buckets = {"1-3": [0, 0], "4-6": [0, 0], "7-8": [0, 0], "9-10": [0, 0]}
        for t in trades:
            score = t.get("score", 0)
            if score <= 3:
                b = "1-3"
            elif score <= 6:
                b = "4-6"
            elif score <= 8:
                b = "7-8"
            else:
                b = "9-10"
            buckets[b][1] += 1
            if t["pnl_pct"] > 0:
                buckets[b][0] += 1

        print(f"\n  Win Rate by Score Bucket:")
        print(f"  {'Bucket':<10} {'Wins':>6} {'Total':>6} {'Rate':>8}")
        print(f"  {'-'*34}")
        for bucket, (w, total) in buckets.items():
            rate = (w / total * 100) if total > 0 else 0
            print(f"  {bucket:<10} {w:>6} {total:>6} {rate:>7.1f}%")
        print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="StockSentinel backtester.")
    p.add_argument("--from", dest="start", required=True, help="Start date YYYY-MM-DD")
    p.add_argument("--to", dest="end", required=True, help="End date YYYY-MM-DD")
    p.add_argument("--min-score", type=int, default=7, help="Minimum signal score (default: 7)")
    return p.parse_args()


async def _main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    args = _parse_args()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    config = Config()
    runner = BacktestRunner(config)
    await runner.run(start, end, min_score=args.min_score)


if __name__ == "__main__":
    asyncio.run(_main())
