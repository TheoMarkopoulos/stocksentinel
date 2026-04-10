"""
signals/pairs_arbitrage.py — Statistical pairs arbitrage scanner.

For each configured pair (A, B):
  - Verifies cointegration via ADF test on log-spread at startup and weekly
  - Computes a z-score every 60 seconds using stable historical statistics
  - Publishes TOPIC_ARBITRAGE signals when |z| > 2.0 (entry) or |z| < 0.5 (close)
"""
from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from config import Config
from core.event_bus import TOPIC_ARBITRAGE, EventBus
from data.historical_loader import HistoricalLoader

if TYPE_CHECKING:
    from data.market_stream import MarketStreamModule

logger = logging.getLogger(__name__)

# ---- tunables ---------------------------------------------------------------
_ADF_PVALUE_THRESHOLD = 0.10
_HISTORY_DAYS = 90
_ZSCORE_ENTRY_THRESHOLD = 2.0
_ZSCORE_CLOSE_THRESHOLD = 0.5
_STRENGTH_DIVISOR = 2.0
_STRENGTH_CAP = 2.0
_RETEST_DAYS = 7
_MIN_COMMON_BARS = 30
_SPREAD_BUFFER_LEN = 50   # recent live spread observations (diagnostic only)


# ---------------------------------------------------------------------------
# Per-pair state
# ---------------------------------------------------------------------------

@dataclass
class _PairState:
    ticker_a: str
    ticker_b: str
    hedge_ratio: float              # β from OLS: log(A) = β·log(B) + α
    spread_mean: float              # mean of log-spread over _HISTORY_DAYS daily bars
    spread_std: float               # std  of log-spread over _HISTORY_DAYS daily bars
    last_test_date: date
    cointegrated: bool = True
    # rolling buffer of recent live spread values (informational; stats use hist)
    spread_recent: deque[float] = field(
        default_factory=lambda: deque(maxlen=_SPREAD_BUFFER_LEN)
    )


# ---------------------------------------------------------------------------
# Pure helpers (module-level for testability)
# ---------------------------------------------------------------------------

def run_cointegration(
    prices_a: np.ndarray,
    prices_b: np.ndarray,
) -> tuple[float, float, float, float]:
    """
    Fit OLS hedge ratio and run ADF on the log-spread.

    Returns
    -------
    (p_value, hedge_ratio, spread_mean, spread_std)
    """
    log_a = np.log(prices_a)
    log_b = np.log(prices_b)

    beta, _ = np.polyfit(log_b, log_a, 1)
    spread = log_a - beta * log_b

    adf_result = adfuller(spread, autolag="AIC")
    p_value = float(adf_result[1])

    return p_value, float(beta), float(spread.mean()), float(spread.std(ddof=1))


def compute_zscore(
    price_a: float,
    price_b: float,
    hedge_ratio: float,
    spread_mean: float,
    spread_std: float,
) -> float:
    """Z-score of the current log-spread vs its historical distribution."""
    if spread_std < 1e-10:
        return 0.0
    spread = np.log(price_a) - hedge_ratio * np.log(price_b)
    return (spread - spread_mean) / spread_std


def expected_reversion_pct(z_score: float, spread_std: float) -> float:
    """
    Approximate % price move needed to revert to spread mean.
    Derived from the log-spread distance: exp(|z| · σ) − 1.
    """
    return (np.exp(abs(z_score) * spread_std) - 1.0) * 100.0


def build_signal_payload(
    state: _PairState,
    z_score: float,
    direction: str,
    price_a: float,
    price_b: float,
    timestamp: str,
) -> dict:
    strength = min(abs(z_score) / _STRENGTH_DIVISOR, _STRENGTH_CAP)
    if direction == "CLOSE":
        ticker_long, ticker_short = state.ticker_a, state.ticker_b
        rev_pct = 0.0
        strength = 0.0
    elif direction == "LONG_A_SHORT_B":
        ticker_long, ticker_short = state.ticker_a, state.ticker_b
        rev_pct = expected_reversion_pct(z_score, state.spread_std)
    else:  # SHORT_A_LONG_B
        ticker_long, ticker_short = state.ticker_b, state.ticker_a
        rev_pct = expected_reversion_pct(z_score, state.spread_std)

    return {
        "type": "PAIRS_ARBITRAGE",
        "ticker_long": ticker_long,
        "ticker_short": ticker_short,
        "ticker_a": state.ticker_a,
        "ticker_b": state.ticker_b,
        "spread_zscore": round(z_score, 4),
        "hedge_ratio": round(state.hedge_ratio, 6),
        "direction": direction,
        "expected_reversion_pct": round(rev_pct, 4),
        "strength": round(strength, 4),
        "timestamp": timestamp,
    }


# ---------------------------------------------------------------------------
# PairsArbitrageScanner
# ---------------------------------------------------------------------------

class PairsArbitrageScanner:
    """
    Scans configured pairs for statistical arbitrage opportunities.

    Startup  : ADF cointegration test on 90 days of daily closes.
    Runtime  : z-score check every `poll_interval_seconds` seconds.
    Weekly   : Re-runs ADF to re-validate cointegration.
    """

    def __init__(
        self,
        config: Config,
        bus: EventBus,
        loader: HistoricalLoader,
        stream: "MarketStreamModule",
        poll_interval_seconds: int = 60,
    ) -> None:
        self._config = config
        self._bus = bus
        self._loader = loader
        self._stream = stream
        self._poll_interval = poll_interval_seconds
        self._pairs: dict[tuple[str, str], _PairState] = {}
        self._running = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        await self._initialize_pairs()
        self._running = True
        asyncio.create_task(self._run_loop(), name="pairs-arb-loop")
        logger.info(
            "PairsArbitrageScanner started — %d active pairs.", len(self._pairs)
        )

    async def stop(self) -> None:
        self._running = False

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    async def _initialize_pairs(self) -> None:
        for ticker_a, ticker_b in self._config.pairs_list:
            await self._test_and_register_pair(ticker_a, ticker_b, initial=True)

    async def _test_and_register_pair(
        self, ticker_a: str, ticker_b: str, initial: bool = False
    ) -> None:
        """Fetch history, run ADF, register or update the pair state."""
        try:
            df_a = await self._loader.get_daily_bars(ticker_a, days=_HISTORY_DAYS)
            df_b = await self._loader.get_daily_bars(ticker_b, days=_HISTORY_DAYS)
        except Exception as exc:
            logger.warning(
                "Failed to fetch history for (%s, %s): %s", ticker_a, ticker_b, exc
            )
            return

        # Align on common trading dates
        combined = (
            df_a[["close"]]
            .rename(columns={"close": "a"})
            .join(df_b[["close"]].rename(columns={"close": "b"}), how="inner")
            .dropna()
        )

        if len(combined) < _MIN_COMMON_BARS:
            logger.warning(
                "(%s, %s): only %d common bars — skipping.",
                ticker_a, ticker_b, len(combined),
            )
            return

        prices_a = combined["a"].to_numpy(dtype=float)
        prices_b = combined["b"].to_numpy(dtype=float)

        p_value, hedge_ratio, spread_mean, spread_std = run_cointegration(
            prices_a, prices_b
        )

        key = (ticker_a, ticker_b)
        test_date = date.today()

        if p_value < _ADF_PVALUE_THRESHOLD:
            logger.info(
                "COINTEGRATED  (%s/%s) p=%.4f  β=%.4f  μ=%.6f  σ=%.6f",
                ticker_a, ticker_b, p_value, hedge_ratio, spread_mean, spread_std,
            )
            if key in self._pairs:
                # Update existing stats, preserve recent buffer
                s = self._pairs[key]
                s.hedge_ratio = hedge_ratio
                s.spread_mean = spread_mean
                s.spread_std = spread_std
                s.last_test_date = test_date
                s.cointegrated = True
            else:
                self._pairs[key] = _PairState(
                    ticker_a=ticker_a,
                    ticker_b=ticker_b,
                    hedge_ratio=hedge_ratio,
                    spread_mean=spread_mean,
                    spread_std=spread_std,
                    last_test_date=test_date,
                )
        else:
            logger.info(
                "NOT cointegrated (%s/%s) p=%.4f — %s.",
                ticker_a, ticker_b, p_value,
                "excluding" if initial else "deactivating",
            )
            if key in self._pairs:
                self._pairs[key].cointegrated = False
                self._pairs[key].last_test_date = test_date

    # ------------------------------------------------------------------
    # Runtime loop
    # ------------------------------------------------------------------

    async def _run_loop(self) -> None:
        while self._running:
            await asyncio.sleep(self._poll_interval)
            today = date.today()
            for key, state in list(self._pairs.items()):
                # Weekly re-test
                if (today - state.last_test_date).days >= _RETEST_DAYS:
                    logger.info(
                        "Re-testing cointegration for (%s, %s)…",
                        state.ticker_a, state.ticker_b,
                    )
                    await self._test_and_register_pair(
                        state.ticker_a, state.ticker_b, initial=False
                    )

                if not state.cointegrated:
                    continue

                await self._process_pair(state)

    # ------------------------------------------------------------------
    # Signal generation
    # ------------------------------------------------------------------

    async def _process_pair(self, state: _PairState) -> None:
        price_a = self._get_latest_price(state.ticker_a)
        price_b = self._get_latest_price(state.ticker_b)

        if price_a is None or price_b is None:
            logger.debug(
                "No live price for (%s, %s) — skipping.", state.ticker_a, state.ticker_b
            )
            return

        z_score = compute_zscore(
            price_a, price_b, state.hedge_ratio, state.spread_mean, state.spread_std
        )
        state.spread_recent.append(
            np.log(price_a) - state.hedge_ratio * np.log(price_b)
        )

        timestamp = datetime.now(timezone.utc).isoformat()

        if z_score < -_ZSCORE_ENTRY_THRESHOLD:
            direction = "LONG_A_SHORT_B"
        elif z_score > _ZSCORE_ENTRY_THRESHOLD:
            direction = "SHORT_A_LONG_B"
        elif abs(z_score) < _ZSCORE_CLOSE_THRESHOLD:
            direction = "CLOSE"
        else:
            return  # neutral band — no signal

        payload = build_signal_payload(
            state, z_score, direction, price_a, price_b, timestamp
        )
        await self._bus.publish(TOPIC_ARBITRAGE, payload)

        logger.info(
            "PAIRS_ARB %-15s (%s/%s) z=%.3f",
            direction, state.ticker_a, state.ticker_b, z_score,
        )

    # ------------------------------------------------------------------
    # Price reader
    # ------------------------------------------------------------------

    def _get_latest_price(self, ticker: str) -> float | None:
        """Read most-recent close from the market stream's per-symbol state."""
        sym_state = self._stream.get_state(ticker)
        if sym_state is None or not sym_state.ohlcv_1m:
            return None
        return float(sym_state.ohlcv_1m[-1]["close"])
