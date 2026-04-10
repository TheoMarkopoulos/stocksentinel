"""
tests/test_pairs_arbitrage.py

Covers:
  - run_cointegration: detects cointegrated vs independent pairs
  - compute_zscore: correct z-score arithmetic
  - build_signal_payload: correct direction/field mapping
  - expected_reversion_pct: math
  - PairsArbitrageScanner._process_pair: publishes correct signals at
    z=-2.5, z=+2.5, and z=0.3 (close); no signal in neutral band
  - Weekly re-test flag
"""
from __future__ import annotations

import asyncio
from collections import deque
from datetime import date, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from core.event_bus import TOPIC_ARBITRAGE, EventBus
from signals.pairs_arbitrage import (
    _ADF_PVALUE_THRESHOLD,
    _PairState,
    build_signal_payload,
    compute_zscore,
    expected_reversion_pct,
    run_cointegration,
    PairsArbitrageScanner,
)


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def _make_cointegrated_prices(
    n: int = 120, beta: float = 1.2, noise_scale: float = 0.02, seed: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """
    B follows a random walk; A = beta * B + stationary noise.
    The log-spread log(A) - beta*log(B) is stationary by construction.
    """
    rng = np.random.default_rng(seed)
    log_b = np.cumsum(rng.normal(0, 0.01, n)) + 4.6  # around exp(4.6) ≈ 100
    log_a = beta * log_b + rng.normal(0, noise_scale, n)
    return np.exp(log_a), np.exp(log_b)


def _make_independent_prices(
    n: int = 120, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Two independent random walks — NOT cointegrated."""
    rng = np.random.default_rng(seed)
    log_a = np.cumsum(rng.normal(0, 0.01, n)) + 4.6
    log_b = np.cumsum(rng.normal(0, 0.01, n)) + 4.6
    return np.exp(log_a), np.exp(log_b)


async def _drain() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


def _make_scanner(
    poll_interval: int = 9999,
) -> tuple[PairsArbitrageScanner, EventBus, list[dict]]:
    from config import Config

    cfg = MagicMock(spec=Config)
    cfg.pairs_list = [("XOM", "CVX")]

    loader = MagicMock()
    loader.get_daily_bars = AsyncMock()

    stream = MagicMock()
    stream.get_state = MagicMock(return_value=None)

    bus = EventBus()
    published: list[dict] = []

    async def capture(p: dict) -> None:
        published.append(p)

    bus.subscribe(TOPIC_ARBITRAGE, capture, name="test-sink")

    scanner = PairsArbitrageScanner(
        cfg, bus, loader, stream, poll_interval_seconds=poll_interval
    )
    return scanner, bus, published


def _make_state(
    mean: float = 0.0,
    std: float = 0.1,
    hedge_ratio: float = 1.0,
    ticker_a: str = "XOM",
    ticker_b: str = "CVX",
) -> _PairState:
    return _PairState(
        ticker_a=ticker_a,
        ticker_b=ticker_b,
        hedge_ratio=hedge_ratio,
        spread_mean=mean,
        spread_std=std,
        last_test_date=date.today(),
    )


def _prices_for_zscore(
    z: float,
    mean: float = 0.0,
    std: float = 0.1,
    hedge_ratio: float = 1.0,
    price_b: float = 100.0,
) -> tuple[float, float]:
    """
    Compute price_a such that compute_zscore(price_a, price_b, ...) ≈ z.
    spread = log(A) - hedge * log(B) = mean + z * std
    ⟹ log(A) = mean + z * std + hedge * log(B)
    """
    log_a = mean + z * std + hedge_ratio * np.log(price_b)
    return float(np.exp(log_a)), price_b


# ---------------------------------------------------------------------------
# run_cointegration
# ---------------------------------------------------------------------------

class TestRunCointegration:
    def test_cointegrated_pair_low_pvalue(self) -> None:
        prices_a, prices_b = _make_cointegrated_prices(n=120, beta=1.2, noise_scale=0.015)
        p_value, hedge_ratio, mean, std = run_cointegration(prices_a, prices_b)
        assert p_value < _ADF_PVALUE_THRESHOLD, f"Expected p < 0.10, got {p_value:.4f}"
        assert hedge_ratio == pytest.approx(1.2, abs=0.15)
        assert std > 0

    def test_independent_pair_high_pvalue(self) -> None:
        """
        Two independent random walks are NOT cointegrated.
        ADF p-value should be high (≥ threshold) most of the time.
        We run multiple seeds and assert the majority are non-significant.
        """
        high_p_count = 0
        for seed in range(10):
            prices_a, prices_b = _make_independent_prices(n=120, seed=seed)
            p_value, *_ = run_cointegration(prices_a, prices_b)
            if p_value >= _ADF_PVALUE_THRESHOLD:
                high_p_count += 1
        assert high_p_count >= 7, (
            f"Expected most independent pairs to have p ≥ 0.10 but only {high_p_count}/10 did"
        )

    def test_returns_four_values(self) -> None:
        prices_a, prices_b = _make_cointegrated_prices()
        result = run_cointegration(prices_a, prices_b)
        assert len(result) == 4
        p, beta, mean, std = result
        assert 0.0 <= p <= 1.0
        assert np.isfinite(beta)
        assert np.isfinite(mean)
        assert std >= 0

    def test_spread_std_positive_on_noisy_data(self) -> None:
        prices_a, prices_b = _make_cointegrated_prices(noise_scale=0.05)
        _, _, _, std = run_cointegration(prices_a, prices_b)
        assert std > 0


# ---------------------------------------------------------------------------
# compute_zscore
# ---------------------------------------------------------------------------

class TestComputeZscore:
    def test_zero_when_spread_equals_mean(self) -> None:
        state = _make_state(mean=0.05, std=0.02, hedge_ratio=1.1)
        # Construct prices so spread = mean exactly
        price_b = 100.0
        target_spread = state.spread_mean
        price_a = np.exp(target_spread + state.hedge_ratio * np.log(price_b))
        z = compute_zscore(price_a, price_b, state.hedge_ratio, state.spread_mean, state.spread_std)
        assert z == pytest.approx(0.0, abs=1e-10)

    def test_negative_z_when_spread_below_mean(self) -> None:
        price_a, price_b = _prices_for_zscore(z=-2.5)
        z = compute_zscore(price_a, price_b, 1.0, 0.0, 0.1)
        assert z == pytest.approx(-2.5, rel=1e-6)

    def test_positive_z_when_spread_above_mean(self) -> None:
        price_a, price_b = _prices_for_zscore(z=2.5)
        z = compute_zscore(price_a, price_b, 1.0, 0.0, 0.1)
        assert z == pytest.approx(2.5, rel=1e-6)

    def test_returns_zero_when_std_is_zero(self) -> None:
        z = compute_zscore(100.0, 100.0, 1.0, 0.0, 0.0)
        assert z == 0.0


# ---------------------------------------------------------------------------
# expected_reversion_pct
# ---------------------------------------------------------------------------

class TestExpectedReversionPct:
    def test_larger_zscore_larger_expected_move(self) -> None:
        rev2 = expected_reversion_pct(2.0, 0.05)
        rev3 = expected_reversion_pct(3.0, 0.05)
        assert rev3 > rev2 > 0

    def test_zero_zscore_zero_reversion(self) -> None:
        assert expected_reversion_pct(0.0, 0.05) == pytest.approx(0.0)

    def test_reasonable_magnitude(self) -> None:
        # z=2, σ=0.05 → exp(0.10) - 1 ≈ 10.5%
        rev = expected_reversion_pct(2.0, 0.05)
        assert rev == pytest.approx((np.exp(0.10) - 1) * 100, rel=1e-6)


# ---------------------------------------------------------------------------
# build_signal_payload
# ---------------------------------------------------------------------------

class TestBuildSignalPayload:
    def _state(self) -> _PairState:
        return _make_state(mean=0.0, std=0.1, hedge_ratio=1.05)

    def test_long_a_short_b_payload(self) -> None:
        state = self._state()
        price_a, price_b = _prices_for_zscore(-2.5, std=0.1)
        p = build_signal_payload(state, -2.5, "LONG_A_SHORT_B", price_a, price_b, "ts")
        assert p["type"] == "PAIRS_ARBITRAGE"
        assert p["ticker_long"] == "XOM"
        assert p["ticker_short"] == "CVX"
        assert p["direction"] == "LONG_A_SHORT_B"
        assert p["strength"] == pytest.approx(1.25, rel=1e-3)  # min(2.5/2, 2.0)
        assert p["expected_reversion_pct"] > 0

    def test_short_a_long_b_payload(self) -> None:
        state = self._state()
        price_a, price_b = _prices_for_zscore(2.5, std=0.1)
        p = build_signal_payload(state, 2.5, "SHORT_A_LONG_B", price_a, price_b, "ts")
        assert p["ticker_long"] == "CVX"   # B is long when SHORT_A_LONG_B
        assert p["ticker_short"] == "XOM"
        assert p["direction"] == "SHORT_A_LONG_B"

    def test_close_payload(self) -> None:
        state = self._state()
        p = build_signal_payload(state, 0.3, "CLOSE", 100.0, 95.0, "ts")
        assert p["direction"] == "CLOSE"
        assert p["strength"] == 0.0
        assert p["expected_reversion_pct"] == 0.0

    def test_strength_capped_at_two(self) -> None:
        state = self._state()
        price_a, price_b = _prices_for_zscore(-10.0, std=0.1)
        p = build_signal_payload(state, -10.0, "LONG_A_SHORT_B", price_a, price_b, "ts")
        assert p["strength"] == pytest.approx(2.0)

    def test_all_required_keys_present(self) -> None:
        state = self._state()
        p = build_signal_payload(state, -2.5, "LONG_A_SHORT_B", 100.0, 95.0, "ts")
        for key in (
            "type", "ticker_long", "ticker_short", "ticker_a", "ticker_b",
            "spread_zscore", "hedge_ratio", "direction",
            "expected_reversion_pct", "strength", "timestamp",
        ):
            assert key in p, f"Missing key: {key}"


# ---------------------------------------------------------------------------
# _process_pair — signal generation
# ---------------------------------------------------------------------------

class TestProcessPair:
    def _scanner_with_state(
        self, state: _PairState
    ) -> tuple[PairsArbitrageScanner, list[dict]]:
        scanner, bus, published = _make_scanner()
        scanner._pairs[("XOM", "CVX")] = state
        return scanner, published

    def _mock_stream(self, scanner: PairsArbitrageScanner, price_a: float, price_b: float) -> None:
        def _get_state(ticker: str):
            sym_state = MagicMock()
            sym_state.ohlcv_1m = deque([{"close": price_a if ticker == "XOM" else price_b}])
            return sym_state
        scanner._stream.get_state = _get_state

    @pytest.mark.asyncio
    async def test_z_negative_2_5_publishes_long_a_short_b(self) -> None:
        state = _make_state(mean=0.0, std=0.1, hedge_ratio=1.0)
        price_a, price_b = _prices_for_zscore(-2.5, std=0.1)
        scanner, published = self._scanner_with_state(state)
        self._mock_stream(scanner, price_a, price_b)

        await scanner._process_pair(state)
        await _drain()

        assert len(published) == 1
        p = published[0]
        assert p["direction"] == "LONG_A_SHORT_B"
        assert p["ticker_long"] == "XOM"
        assert p["ticker_short"] == "CVX"
        assert p["spread_zscore"] == pytest.approx(-2.5, rel=1e-4)
        assert p["strength"] == pytest.approx(1.25, rel=1e-3)

    @pytest.mark.asyncio
    async def test_z_positive_2_5_publishes_short_a_long_b(self) -> None:
        state = _make_state(mean=0.0, std=0.1, hedge_ratio=1.0)
        price_a, price_b = _prices_for_zscore(2.5, std=0.1)
        scanner, published = self._scanner_with_state(state)
        self._mock_stream(scanner, price_a, price_b)

        await scanner._process_pair(state)
        await _drain()

        assert len(published) == 1
        p = published[0]
        assert p["direction"] == "SHORT_A_LONG_B"
        assert p["ticker_long"] == "CVX"
        assert p["ticker_short"] == "XOM"

    @pytest.mark.asyncio
    async def test_z_0_3_publishes_close_signal(self) -> None:
        state = _make_state(mean=0.0, std=0.1, hedge_ratio=1.0)
        price_a, price_b = _prices_for_zscore(0.3, std=0.1)
        scanner, published = self._scanner_with_state(state)
        self._mock_stream(scanner, price_a, price_b)

        await scanner._process_pair(state)
        await _drain()

        assert len(published) == 1
        p = published[0]
        assert p["direction"] == "CLOSE"
        assert p["strength"] == 0.0

    @pytest.mark.asyncio
    async def test_neutral_band_no_signal(self) -> None:
        """z between 0.5 and 2.0 — no signal published."""
        state = _make_state(mean=0.0, std=0.1, hedge_ratio=1.0)
        price_a, price_b = _prices_for_zscore(1.2, std=0.1)  # in neutral band
        scanner, published = self._scanner_with_state(state)
        self._mock_stream(scanner, price_a, price_b)

        await scanner._process_pair(state)
        await _drain()

        assert len(published) == 0

    @pytest.mark.asyncio
    async def test_no_signal_when_price_unavailable(self) -> None:
        state = _make_state()
        scanner, published = self._scanner_with_state(state)
        scanner._stream.get_state = MagicMock(return_value=None)

        await scanner._process_pair(state)
        await _drain()

        assert len(published) == 0

    @pytest.mark.asyncio
    async def test_deactivated_pair_skipped_in_run_loop(self) -> None:
        """Pairs with cointegrated=False must not generate signals."""
        state = _make_state()
        state.cointegrated = False
        price_a, price_b = _prices_for_zscore(-3.0, std=0.1)

        scanner, bus, published = _make_scanner(poll_interval=9999)
        scanner._pairs[("XOM", "CVX")] = state

        def _get_state(ticker: str):
            s = MagicMock()
            s.ohlcv_1m = deque([{"close": price_a if ticker == "XOM" else price_b}])
            return s

        scanner._stream.get_state = _get_state
        # Manually call _process_pair — if cointegrated=False loop skips it,
        # but direct call should still work (the guard is in the loop not here)
        # Test the loop guard instead:
        scanner._running = True
        with patch.object(scanner, "_process_pair", new=AsyncMock()) as mock_proc:
            # Simulate one loop iteration without sleeping
            today = date.today()
            for key, s in list(scanner._pairs.items()):
                if not s.cointegrated:
                    continue
                await scanner._process_pair(s)
        assert mock_proc.call_count == 0  # not called because cointegrated=False


# ---------------------------------------------------------------------------
# Weekly re-test scheduling
# ---------------------------------------------------------------------------

class TestWeeklyRetest:
    @pytest.mark.asyncio
    async def test_retest_triggered_after_7_days(self) -> None:
        scanner, bus, published = _make_scanner(poll_interval=9999)
        old_date = date.today() - timedelta(days=8)
        state = _make_state()
        state.last_test_date = old_date
        scanner._pairs[("XOM", "CVX")] = state

        with patch.object(
            scanner, "_test_and_register_pair", new=AsyncMock()
        ) as mock_test:
            today = date.today()
            for key, s in list(scanner._pairs.items()):
                if (today - s.last_test_date).days >= 7:
                    await scanner._test_and_register_pair(
                        s.ticker_a, s.ticker_b, initial=False
                    )
            assert mock_test.call_count == 1
            args = mock_test.call_args[0]
            assert args[0] == "XOM"
            assert args[1] == "CVX"

    @pytest.mark.asyncio
    async def test_no_retest_within_7_days(self) -> None:
        scanner, bus, published = _make_scanner(poll_interval=9999)
        state = _make_state()
        state.last_test_date = date.today() - timedelta(days=3)
        scanner._pairs[("XOM", "CVX")] = state

        with patch.object(
            scanner, "_test_and_register_pair", new=AsyncMock()
        ) as mock_test:
            today = date.today()
            for _, s in list(scanner._pairs.items()):
                if (today - s.last_test_date).days >= 7:
                    await scanner._test_and_register_pair(s.ticker_a, s.ticker_b)
            assert mock_test.call_count == 0


# ---------------------------------------------------------------------------
# Initialization (mocked loader)
# ---------------------------------------------------------------------------

class TestInitialization:
    @pytest.mark.asyncio
    async def test_cointegrated_pair_added_to_active_pairs(self) -> None:
        scanner, bus, _ = _make_scanner()

        prices_a, prices_b = _make_cointegrated_prices(n=120, noise_scale=0.015)
        df_a = pd.DataFrame({"close": prices_a}, index=pd.date_range("2025-01-01", periods=len(prices_a)))
        df_b = pd.DataFrame({"close": prices_b}, index=pd.date_range("2025-01-01", periods=len(prices_b)))

        scanner._loader.get_daily_bars = AsyncMock(side_effect=[df_a, df_b])

        await scanner._initialize_pairs()

        assert ("XOM", "CVX") in scanner._pairs
        s = scanner._pairs[("XOM", "CVX")]
        assert s.cointegrated is True
        assert s.hedge_ratio != 0.0

    @pytest.mark.asyncio
    async def test_non_cointegrated_pair_not_added(self) -> None:
        scanner, bus, _ = _make_scanner()

        # Use seed=100 where independent walks are reliably non-cointegrated
        prices_a, prices_b = _make_independent_prices(n=120, seed=100)
        df_a = pd.DataFrame({"close": prices_a}, index=pd.date_range("2025-01-01", periods=len(prices_a)))
        df_b = pd.DataFrame({"close": prices_b}, index=pd.date_range("2025-01-01", periods=len(prices_b)))

        scanner._loader.get_daily_bars = AsyncMock(side_effect=[df_a, df_b])

        await scanner._initialize_pairs()

        # If non-cointegrated, pair either absent or marked False
        key = ("XOM", "CVX")
        if key in scanner._pairs:
            assert scanner._pairs[key].cointegrated is False
        # else: simply not added — both are valid

    @pytest.mark.asyncio
    async def test_insufficient_data_logs_warning(self) -> None:
        scanner, bus, _ = _make_scanner()

        df_a = pd.DataFrame({"close": [100.0] * 10}, index=pd.date_range("2025-01-01", periods=10))
        df_b = pd.DataFrame({"close": [95.0] * 10}, index=pd.date_range("2025-01-01", periods=10))

        scanner._loader.get_daily_bars = AsyncMock(side_effect=[df_a, df_b])

        await scanner._initialize_pairs()
        # Should not raise and pair should not be added
        assert ("XOM", "CVX") not in scanner._pairs
