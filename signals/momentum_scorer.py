"""
signals/momentum_scorer.py — Multi-indicator momentum signal scorer.

Runs 7 indicators across 1m/5m/15m OHLCV snapshots from TOPIC_TRADE
payloads, applies a weighted scoring matrix, enforces a multi-timeframe
gate, and publishes to TOPIC_MOMENTUM when |score| ≥ 6.0.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import ta

from config import Config
from core.event_bus import TOPIC_MOMENTUM, TOPIC_TRADE, EventBus

logger = logging.getLogger(__name__)

_MIN_BARS = 30          # minimum bars needed to compute indicators
_PUBLISH_THRESHOLD = 6.0
_MTF_GATE_MULTIPLIER = 0.5


# ---------------------------------------------------------------------------
# SuperTrend (not in `ta` library — manual implementation)
# ---------------------------------------------------------------------------

def _supertrend_direction(df: pd.DataFrame, period: int = 7, multiplier: float = 3.0) -> int:
    """
    Return +1 (bullish) or -1 (bearish) based on the final bar's SuperTrend
    state.  Returns 0 if there is insufficient data.

    Uses Wilder's ATR smoothing and the standard ST band-carry rules.
    """
    if len(df) < period + 1:
        return 0

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    n = len(df)

    # --- Wilder ATR ---
    tr = np.maximum(
        high - low,
        np.maximum(
            np.abs(high - np.roll(close, 1)),
            np.abs(low - np.roll(close, 1)),
        ),
    )
    tr[0] = high[0] - low[0]

    atr = np.zeros(n)
    atr[period - 1] = tr[:period].mean()
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    hl2 = (high + low) / 2.0
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    # --- Final bands (carry-forward rules) ---
    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()
    st = np.zeros(n)
    direction = np.zeros(n, dtype=int)

    # Initialise: start bearish
    st[0] = final_upper[0]
    direction[0] = -1

    for i in range(1, n):
        # Band carry: only tighten, never widen
        final_upper[i] = (
            basic_upper[i]
            if basic_upper[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]
            else final_upper[i - 1]
        )
        final_lower[i] = (
            basic_lower[i]
            if basic_lower[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]
            else final_lower[i - 1]
        )

        if st[i - 1] == final_upper[i - 1]:   # was bearish
            if close[i] > final_upper[i]:
                st[i] = final_lower[i]
                direction[i] = 1
            else:
                st[i] = final_upper[i]
                direction[i] = -1
        else:                                   # was bullish
            if close[i] < final_lower[i]:
                st[i] = final_upper[i]
                direction[i] = -1
            else:
                st[i] = final_lower[i]
                direction[i] = 1

    return int(direction[-1])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _snapshot_to_df(bars: list[dict]) -> pd.DataFrame:
    if not bars:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame(bars)
    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = df[col].astype(float)
    return df


def _obv_trending_up(close: pd.Series, volume: pd.Series, lookback: int = 10) -> bool:
    obv = ta.volume.OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()
    if len(obv.dropna()) < lookback:
        return False
    recent = obv.dropna().iloc[-lookback:]
    # Simple linear regression slope > 0
    x = np.arange(len(recent), dtype=float)
    slope = float(np.polyfit(x, recent.to_numpy(dtype=float), 1)[0])
    return slope > 0


def _rsi_divergence(
    close: pd.Series, rsi: pd.Series, lookback: int = 20
) -> tuple[bool, bool]:
    """
    Returns (bullish_div, bearish_div) over the last *lookback* bars.

    Bullish  : price at new low, RSI above its corresponding low.
    Bearish  : price at new high, RSI below its corresponding high.
    """
    if len(close) < lookback or len(rsi.dropna()) < lookback:
        return False, False

    c = close.iloc[-lookback:].to_numpy(dtype=float)
    r = rsi.iloc[-lookback:].dropna().to_numpy(dtype=float)
    if len(r) < 4:
        return False, False

    price_new_high = float(c[-1]) >= float(c[:-1].max())
    price_new_low = float(c[-1]) <= float(c[:-1].min())
    rsi_at_high = float(r[-1]) < float(r[:-1].max()) * 0.97
    rsi_at_low = float(r[-1]) > float(r[:-1].min()) * 1.03

    bearish_div = price_new_high and rsi_at_high
    bullish_div = price_new_low and rsi_at_low
    return bullish_div, bearish_div


# ---------------------------------------------------------------------------
# Indicator computation
# ---------------------------------------------------------------------------

def compute_indicators(
    df_1m: pd.DataFrame,
    df_5m: pd.DataFrame,
    df_15m: pd.DataFrame,
    vwap: float,
) -> dict[str, Any]:
    """
    Run all indicators on the three timeframe DataFrames and return a
    flat dict of named signal values.  Any indicator that cannot be
    computed (insufficient data) is set to a neutral default.
    """
    out: dict[str, Any] = {}

    # ---- 15m MACD (directional context) --------------------------------
    if len(df_15m) >= 26:
        macd_15m = ta.trend.MACD(
            close=df_15m["close"], window_slow=26, window_fast=12, window_sign=9
        )
        hist_15m = macd_15m.macd_diff().dropna()
        out["macd_hist_15m"] = float(hist_15m.iloc[-1]) if len(hist_15m) else 0.0
    else:
        out["macd_hist_15m"] = 0.0

    # ---- 1m MACD histogram flip ----------------------------------------
    if len(df_1m) >= 26:
        macd_1m = ta.trend.MACD(
            close=df_1m["close"], window_slow=26, window_fast=12, window_sign=9
        )
        hist_1m = macd_1m.macd_diff().dropna()
        if len(hist_1m) >= 2:
            prev_h, curr_h = float(hist_1m.iloc[-2]), float(hist_1m.iloc[-1])
            out["macd_hist_flip_pos"] = prev_h < 0 < curr_h
            out["macd_hist_flip_neg"] = prev_h > 0 > curr_h
        else:
            out["macd_hist_flip_pos"] = out["macd_hist_flip_neg"] = False
    else:
        out["macd_hist_flip_pos"] = out["macd_hist_flip_neg"] = False

    # ---- 5m RSI --------------------------------------------------------
    if len(df_5m) >= 14:
        rsi_5m_series = ta.momentum.RSIIndicator(
            close=df_5m["close"], window=14
        ).rsi()
        rsi_5m_val = float(rsi_5m_series.dropna().iloc[-1]) if rsi_5m_series.dropna().size else 50.0
        out["rsi_5m"] = rsi_5m_val
        bull_div, bear_div = _rsi_divergence(df_5m["close"], rsi_5m_series)
        out["rsi_bullish_div"] = bull_div
        out["rsi_bearish_div"] = bear_div
    else:
        out["rsi_5m"] = 50.0
        out["rsi_bullish_div"] = out["rsi_bearish_div"] = False

    # ---- VWAP (provided by market_stream) ------------------------------
    price = float(df_1m["close"].iloc[-1]) if len(df_1m) else 0.0
    out["price"] = price
    if vwap > 0 and len(df_1m) >= 4:
        closes = df_1m["close"].iloc[-4:].to_numpy(dtype=float)
        out["vwap_cross_above"] = bool(closes[-2] <= vwap < closes[-1])
        out["vwap_cross_below"] = bool(closes[-2] >= vwap > closes[-1])
        out["vwap_holding_above"] = bool(np.all(closes[-3:] > vwap))
        out["vwap_holding_below"] = bool(np.all(closes[-3:] < vwap))
    else:
        out["vwap_cross_above"] = out["vwap_cross_below"] = False
        out["vwap_holding_above"] = out["vwap_holding_below"] = False

    # ---- Stochastic (1m) -----------------------------------------------
    if len(df_1m) >= 14:
        stoch = ta.momentum.StochasticOscillator(
            high=df_1m["high"],
            low=df_1m["low"],
            close=df_1m["close"],
            window=14,
            smooth_window=3,
        )
        stoch_k = stoch.stoch().dropna()
        stoch_d = stoch.stoch_signal().dropna()
        if len(stoch_k) >= 2 and len(stoch_d) >= 2:
            k_cur, k_prev = float(stoch_k.iloc[-1]), float(stoch_k.iloc[-2])
            d_cur, d_prev = float(stoch_d.iloc[-1]), float(stoch_d.iloc[-2])
            out["stoch_k"] = k_cur
            out["stoch_bullish_cross"] = (k_prev < d_prev) and (k_cur > d_cur) and k_cur < 20
            out["stoch_bearish_cross"] = (k_prev > d_prev) and (k_cur < d_cur) and k_cur > 80
            out["stoch_overbought"] = k_cur > 80
            out["stoch_oversold"] = k_cur < 20
        else:
            out.update(
                stoch_k=50.0,
                stoch_bullish_cross=False,
                stoch_bearish_cross=False,
                stoch_overbought=False,
                stoch_oversold=False,
            )
    else:
        out.update(
            stoch_k=50.0,
            stoch_bullish_cross=False,
            stoch_bearish_cross=False,
            stoch_overbought=False,
            stoch_oversold=False,
        )

    # ---- OBV trend (1m) ------------------------------------------------
    if len(df_1m) >= 10:
        out["obv_trending_up"] = _obv_trending_up(df_1m["close"], df_1m["volume"])
        out["obv_trending_down"] = not out["obv_trending_up"]
    else:
        out["obv_trending_up"] = out["obv_trending_down"] = False

    # ---- SuperTrend (5m) -----------------------------------------------
    if len(df_5m) >= 8:
        out["supertrend_5m"] = _supertrend_direction(df_5m, period=7, multiplier=3.0)
    else:
        out["supertrend_5m"] = 0

    # ---- Bollinger Bands (1m) ------------------------------------------
    if len(df_1m) >= 20:
        bb = ta.volatility.BollingerBands(
            close=df_1m["close"], window=20, window_dev=2
        )
        upper = bb.bollinger_hband().dropna()
        lower = bb.bollinger_lband().dropna()
        if upper.size and lower.size:
            out["price_above_upper_bb"] = price > float(upper.iloc[-1])
            out["price_below_lower_bb"] = price < float(lower.iloc[-1])
        else:
            out["price_above_upper_bb"] = out["price_below_lower_bb"] = False
    else:
        out["price_above_upper_bb"] = out["price_below_lower_bb"] = False

    return out


# ---------------------------------------------------------------------------
# Scoring matrix
# ---------------------------------------------------------------------------

def score_indicators(indicators: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """
    Map indicator dict → (net_score, breakdown).

    Positive score = LONG tendency.  Negative score = SHORT tendency.
    The MTF gate is NOT applied here; MomentumScorer applies it after.
    """
    bd: dict[str, float] = {}

    # --- MACD ---
    hist_15m = indicators.get("macd_hist_15m", 0.0)
    if hist_15m > 0:
        bd["macd_15m_bullish"] = 1.0
    elif hist_15m < 0:
        bd["macd_15m_bearish"] = -1.0

    if indicators.get("macd_hist_flip_pos"):
        bd["macd_flip_pos"] = 1.0
    if indicators.get("macd_hist_flip_neg"):
        bd["macd_flip_neg"] = -1.0

    # --- RSI ---
    rsi = indicators.get("rsi_5m", 50.0)
    if rsi > 55:
        bd["rsi_5m_bullish"] = 0.75
    elif rsi < 45:
        bd["rsi_5m_bearish"] = -0.75

    if indicators.get("rsi_bullish_div"):
        bd["rsi_bullish_div"] = 1.5
    if indicators.get("rsi_bearish_div"):
        bd["rsi_bearish_div"] = -1.5

    # --- VWAP ---
    if indicators.get("vwap_cross_above"):
        bd["vwap_cross_above"] = 1.25
    elif indicators.get("vwap_cross_below"):
        bd["vwap_cross_below"] = -1.25
    if indicators.get("vwap_holding_above"):
        bd["vwap_holding_above"] = 0.5
    elif indicators.get("vwap_holding_below"):
        bd["vwap_holding_below"] = -0.5

    # --- Stochastic ---
    stoch_k = indicators.get("stoch_k", 50.0)
    if indicators.get("stoch_bullish_cross"):
        bd["stoch_bullish_cross"] = 1.5
    if indicators.get("stoch_bearish_cross"):
        bd["stoch_bearish_cross"] = -1.5

    # Penalties applied against partial score direction
    partial = sum(bd.values())
    if indicators.get("stoch_overbought") and partial > 0:
        bd["stoch_overbought_penalty"] = -1.0
    if indicators.get("stoch_oversold") and partial < 0:
        bd["stoch_oversold_penalty"] = 1.0

    # RSI bearish-div active-long penalty (adds to the -1.5 already applied)
    if indicators.get("rsi_bearish_div") and sum(bd.values()) > 0:
        bd["rsi_bearish_div_active_penalty"] = -0.5

    # --- OBV ---
    if indicators.get("obv_trending_up"):
        bd["obv_up"] = 1.0
    elif indicators.get("obv_trending_down"):
        bd["obv_down"] = -1.0

    # --- SuperTrend ---
    st = indicators.get("supertrend_5m", 0)
    if st == 1:
        bd["supertrend_bullish"] = 1.0
    elif st == -1:
        bd["supertrend_bearish"] = -1.0

    # --- Bollinger Bands ---
    above_upper = indicators.get("price_above_upper_bb", False)
    below_lower = indicators.get("price_below_lower_bb", False)
    net_so_far = sum(bd.values())

    if above_upper and not indicators.get("stoch_overbought", False):
        bd["bb_breakout_up"] = 0.75
    if above_upper and net_so_far < 0:
        bd["bb_upper_reversal"] = -1.25

    if below_lower and net_so_far > 0:
        # Oversold bounce — bullish only if other signals agree
        bd["bb_oversold_bounce"] = 1.25
    elif below_lower and not indicators.get("stoch_overbought", False):
        bd["bb_breakdown"] = -0.75

    return sum(bd.values()), bd


# ---------------------------------------------------------------------------
# 15m trend gate
# ---------------------------------------------------------------------------

def detect_15m_trend(df_15m: pd.DataFrame) -> str:
    """
    Return "LONG", "SHORT", or "NEUTRAL" based on 15m MACD + SuperTrend.
    Used by the MTF gate to penalise contra-trend signals.
    """
    if len(df_15m) < 26:
        return "NEUTRAL"

    macd_hist = ta.trend.MACD(
        close=df_15m["close"], window_slow=26, window_fast=12, window_sign=9
    ).macd_diff().dropna()

    if macd_hist.empty:
        return "NEUTRAL"

    st_dir = _supertrend_direction(df_15m, period=7, multiplier=3.0)
    hist_val = float(macd_hist.iloc[-1])

    if hist_val > 0 and st_dir == 1:
        return "LONG"
    if hist_val < 0 and st_dir == -1:
        return "SHORT"
    return "NEUTRAL"


# ---------------------------------------------------------------------------
# MomentumScorer
# ---------------------------------------------------------------------------

class MomentumScorer:
    """
    Multi-indicator, multi-timeframe momentum signal generator.

    Subscribes to TOPIC_TRADE and publishes TOPIC_MOMENTUM when the
    composite score clears the ±6.0 threshold.
    """

    def __init__(self, config: Config, bus: EventBus) -> None:
        self._config = config
        self._bus = bus

    async def start(self) -> None:
        self._bus.subscribe(TOPIC_TRADE, self._on_trade, name="MomentumScorer")
        logger.info("MomentumScorer subscribed to %s.", TOPIC_TRADE)

    async def _on_trade(self, payload: dict) -> None:
        ticker: str = payload.get("ticker", "")
        price: float = float(payload.get("price", 0.0))
        vwap: float = float(payload.get("vwap", 0.0))
        timestamp: str = payload.get(
            "timestamp", datetime.now(timezone.utc).isoformat()
        )

        snap_1m: list[dict] = payload.get("ohlcv_1m_snapshot", [])
        snap_5m: list[dict] = payload.get("ohlcv_5m_snapshot", [])
        snap_15m: list[dict] = payload.get("ohlcv_15m_snapshot", [])

        df_1m = _snapshot_to_df(snap_1m)
        df_5m = _snapshot_to_df(snap_5m)
        df_15m = _snapshot_to_df(snap_15m)

        if len(df_1m) < _MIN_BARS:
            return

        try:
            indicators = compute_indicators(df_1m, df_5m, df_15m, vwap)
        except Exception:
            logger.exception("Indicator computation failed for %s", ticker)
            return

        raw_score, breakdown = score_indicators(indicators)

        # Multi-timeframe gate
        trend_15m = detect_15m_trend(df_15m)
        signal_dir = "LONG" if raw_score > 0 else "SHORT"
        mtf_penalised = (
            (signal_dir == "LONG" and trend_15m == "SHORT")
            or (signal_dir == "SHORT" and trend_15m == "LONG")
        )
        final_score = raw_score * _MTF_GATE_MULTIPLIER if mtf_penalised else raw_score

        if abs(final_score) < _PUBLISH_THRESHOLD:
            return

        await self._bus.publish(
            TOPIC_MOMENTUM,
            {
                "type": "MOMENTUM",
                "ticker": ticker,
                "price": price,
                "direction": signal_dir,
                "raw_score": round(final_score, 3),
                "indicator_breakdown": {k: round(v, 3) for k, v in breakdown.items()},
                "mtf_penalised": mtf_penalised,
                "trend_15m": trend_15m,
                "timestamp": timestamp,
            },
        )
        logger.info(
            "MOMENTUM %s %s | score=%.2f  mtf=%s",
            signal_dir, ticker, final_score, trend_15m,
        )
