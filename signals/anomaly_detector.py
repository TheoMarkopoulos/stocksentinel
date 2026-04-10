"""
signals/anomaly_detector.py — ML-backed anomaly detector.

Three independent detection methods vote on each incoming bar:
  1. Rolling z-score of price returns
  2. Isolation Forest on a 6-feature rolling matrix
  3. Bollinger Band + Stochastic confirmation

A signal is published to TOPIC_ANOMALY only when ≥ 2 of 3 methods fire
and agree on direction (or a single method fires with no directional
contradiction from the others).
"""
from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import ta
from sklearn.ensemble import IsolationForest

from config import Config
from core.event_bus import TOPIC_ANOMALY, TOPIC_TRADE, EventBus

logger = logging.getLogger(__name__)

# ---- tunables ---------------------------------------------------------------
_FEATURE_WINDOW = 200         # rolling feature matrix size
_RAW_BUFFER = 210             # extra headroom for feature computation
_ZSCORE_WINDOW = 20
_ZSCORE_THRESHOLD = 2.5
_IF_MIN_BARS = 50             # minimum bars before first IF fit
_IF_RETRAIN_EVERY = 50        # re-fit every N new bars
_IF_CONTAMINATION = 0.01
_BB_WINDOW = 20
_STK_WINDOW = 14
_STK_SMOOTH = 3
_MAJORITY = 2                 # methods that must agree
_STRENGTH_CAP = 2.0


# ---- feature vector indices -------------------------------------------------
_F_PR1 = 0   # price_return_1
_F_PR5 = 1   # price_return_5
_F_VR20 = 2  # volume_ratio_20ma
_F_RV20 = 3  # realized_vol_20
_F_HLR = 4   # high_low_range_pct
_F_BAS = 5   # bid_ask_spread_proxy
_N_FEATURES = 6


# ---- result type ------------------------------------------------------------
@dataclass
class _MethodResult:
    fired: bool = False
    direction: str = ""
    strength: float = 0.0


# ---- per-symbol state -------------------------------------------------------
@dataclass
class _SymbolState:
    raw: deque[dict] = field(default_factory=lambda: deque(maxlen=_RAW_BUFFER))
    feature_rows: deque[list[float]] = field(
        default_factory=lambda: deque(maxlen=_FEATURE_WINDOW)
    )
    bars_since_retrain: int = 0
    iso_forest: IsolationForest | None = None
    # asyncio.Lock — created lazily so it binds to the running loop
    _lock: asyncio.Lock | None = field(default=None, repr=False)

    def lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock


# ---------------------------------------------------------------------------
# Pure feature computation (module-level, used by both async path and replay)
# ---------------------------------------------------------------------------

def _compute_feature(raw: list[dict]) -> list[float] | None:
    """
    Compute a 6-element feature vector for the *last* bar in *raw*.
    Returns None if there are insufficient bars.
    """
    if len(raw) < 22:   # need 20 history + 5 for pr5 + 1 current
        return None

    closes = np.array([b["close"] for b in raw], dtype=float)
    volumes = np.array([b["volume"] for b in raw], dtype=float)
    highs = np.array([b["high"] for b in raw], dtype=float)
    lows = np.array([b["low"] for b in raw], dtype=float)

    n = len(raw)

    # price_return_1
    pr1 = (closes[-1] - closes[-2]) / closes[-2] if closes[-2] != 0 else 0.0

    # price_return_5
    pr5 = (closes[-1] - closes[-6]) / closes[-6] if n >= 6 and closes[-6] != 0 else 0.0

    # volume_ratio_20ma — compare current bar vs 20-bar trailing mean
    vol_window = volumes[-21:-1]
    vol_ma20 = vol_window.mean() if len(vol_window) >= 1 else volumes[-1]
    vol_ratio = volumes[-1] / vol_ma20 if vol_ma20 > 0 else 1.0

    # realized_vol_20 — annualised std of last 20 returns (in return units)
    ret_window = np.diff(closes[-21:]) / closes[-21:-1]
    realized_vol = float(ret_window.std()) if len(ret_window) >= 2 else 0.0

    # high_low_range_pct
    hl_range = (highs[-1] - lows[-1]) / closes[-1] if closes[-1] != 0 else 0.0

    # bid_ask_spread_proxy: 2*(H-L)/(H+L)
    denom = highs[-1] + lows[-1]
    spread_proxy = 2.0 * (highs[-1] - lows[-1]) / denom if denom > 0 else 0.0

    return [pr1, pr5, vol_ratio, realized_vol, hl_range, spread_proxy]


# ---------------------------------------------------------------------------
# Detection methods (sync — called from both async handler and replay)
# ---------------------------------------------------------------------------

def _detect_zscore(
    feature_rows: list[list[float]],
) -> _MethodResult:
    """Rolling 20-period z-score on price_return_1."""
    if len(feature_rows) < _ZSCORE_WINDOW:
        return _MethodResult()

    window = np.array([r[_F_PR1] for r in feature_rows[-_ZSCORE_WINDOW:]], dtype=float)
    history = window[:-1]
    mean = history.mean()
    std = history.std()

    if std < 1e-10:
        return _MethodResult()

    z = (window[-1] - mean) / std

    if abs(z) > _ZSCORE_THRESHOLD:
        direction = "LONG" if z < -_ZSCORE_THRESHOLD else "SHORT"
        strength = min(abs(z) / _ZSCORE_THRESHOLD, _STRENGTH_CAP)
        return _MethodResult(fired=True, direction=direction, strength=strength)

    return _MethodResult()


def _detect_bb_stoch(raw: list[dict]) -> _MethodResult:
    """Bollinger Band extremes confirmed by Stochastic cross."""
    if len(raw) < max(_BB_WINDOW, _STK_WINDOW) + 1:
        return _MethodResult()

    df = pd.DataFrame(raw)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    bb = ta.volatility.BollingerBands(close=close, window=_BB_WINDOW, window_dev=2)
    upper = bb.bollinger_hband()
    lower = bb.bollinger_lband()
    bb_std = close.rolling(_BB_WINDOW).std()

    stoch = ta.momentum.StochasticOscillator(
        high=high, low=low, close=close,
        window=_STK_WINDOW, smooth_window=_STK_SMOOTH,
    )
    stoch_k = stoch.stoch()

    price = float(close.iloc[-1])
    upper_val = upper.iloc[-1]
    lower_val = lower.iloc[-1]
    std_val = bb_std.iloc[-1]
    k_val = stoch_k.iloc[-1]

    # Guard NaN
    if any(np.isnan(v) for v in (upper_val, lower_val, std_val, k_val)):
        return _MethodResult()

    std_val = max(float(std_val), 1e-10)

    if price < float(lower_val) and float(k_val) < 20:
        strength = min(abs(price - float(lower_val)) / (2 * std_val), _STRENGTH_CAP)
        return _MethodResult(fired=True, direction="LONG", strength=strength)

    if price > float(upper_val) and float(k_val) > 80:
        strength = min(abs(price - float(upper_val)) / (2 * std_val), _STRENGTH_CAP)
        return _MethodResult(fired=True, direction="SHORT", strength=strength)

    return _MethodResult()


def _predict_isolation_forest(
    iso_forest: IsolationForest, feature_rows: list[list[float]]
) -> _MethodResult:
    """
    Run IF prediction on the last feature row.  Training must have
    already happened; call this only when iso_forest is not None.
    """
    X = np.array(feature_rows[-1:], dtype=float)
    pred = iso_forest.predict(X)[0]

    if pred != -1:
        return _MethodResult()

    score = float(iso_forest.decision_function(X)[0])
    # decision_function: negative → anomaly; more negative → stronger
    # Normalise: -0.15 → strength 1.0, cap at 2.0
    strength = float(np.clip(-score / 0.15, 0.0, _STRENGTH_CAP))
    pr1 = feature_rows[-1][_F_PR1]
    direction = "LONG" if pr1 < 0 else "SHORT"
    return _MethodResult(fired=True, direction=direction, strength=strength)


def _fit_isolation_forest(feature_rows: list[list[float]]) -> IsolationForest:
    clf = IsolationForest(
        contamination=_IF_CONTAMINATION, random_state=42, n_estimators=100
    )
    clf.fit(np.array(feature_rows, dtype=float))
    return clf


def _majority_vote(
    results: dict[str, _MethodResult],
) -> tuple[bool, str, dict[str, float], float]:
    """
    Return (confirmed, direction, strength_scores, consensus_strength).
    Confirmed when ≥ _MAJORITY methods fire with the same direction.
    """
    fired = {name: r for name, r in results.items() if r.fired}

    if len(fired) < _MAJORITY:
        return False, "", {}, 0.0

    # Count votes per direction
    votes: dict[str, list[float]] = {}
    for name, r in fired.items():
        votes.setdefault(r.direction, []).append(r.strength)

    for direction, strengths in votes.items():
        if len(strengths) >= _MAJORITY:
            strength_scores = {
                name: r.strength for name, r in fired.items() if r.direction == direction
            }
            consensus_strength = float(np.mean(strengths))
            return True, direction, strength_scores, consensus_strength

    return False, "", {}, 0.0


# ---------------------------------------------------------------------------
# AnomalyDetector
# ---------------------------------------------------------------------------

class AnomalyDetector:
    """
    Multi-method anomaly detector that subscribes to TOPIC_TRADE and
    publishes ML_ANOMALY signals to TOPIC_ANOMALY on majority vote.
    """

    def __init__(self, config: Config, bus: EventBus) -> None:
        self._config = config
        self._bus = bus
        self._states: dict[str, _SymbolState] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._bus.subscribe(TOPIC_TRADE, self._on_trade, name="AnomalyDetector")
        logger.info("AnomalyDetector subscribed to %s.", TOPIC_TRADE)

    def _get_state(self, ticker: str) -> _SymbolState:
        if ticker not in self._states:
            self._states[ticker] = _SymbolState()
        return self._states[ticker]

    # ------------------------------------------------------------------
    # Main handler
    # ------------------------------------------------------------------

    async def _on_trade(self, payload: dict) -> None:
        ticker: str = payload.get("ticker", "")
        timestamp: str = payload.get(
            "timestamp", datetime.now(timezone.utc).isoformat()
        )

        state = self._get_state(ticker)

        # Ingest bar
        bar = {
            "open": float(payload.get("open", payload.get("price", 0))),
            "high": float(payload.get("high", payload.get("price", 0))),
            "low": float(payload.get("low", payload.get("price", 0))),
            "close": float(payload.get("close", payload.get("price", 0))),
            "volume": float(payload.get("volume", 0)),
        }
        state.raw.append(bar)
        state.bars_since_retrain += 1

        feature = _compute_feature(list(state.raw))
        if feature is None:
            return
        state.feature_rows.append(feature)

        feature_list = list(state.feature_rows)

        # Retrain IF in a thread if due
        await self._maybe_retrain(state, feature_list)

        # Run three methods concurrently
        z_res, if_res, bb_res = await asyncio.gather(
            self._run_zscore(feature_list),
            self._run_isolation_forest(state, feature_list),
            self._run_bb_stoch(list(state.raw)),
        )

        results = {"zscore": z_res, "isolation_forest": if_res, "bb_stoch": bb_res}
        confirmed, direction, strength_scores, consensus = _majority_vote(results)

        if not confirmed:
            return

        methods_triggered = [name for name, r in results.items() if r.fired]
        price = bar["close"]

        await self._bus.publish(
            TOPIC_ANOMALY,
            {
                "type": "ML_ANOMALY",
                "ticker": ticker,
                "price": price,
                "direction": direction,
                "methods_triggered": methods_triggered,
                "strength_scores": {k: round(v, 4) for k, v in strength_scores.items()},
                "consensus_strength": round(consensus, 4),
                "timestamp": timestamp,
            },
        )
        logger.info(
            "ML_ANOMALY %s %s | methods=%s consensus=%.3f",
            direction, ticker, methods_triggered, consensus,
        )

    # ------------------------------------------------------------------
    # Async wrappers (allow asyncio.gather; run_in_executor for IF)
    # ------------------------------------------------------------------

    @staticmethod
    async def _run_zscore(feature_list: list[list[float]]) -> _MethodResult:
        return _detect_zscore(feature_list)

    @staticmethod
    async def _run_bb_stoch(raw: list[dict]) -> _MethodResult:
        return _detect_bb_stoch(raw)

    @staticmethod
    async def _run_isolation_forest(
        state: _SymbolState, feature_list: list[list[float]]
    ) -> _MethodResult:
        if state.iso_forest is None or len(feature_list) < _IF_MIN_BARS:
            return _MethodResult()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, _predict_isolation_forest, state.iso_forest, feature_list
        )

    async def _maybe_retrain(
        self, state: _SymbolState, feature_list: list[list[float]]
    ) -> None:
        if len(feature_list) < _IF_MIN_BARS:
            return
        if state.iso_forest is not None and state.bars_since_retrain < _IF_RETRAIN_EVERY:
            return

        async with state.lock():
            # Double-check after acquiring lock
            if state.iso_forest is not None and state.bars_since_retrain < _IF_RETRAIN_EVERY:
                return
            loop = asyncio.get_running_loop()
            state.iso_forest = await loop.run_in_executor(
                None, _fit_isolation_forest, feature_list
            )
            state.bars_since_retrain = 0
            logger.debug(
                "IsolationForest retrained on %d bars.", len(feature_list)
            )

    # ------------------------------------------------------------------
    # Backtesting replay
    # ------------------------------------------------------------------

    def run_on_historical(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Replay anomaly detection bar-by-bar on historical OHLCV data.

        Parameters
        ----------
        df:
            DataFrame with columns: open, high, low, close, volume.
            Index can be anything (date, int, etc.).

        Returns
        -------
        The original DataFrame with four additional columns:
            anomaly         : bool
            direction       : str ("LONG" | "SHORT" | "")
            methods_triggered : str  (comma-joined method names)
            consensus_strength : float
        """
        required = {"open", "high", "low", "close", "volume"}
        if not required.issubset(df.columns):
            raise ValueError(f"DataFrame must contain columns: {required}")

        raw_buf: deque[dict] = deque(maxlen=_RAW_BUFFER)
        feat_buf: deque[list[float]] = deque(maxlen=_FEATURE_WINDOW)
        iso: IsolationForest | None = None
        bars_since_retrain = 0

        results: list[dict[str, Any]] = []

        for _, row in df.iterrows():
            bar = {
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
            }
            raw_buf.append(bar)
            bars_since_retrain += 1

            feature = _compute_feature(list(raw_buf))
            if feature is None:
                results.append(
                    {"anomaly": False, "direction": "", "methods_triggered": "", "consensus_strength": 0.0}
                )
                continue
            feat_buf.append(feature)
            feat_list = list(feat_buf)

            # Retrain IF synchronously
            if len(feat_list) >= _IF_MIN_BARS and (
                iso is None or bars_since_retrain >= _IF_RETRAIN_EVERY
            ):
                iso = _fit_isolation_forest(feat_list)
                bars_since_retrain = 0

            # Run all three methods
            z_res = _detect_zscore(feat_list)
            bb_res = _detect_bb_stoch(list(raw_buf))
            if_res = (
                _predict_isolation_forest(iso, feat_list)
                if iso is not None
                else _MethodResult()
            )

            method_results = {"zscore": z_res, "isolation_forest": if_res, "bb_stoch": bb_res}
            confirmed, direction, _, consensus = _majority_vote(method_results)
            triggered = ",".join(
                name for name, r in method_results.items() if r.fired
            )

            results.append({
                "anomaly": confirmed,
                "direction": direction,
                "methods_triggered": triggered,
                "consensus_strength": round(consensus, 4),
            })

        out = df.copy()
        result_df = pd.DataFrame(results, index=df.index)
        return pd.concat([out, result_df], axis=1)
