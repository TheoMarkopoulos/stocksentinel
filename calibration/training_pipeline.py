"""
calibration/training_pipeline.py — End-to-end calibrator training.

Step 1  Label outcomes (signals_log.outcome) from post-signal price action
Step 2  Extract feature vectors into calibration_data
Step 3  Train CalibratedClassifierCV, evaluate, save if improved
Step 4  Print win-rate table by score bucket

Run standalone:  python calibration/training_pipeline.py
Also called periodically by the scheduler in main_scanner.py.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sqlalchemy import select, update
from sqlalchemy.orm import Session

import os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from config import Config
from core.db import CalibrationData, SignalLog, _ENGINE

logger = logging.getLogger(__name__)

_MODEL_PATH = Path("calibrator.pkl")
_CURVE_PATH = Path("calibration_curve.png")
_WIN_THRESHOLD = 0.005     # 0.5 % price move
_OFFSET_30M = timedelta(minutes=30)
_OFFSET_2H = timedelta(hours=2)
_MIN_SAMPLES = 100
_MIN_NEW_OUTCOMES = 50
_N_FEATURES = 11


# ---------------------------------------------------------------------------
# Step 1 — Outcome labelling
# ---------------------------------------------------------------------------

async def label_outcomes(config: Config) -> int:
    """
    For every signal with outcome IS NULL, look up price at t+30 min
    and t+2 h.  Label win/loss and update signals_log.

    Returns the number of newly labelled rows.
    """
    from data.historical_loader import HistoricalLoader

    loader = HistoricalLoader(config)

    with Session(_ENGINE) as session:
        unlabelled = session.scalars(
            select(SignalLog).where(SignalLog.outcome.is_(None))
        ).all()

    if not unlabelled:
        logger.info("No unlabelled signals to process.")
        return 0

    labelled = 0
    for sig in unlabelled:
        try:
            outcome = await _label_one(loader, sig)
        except Exception:
            logger.debug("Could not label signal %d", sig.id, exc_info=True)
            continue

        if outcome is None:
            continue

        with Session(_ENGINE) as session:
            session.execute(
                update(SignalLog).where(SignalLog.id == sig.id).values(outcome=outcome)
            )
            session.commit()
        labelled += 1

    logger.info("Labelled %d / %d signals.", labelled, len(unlabelled))
    return labelled


async def _label_one(loader, sig: SignalLog) -> str | None:
    ts: datetime = sig.timestamp
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)

    ticker = sig.ticker
    entry_price = sig.price
    if not entry_price or entry_price <= 0:
        return None

    # Determine signal direction from action text
    action = (sig.action or "").upper()
    if "LONG" in action or "BUY" in action:
        direction = "LONG"
    elif "SHORT" in action or "SELL" in action:
        direction = "SHORT"
    else:
        direction = "LONG"  # default

    df = await loader.get_intraday_bars(ticker, timeframe="1Min", days=3)
    if df.empty:
        return None

    # Find price at +30 min and +2h
    target_30 = ts + _OFFSET_30M
    target_2h = ts + _OFFSET_2H

    price_30 = _nearest_price(df, target_30)
    price_2h = _nearest_price(df, target_2h)
    if price_30 is None and price_2h is None:
        return None

    # Use best available horizon
    check_price = price_2h if price_2h is not None else price_30

    pct_change = (check_price - entry_price) / entry_price

    if direction == "LONG":
        return "win" if pct_change >= _WIN_THRESHOLD else "loss"
    else:
        return "win" if pct_change <= -_WIN_THRESHOLD else "loss"


def _nearest_price(df: pd.DataFrame, target: datetime) -> float | None:
    """Find the close price of the bar nearest to *target*."""
    if df.empty:
        return None
    idx = df.index
    if hasattr(idx, "tz_localize") and idx.tzinfo is None:
        try:
            idx = idx.tz_localize("UTC")
        except Exception:
            pass
    try:
        loc = idx.get_indexer([target], method="nearest")[0]
        if loc < 0 or loc >= len(df):
            return None
        return float(df.iloc[loc]["close"])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Step 2 — Feature extraction
# ---------------------------------------------------------------------------

def extract_and_store_features() -> int:
    """
    Build feature vectors from labelled signals and insert into
    calibration_data.  Returns count inserted.
    """
    with Session(_ENGINE) as session:
        labelled = session.scalars(
            select(SignalLog).where(SignalLog.outcome.in_(["win", "loss"]))
        ).all()

    existing_ids: set[int] = set()
    with Session(_ENGINE) as session:
        for row in session.scalars(select(CalibrationData)):
            try:
                feats = json.loads(row.features)
                if isinstance(feats, dict) and "signal_id" in feats:
                    existing_ids.add(int(feats["signal_id"]))
            except Exception:
                pass

    inserted = 0
    for sig in labelled:
        if sig.id in existing_ids:
            continue

        features = _signal_to_features(sig)
        label = 1 if sig.outcome == "win" else 0

        with Session(_ENGINE) as session:
            row = CalibrationData(
                timestamp=sig.timestamp,
                ticker=sig.ticker,
                features=json.dumps(features),
                label=label,
                predicted_prob=None,
            )
            session.add(row)
            session.commit()
        inserted += 1

    logger.info("Inserted %d new calibration samples.", inserted)
    return inserted


def _signal_to_features(sig: SignalLog) -> dict:
    """Build an 11-element feature dict from a SignalLog row."""
    evidence: dict = {}
    try:
        evidence = json.loads(sig.evidence_breakdown or "{}")
    except (json.JSONDecodeError, TypeError):
        pass

    signal_types_raw = (sig.signal_type or "").upper()
    types = [t.strip() for t in signal_types_raw.split("|") if t.strip()]

    ts = sig.timestamp
    hour = ts.hour if ts else 12

    return {
        "signal_id": sig.id,
        "composite_raw_score": float(sig.raw_score or 0),
        "num_signal_types": len(types),
        "has_news": float(any("NEWS" in t for t in types)),
        "has_volume_spike": float(any("VOLUME" in t for t in types)),
        "has_ml_anomaly": float(any("ANOMALY" in t for t in types)),
        "has_momentum": float(any("MOMENTUM" in t for t in types)),
        "has_arbitrage": float(any("ARBITRAGE" in t for t in types)),
        "is_fomc_day": float("FOMC" in signal_types_raw),
        "direction_conflict": float(evidence.get("CONFLICT_PENALTY", 0) > 0),
        "hour_of_day": hour,
        "net_sentiment_score": float(evidence.get("NEWS_SIGNAL", 0)),
    }


def _features_to_vector(features: dict) -> list[float]:
    """Convert a feature dict to the ordered list the model expects."""
    return [
        features.get("composite_raw_score", 0.0),
        features.get("num_signal_types", 0.0),
        features.get("has_news", 0.0),
        features.get("has_volume_spike", 0.0),
        features.get("has_ml_anomaly", 0.0),
        features.get("has_momentum", 0.0),
        features.get("has_arbitrage", 0.0),
        features.get("is_fomc_day", 0.0),
        features.get("direction_conflict", 0.0),
        features.get("hour_of_day", 12.0),
        features.get("net_sentiment_score", 0.0),
    ]


# ---------------------------------------------------------------------------
# Step 3 — Train and evaluate
# ---------------------------------------------------------------------------

def train_and_evaluate() -> float | None:
    """
    Train CalibratedClassifierCV, evaluate, and save if improved.
    Returns the new Brier score, or None if training was skipped.
    """
    with Session(_ENGINE) as session:
        rows = session.scalars(select(CalibrationData)).all()

    if len(rows) < _MIN_SAMPLES:
        logger.info(
            "Only %d calibration samples (need %d) -- skipping training.",
            len(rows), _MIN_SAMPLES,
        )
        return None

    X_list: list[list[float]] = []
    y_list: list[int] = []
    for row in rows:
        try:
            feats = json.loads(row.features)
        except Exception:
            continue
        if isinstance(feats, dict):
            X_list.append(_features_to_vector(feats))
        elif isinstance(feats, list):
            X_list.append([float(v) for v in feats])
        else:
            continue
        y_list.append(int(row.label))

    X = np.array(X_list, dtype=float)
    y = np.array(y_list, dtype=int)

    if len(set(y)) < 2:
        logger.warning("Only one class present in labels -- cannot train.")
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    method = "isotonic" if len(y) >= 2000 else "sigmoid"
    base = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf = CalibratedClassifierCV(base, cv=min(5, len(y_train)), method=method)
    clf.fit(X_train, y_train)

    probs_test = clf.predict_proba(X_test)[:, 1]
    brier = brier_score_loss(y_test, probs_test)
    try:
        auc = roc_auc_score(y_test, probs_test)
    except ValueError:
        auc = float("nan")

    accuracy = float(np.mean((probs_test >= 0.5) == y_test))
    logger.info(
        "Evaluation — Brier=%.4f  AUC=%.4f  Accuracy=%.2f%%  (n=%d train, %d test)",
        brier, auc, accuracy * 100, len(y_train), len(y_test),
    )

    # Save if this is the first model or an improvement
    should_save = True
    if _MODEL_PATH.exists():
        try:
            old_model = joblib.load(_MODEL_PATH)
            old_probs = old_model.predict_proba(X_test)[:, 1]
            old_brier = brier_score_loss(y_test, old_probs)
            if brier >= old_brier:
                logger.info(
                    "New Brier %.4f >= old Brier %.4f -- keeping existing model.",
                    brier, old_brier,
                )
                should_save = False
            else:
                logger.info(
                    "New Brier %.4f < old Brier %.4f -- saving improved model.",
                    brier, old_brier,
                )
        except Exception:
            pass

    if should_save:
        joblib.dump(clf, _MODEL_PATH)
        logger.info("Model saved to %s", _MODEL_PATH)

    # Calibration curve plot
    _save_calibration_curve(y_test, probs_test)

    return brier


def _save_calibration_curve(y_true: np.ndarray, y_prob: np.ndarray) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fraction_pos, mean_predicted = calibration_curve(y_true, y_prob, n_bins=10)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
        ax.plot(mean_predicted, fraction_pos, "o-", label="Model")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.set_title("Calibration Curve")
        ax.legend(loc="lower right")
        fig.savefig(str(_CURVE_PATH), dpi=100, bbox_inches="tight")
        plt.close(fig)
        logger.info("Calibration curve saved to %s", _CURVE_PATH)
    except ImportError:
        logger.info("matplotlib not installed -- skipping calibration curve plot.")
    except Exception:
        logger.debug("Failed to save calibration curve.", exc_info=True)


# ---------------------------------------------------------------------------
# Step 4 — Win rate reporting
# ---------------------------------------------------------------------------

def print_win_rate_report() -> None:
    """Print win rate by score bucket to console."""
    with Session(_ENGINE) as session:
        rows = session.scalars(
            select(SignalLog).where(SignalLog.outcome.in_(["win", "loss"]))
        ).all()

    if not rows:
        print("No labelled signals yet — nothing to report.")
        return

    buckets = {"1-3": [0, 0], "4-6": [0, 0], "7-8": [0, 0], "9-10": [0, 0]}

    for sig in rows:
        score = int(sig.calibrated_score_1_10 or 0)
        if score <= 3:
            bucket = "1-3"
        elif score <= 6:
            bucket = "4-6"
        elif score <= 8:
            bucket = "7-8"
        else:
            bucket = "9-10"

        buckets[bucket][1] += 1
        if sig.outcome == "win":
            buckets[bucket][0] += 1

    print(f"\n{'='*40}")
    print("  Win Rate by Score Bucket")
    print(f"{'='*40}")
    print(f"  {'Bucket':<10} {'Wins':>6} {'Total':>6} {'Win%':>8}")
    print(f"  {'-'*36}")
    for bucket, (wins, total) in buckets.items():
        rate = (wins / total * 100) if total > 0 else 0
        print(f"  {bucket:<10} {wins:>6} {total:>6} {rate:>7.1f}%")
    print()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class CalibrationTrainer:
    """
    Runs the full training pipeline:  label → extract → train → report.
    """

    def __init__(self, config: Config) -> None:
        self._config = config

    async def run_full_pipeline(self) -> float | None:
        """Execute all four steps.  Returns Brier score or None."""
        logger.info("=== Calibration Training Pipeline ===")

        # Step 1
        labelled = await label_outcomes(self._config)
        logger.info("Step 1 complete: %d outcomes labelled.", labelled)

        # Step 2
        inserted = extract_and_store_features()
        logger.info("Step 2 complete: %d features inserted.", inserted)

        # Step 3
        brier = train_and_evaluate()
        logger.info("Step 3 complete: Brier=%s", brier)

        # Step 4
        print_win_rate_report()
        logger.info("Step 4 complete: win rate report printed.")

        return brier

    async def maybe_run(self) -> None:
        """
        Run pipeline only if there are enough new unlabelled signals.
        Intended to be called every 24 hours by the scheduler.
        """
        with Session(_ENGINE) as session:
            n_unlabelled = session.query(SignalLog).filter(
                SignalLog.outcome.is_(None)
            ).count()

        if n_unlabelled < _MIN_NEW_OUTCOMES:
            logger.debug(
                "Only %d unlabelled signals (need %d) — skipping pipeline.",
                n_unlabelled, _MIN_NEW_OUTCOMES,
            )
            return

        await self.run_full_pipeline()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

async def _main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    config = Config()
    trainer = CalibrationTrainer(config)
    await trainer.run_full_pipeline()


if __name__ == "__main__":
    asyncio.run(_main())
