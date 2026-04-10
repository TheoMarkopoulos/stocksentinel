"""
calibration/platt_calibrator.py — Probability calibrator.

Converts raw composite scores from the signal aggregator into
calibrated probabilities [0.0, 1.0] that reflect historical win rates.
Uses CalibratedClassifierCV (Platt / isotonic) when sufficient training
data exists, otherwise falls back to a linear heuristic.
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sqlalchemy import select
from sqlalchemy.orm import Session

from core.db import CalibrationData, _ENGINE

logger = logging.getLogger(__name__)

_MODEL_PATH = Path("calibrator.pkl")
_MIN_SAMPLES_FOR_TRAINING = 100
_ISOTONIC_THRESHOLD = 2000
_RETRAIN_INTERVAL_HOURS = 24
_RETRAIN_MIN_NEW_SAMPLES = 50
_MAX_RAW_SCORE = 15.0  # theoretical ceiling for linear fallback
_N_FEATURES = 9


# ---------------------------------------------------------------------------
# Feature extraction (pure)
# ---------------------------------------------------------------------------

def extract_features(evidence: dict[str, Any]) -> list[float]:
    """
    Build a 9-element feature vector from a composite evidence payload.

    [composite_raw_score, num_signals, has_news, has_volume_spike,
     has_ml_anomaly, has_momentum, has_arbitrage, is_fomc_day,
     direction_conflict]
    """
    types: list[str] = evidence.get("signal_types", [])
    return [
        float(evidence.get("composite_raw_score", 0.0)),
        float(len(types)),
        float(any("NEWS" in t for t in types)),
        float(any("VOLUME" in t for t in types)),
        float(any("ANOMALY" in t for t in types)),
        float(any("MOMENTUM" in t for t in types)),
        float(any("ARBITRAGE" in t for t in types)),
        float(evidence.get("fomc_active", False)),
        float(evidence.get("conflicted", False)),
    ]


def _linear_fallback(raw_score: float) -> float:
    """Simple clipped linear mapping when no trained model is available."""
    return float(np.clip(abs(raw_score) / _MAX_RAW_SCORE, 0.0, 1.0))


# ---------------------------------------------------------------------------
# ProbabilityCalibrator
# ---------------------------------------------------------------------------

class ProbabilityCalibrator:
    """
    Wraps a scikit-learn CalibratedClassifierCV model.

    On startup it loads a saved model from disk, or trains from the
    calibration_data table if enough samples exist.  Falls back to a
    linear heuristic otherwise.
    """

    def __init__(self) -> None:
        self._model: CalibratedClassifierCV | None = None
        self._samples_at_last_train: int = 0
        self._ready = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._load_or_train)
        self._ready = True

    def _load_or_train(self) -> None:
        """Try loading from disk, otherwise train from DB."""
        if _MODEL_PATH.exists():
            try:
                self._model = joblib.load(_MODEL_PATH)
                logger.info("Loaded calibrator from %s.", _MODEL_PATH)
                self._samples_at_last_train = self._count_samples()
                return
            except Exception:
                logger.warning("Failed to load %s — will retrain.", _MODEL_PATH)

        n = self._count_samples()
        if n >= _MIN_SAMPLES_FOR_TRAINING:
            self._train()
        else:
            logger.info(
                "Only %d calibration samples (need %d) — using linear fallback.",
                n, _MIN_SAMPLES_FOR_TRAINING,
            )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _train(self) -> None:
        X, y = self._load_training_data()
        if len(y) < _MIN_SAMPLES_FOR_TRAINING:
            return

        method = "isotonic" if len(y) >= _ISOTONIC_THRESHOLD else "sigmoid"
        base = LogisticRegression(max_iter=1000, solver="lbfgs")
        cv_folds = min(5, len(y))  # safety for very small datasets
        calibrated = CalibratedClassifierCV(base, cv=cv_folds, method=method)
        calibrated.fit(X, y)

        # Brier score (lower is better; random = 0.25)
        probs = calibrated.predict_proba(X)[:, 1]
        brier = brier_score_loss(y, probs)
        logger.info(
            "Calibrator trained on %d samples (method=%s, Brier=%.4f).",
            len(y), method, brier,
        )

        self._model = calibrated
        self._samples_at_last_train = len(y)
        joblib.dump(calibrated, _MODEL_PATH)
        logger.info("Saved calibrator to %s.", _MODEL_PATH)

    def _load_training_data(self) -> tuple[np.ndarray, np.ndarray]:
        with Session(_ENGINE) as session:
            rows = session.scalars(select(CalibrationData)).all()

        X_list: list[list[float]] = []
        y_list: list[int] = []
        for row in rows:
            try:
                feats = json.loads(row.features)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(feats, list) and len(feats) == _N_FEATURES:
                X_list.append(feats)
            elif isinstance(feats, dict):
                X_list.append(extract_features(feats))
            else:
                continue
            y_list.append(int(row.label))

        return np.array(X_list, dtype=float), np.array(y_list, dtype=int)

    @staticmethod
    def _count_samples() -> int:
        with Session(_ENGINE) as session:
            return session.query(CalibrationData).count()

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    async def calibrate(self, features: dict[str, Any]) -> float:
        """
        Return a calibrated probability [0.0, 1.0] of the signal being
        correct.  Falls back to a linear heuristic when no model is loaded.
        """
        if self._model is None:
            return _linear_fallback(features.get("composite_raw_score", 0.0))

        vec = np.array([extract_features(features)], dtype=float)
        loop = asyncio.get_running_loop()
        probs = await loop.run_in_executor(
            None, lambda: self._model.predict_proba(vec)
        )
        # Column 1 = P(label=1) = P(win)
        prob = float(probs[0, 1])
        return float(np.clip(prob, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Periodic retrain
    # ------------------------------------------------------------------

    async def maybe_retrain(self) -> None:
        """
        Call periodically (e.g. every 24 hours).  Retrains only if at
        least _RETRAIN_MIN_NEW_SAMPLES new rows have appeared since the
        last training.
        """
        n = self._count_samples()
        new = n - self._samples_at_last_train
        if new < _RETRAIN_MIN_NEW_SAMPLES:
            logger.debug(
                "Retrain skipped — only %d new samples (need %d).", new, _RETRAIN_MIN_NEW_SAMPLES
            )
            return

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._train)
