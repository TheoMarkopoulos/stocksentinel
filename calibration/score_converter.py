"""
calibration/score_converter.py — Probability → integer score mapping.
"""
from __future__ import annotations

_LABELS: dict[int, str] = {
    10: "Extremely High Confidence",
    9: "High Confidence",
    8: "High Confidence",
    7: "Threshold Met",
    6: "Moderate — Watch Only",
    5: "Moderate — Watch Only",
    4: "Low — Skip",
    3: "Low — Skip",
    2: "Low — Skip",
    1: "Low — Skip",
}


def to_1_10_score(probability: float) -> int:
    """Map a [0.0, 1.0] probability to an integer 1–10."""
    return max(1, min(10, round(probability * 10)))


def score_to_action(score: int, direction: str) -> str:
    """Return a human-readable action recommendation."""
    if score >= 7:
        return f"FIRE ALERT ({direction})"
    if score >= 5:
        return "LOG ONLY — BORDERLINE"
    return "DISCARD — LOW CONFIDENCE"


def get_score_label(score: int) -> str:
    """Descriptive label for a 1–10 score."""
    return _LABELS.get(score, "Low — Skip")
