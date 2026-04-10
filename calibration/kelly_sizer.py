"""
calibration/kelly_sizer.py — Kelly Criterion position sizer.
"""
from __future__ import annotations

import numpy as np

from config import Config

_MIN_FRACTION = 0.01
_MAX_FRACTION = 0.25


class KellySizer:
    """
    Computes fractional Kelly position sizes.

    The raw Kelly fraction is scaled by `config.kelly_fraction_multiplier`
    (default 0.5 = half-Kelly) and clamped to [1 %, 25 %] of capital.
    """

    def __init__(self, config: Config) -> None:
        self._multiplier = config.kelly_fraction_multiplier

    def compute_kelly(
        self,
        win_prob: float,
        avg_win_pct: float,
        avg_loss_pct: float,
    ) -> float:
        """
        Kelly formula:  f* = (b·p − q) / b
        where b = avg_win / avg_loss, p = win_prob, q = 1 − p.

        Returns half-Kelly (or whatever multiplier is configured),
        clamped to [0.01, 0.25].
        """
        if avg_loss_pct <= 0 or avg_win_pct <= 0:
            return _MIN_FRACTION

        b = avg_win_pct / avg_loss_pct
        p = win_prob
        q = 1.0 - p

        raw_kelly = (b * p - q) / b
        scaled = raw_kelly * self._multiplier
        return float(np.clip(scaled, _MIN_FRACTION, _MAX_FRACTION))

    @staticmethod
    def format_size_recommendation(
        kelly_fraction: float,
        account_value: float = 10_000.0,
    ) -> str:
        """Human-readable position size recommendation."""
        dollar = kelly_fraction * account_value
        return (
            f"Suggest: {kelly_fraction:.1%} of capital "
            f"(~${dollar:,.0f} at ${account_value:,.0f} account)"
        )
