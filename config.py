from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key, str(default)).lower()
    return val in ("1", "true", "yes")


def _int(key: str, default: int) -> int:
    return int(os.getenv(key, str(default)))


def _float(key: str, default: float) -> float:
    return float(os.getenv(key, str(default)))


def _str(key: str, default: str = "") -> str:
    return os.getenv(key, default)


def _list(key: str, default: list[str]) -> list[str]:
    raw = os.getenv(key, "")
    if not raw:
        return default
    return [t.strip() for t in raw.split(",") if t.strip()]


def _pairs(key: str, default: list[tuple[str, str]]) -> list[tuple[str, str]]:
    raw = os.getenv(key, "")
    if not raw:
        return default
    result: list[tuple[str, str]] = []
    for pair in raw.split("|"):
        parts = pair.split(":")
        if len(parts) == 2:
            result.append((parts[0].strip(), parts[1].strip()))
    return result or default


@dataclass
class Config:
    # --- Alpaca ---
    alpaca_api_key: str = field(default_factory=lambda: _str("ALPACA_API_KEY"))
    alpaca_secret_key: str = field(default_factory=lambda: _str("ALPACA_SECRET_KEY"))
    alpaca_paper_trading: bool = field(
        default_factory=lambda: _bool("ALPACA_PAPER_TRADING", default=True)
    )

    # --- Twilio ---
    twilio_account_sid: str = field(default_factory=lambda: _str("TWILIO_ACCOUNT_SID"))
    twilio_auth_token: str = field(default_factory=lambda: _str("TWILIO_AUTH_TOKEN"))
    twilio_from_number: str = field(default_factory=lambda: _str("TWILIO_FROM_NUMBER"))
    twilio_to_number: str = field(default_factory=lambda: _str("TWILIO_TO_NUMBER"))

    # --- News ---
    newsapi_key: str = field(default_factory=lambda: _str("NEWSAPI_KEY"))

    # --- HuggingFace / FinBERT ---
    hf_token: str = field(default_factory=lambda: _str("HF_TOKEN", default=""))
    use_finbert: bool = field(default_factory=lambda: _bool("USE_FINBERT", default=True))

    # --- Reddit (optional) ---
    reddit_client_id: str = field(default_factory=lambda: _str("REDDIT_CLIENT_ID", default=""))
    reddit_client_secret: str = field(
        default_factory=lambda: _str("REDDIT_CLIENT_SECRET", default="")
    )
    reddit_user_agent: str = field(
        default_factory=lambda: _str("REDDIT_USER_AGENT", default="")
    )

    # --- SentimentRadar (optional) ---
    sentimentradar_key: str = field(
        default_factory=lambda: _str("SENTIMENTRADAR_KEY", default="")
    )

    # --- Signal scoring ---
    signal_score_threshold: int = field(
        default_factory=lambda: _int("SIGNAL_SCORE_THRESHOLD", default=7)
    )

    # --- Watchlist ---
    watchlist: list[str] = field(
        default_factory=lambda: _list(
            "WATCHLIST",
            default=[
                "AAPL", "MSFT", "NVDA", "TSLA", "SPY", "QQQ", "META",
                "AMZN", "GOOGL", "JPM", "BAC", "GS", "XOM", "CVX",
                "BABA", "AMD", "NFLX", "DIS", "WMT", "V",
            ],
        )
    )

    # --- Pairs trading ---
    pairs_list: list[tuple[str, str]] = field(
        default_factory=lambda: _pairs(
            "PAIRS_LIST",
            default=[
                ("XOM", "CVX"),
                ("JPM", "BAC"),
                ("AAPL", "MSFT"),
                ("AMZN", "GOOGL"),
            ],
        )
    )

    # --- FOMC 2026 meeting dates (remaining) ---
    fomc_2026_dates: list[str] = field(
        default_factory=lambda: [
            "2026-04-28", "2026-04-29",
            "2026-06-16", "2026-06-17",
            "2026-07-28", "2026-07-29",
            "2026-09-15", "2026-09-16",
            "2026-10-27", "2026-10-28",
        ]
    )

    # --- Risk management ---
    kelly_fraction_multiplier: float = field(
        default_factory=lambda: _float("KELLY_FRACTION_MULTIPLIER", default=0.5)
    )
    position_hold_warning_days: int = field(
        default_factory=lambda: _int("POSITION_HOLD_WARNING_DAYS", default=30)
    )
    stop_loss_pct: float = field(
        default_factory=lambda: _float("STOP_LOSS_PCT", default=0.08)
    )
    trim_gain_pct: float = field(
        default_factory=lambda: _float("TRIM_GAIN_PCT", default=0.25)
    )

    # ------------------------------------------------------------------ #
    # Credential helpers — modules call these at startup to self-disable   #
    # ------------------------------------------------------------------ #

    def has_reddit_credentials(self) -> bool:
        return bool(self.reddit_client_id and self.reddit_client_secret)

    def has_sentimentradar_credentials(self) -> bool:
        return bool(self.sentimentradar_key)
