"""
portfolio/position_tracker.py — Live position state tracker.

Subscribes to TOPIC_PORTFOLIO_SNAPSHOT.  For every position it maintains
a PositionState with trailing stop, ATR, and days-held.  State is
persisted to SQLite so restarts recover without losing trailing-high data.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from config import Config
from core.event_bus import TOPIC_PORTFOLIO_SNAPSHOT, EventBus

if TYPE_CHECKING:
    from data.market_stream import MarketStreamModule

logger = logging.getLogger(__name__)

_DB_PATH = Path("stocksentinel.db")
_DEFAULT_STOP_PCT = 0.08


# ---------------------------------------------------------------------------
# ATR helper (pure)
# ---------------------------------------------------------------------------

def compute_atr_14(bars: list[dict]) -> float:
    """
    Wilder ATR(14) from a list of OHLCV bar dicts.
    Returns 0.0 when there are fewer than 15 bars.
    """
    if len(bars) < 15:
        return 0.0
    recent = bars[-15:]
    true_ranges: list[float] = []
    for i in range(1, len(recent)):
        h = float(recent[i]["high"])
        l = float(recent[i]["low"])
        pc = float(recent[i - 1]["close"])
        true_ranges.append(max(h - l, abs(h - pc), abs(l - pc)))
    return sum(true_ranges[-14:]) / 14.0


# ---------------------------------------------------------------------------
# PositionState
# ---------------------------------------------------------------------------

@dataclass
class PositionState:
    ticker: str
    entry_price: float
    current_price: float
    qty: float
    side: str                          # "long" | "short"
    unrealized_pnl_pct: float
    days_held: int
    trailing_high: float               # highest close seen since entry
    trailing_stop_price: float         # trailing_high * (1 - stop_pct)
    atr_14: float
    first_seen_date: str               # ISO date string
    last_updated: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# SQLite persistence
# ---------------------------------------------------------------------------

def _init_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS position_states (
            ticker      TEXT PRIMARY KEY,
            state_json  TEXT NOT NULL,
            updated_at  TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _load_states(conn: sqlite3.Connection) -> dict[str, PositionState]:
    states: dict[str, PositionState] = {}
    for ticker, state_json, _ in conn.execute("SELECT ticker, state_json, updated_at FROM position_states"):
        try:
            d = json.loads(state_json)
            states[ticker] = PositionState(**d)
        except Exception as exc:
            logger.warning("Failed to restore state for %s: %s", ticker, exc)
    return states


def _save_state(conn: sqlite3.Connection, state: PositionState) -> None:
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """
        INSERT INTO position_states (ticker, state_json, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(ticker) DO UPDATE SET state_json=excluded.state_json, updated_at=excluded.updated_at
        """,
        (state.ticker, json.dumps(state.to_dict()), now),
    )
    conn.commit()


def _delete_state(conn: sqlite3.Connection, ticker: str) -> None:
    conn.execute("DELETE FROM position_states WHERE ticker = ?", (ticker,))
    conn.commit()


# ---------------------------------------------------------------------------
# PositionTracker
# ---------------------------------------------------------------------------

class PositionTracker:
    """
    Maintains in-memory PositionState for every open position.

    - Trailing high / stop are updated on every snapshot.
    - ATR(14) is sourced from the market stream's 15-min bars.
    - Full state is persisted to SQLite on each update.
    """

    def __init__(
        self,
        config: Config,
        bus: EventBus,
        stream: "MarketStreamModule",
        stop_pct: float = _DEFAULT_STOP_PCT,
        db_path: Path = _DB_PATH,
    ) -> None:
        self._config = config
        self._bus = bus
        self._stream = stream
        self._stop_pct = stop_pct
        self._conn = _init_db(db_path)
        # Restored from DB on init; updated live from snapshots
        self._states: dict[str, PositionState] = _load_states(self._conn)
        logger.info(
            "PositionTracker restored %d position states from DB.", len(self._states)
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._bus.subscribe(
            TOPIC_PORTFOLIO_SNAPSHOT, self._on_snapshot, name="PositionTracker"
        )
        logger.info("PositionTracker subscribed to PORTFOLIO_SNAPSHOT.")

    # ------------------------------------------------------------------
    # Handler
    # ------------------------------------------------------------------

    async def _on_snapshot(self, payload: dict) -> None:
        positions: list[dict] = payload.get("positions") or []

        incoming_tickers: set[str] = set()

        for pos in positions:
            ticker = pos.get("ticker") or ""
            if not ticker:
                continue
            incoming_tickers.add(ticker)
            self._update_position(pos)

        # Remove positions that are no longer open
        closed = set(self._states) - incoming_tickers
        for ticker in closed:
            logger.info("Position closed: %s — removing from tracker.", ticker)
            del self._states[ticker]
            _delete_state(self._conn, ticker)

    def _update_position(self, pos: dict) -> None:
        ticker: str = pos["ticker"]
        current_price: float = float(pos.get("current_price") or 0)
        entry_price: float = float(pos.get("avg_entry_price") or 0)
        qty: float = float(pos.get("qty") or 0)
        side: str = pos.get("side") or "long"
        days_held: int = int(pos.get("days_held") or 0)
        first_seen: str = pos.get("first_seen_date") or date.today().isoformat()

        existing = self._states.get(ticker)

        # Trailing high — long positions track highest price; short track lowest
        if existing:
            if side == "long":
                trailing_high = max(existing.trailing_high, current_price)
            else:
                trailing_high = min(existing.trailing_high, current_price)
        else:
            trailing_high = current_price

        trailing_stop = trailing_high * (1.0 - self._stop_pct) if side == "long" \
                        else trailing_high * (1.0 + self._stop_pct)

        # ATR from 15m market stream bars
        atr = self._get_atr(ticker)

        if entry_price > 0:
            if side == "long":
                pnl_pct = (current_price - entry_price) / entry_price * 100
            else:
                pnl_pct = (entry_price - current_price) / entry_price * 100
        else:
            pnl_pct = 0.0

        state = PositionState(
            ticker=ticker,
            entry_price=entry_price,
            current_price=current_price,
            qty=qty,
            side=side,
            unrealized_pnl_pct=round(pnl_pct, 4),
            days_held=days_held,
            trailing_high=trailing_high,
            trailing_stop_price=round(trailing_stop, 4),
            atr_14=round(atr, 4),
            first_seen_date=first_seen,
            last_updated=datetime.now(timezone.utc).isoformat(),
        )

        self._states[ticker] = state
        _save_state(self._conn, state)

        if current_price <= trailing_stop and side == "long":
            logger.warning(
                "TRAILING STOP HIT: %s current=%.2f stop=%.2f (%.1f%% below high)",
                ticker, current_price, trailing_stop,
                (trailing_high - current_price) / trailing_high * 100,
            )
        elif current_price >= trailing_stop and side == "short":
            logger.warning(
                "TRAILING STOP HIT (short): %s current=%.2f stop=%.2f",
                ticker, current_price, trailing_stop,
            )

    def _get_atr(self, ticker: str) -> float:
        """Read 15-min bars from market stream and compute ATR(14)."""
        try:
            sym_state = self._stream.get_state(ticker)
            if sym_state is None or not sym_state.ohlcv_15m:
                return 0.0
            return compute_atr_14(list(sym_state.ohlcv_15m))
        except Exception:
            logger.debug("ATR computation failed for %s.", ticker, exc_info=True)
            return 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_all_positions(self) -> dict[str, PositionState]:
        return dict(self._states)

    def get_position(self, ticker: str) -> PositionState | None:
        return self._states.get(ticker.upper())
