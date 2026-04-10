from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

_ENGINE = create_engine("sqlite:///stocksentinel.db", echo=False)


class _Base(DeclarativeBase):
    pass


class SignalLog(_Base):
    __tablename__ = "signals_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    ticker = Column(String(16), nullable=False, index=True)
    signal_type = Column(String(64), nullable=False)
    raw_score = Column(Float, nullable=False)
    calibrated_score_1_10 = Column(Float, nullable=True)
    action = Column(String(32), nullable=False)
    price = Column(Float, nullable=True)
    kelly_fraction = Column(Float, nullable=True)
    evidence_breakdown = Column(Text, nullable=True)  # JSON
    sms_sent = Column(Boolean, nullable=False, default=False)
    outcome = Column(String(32), nullable=True)  # win / loss / open / None


class PortfolioLog(_Base):
    __tablename__ = "portfolio_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    ticker = Column(String(16), nullable=False, index=True)
    action_type = Column(String(16), nullable=False)  # HOLD / ADD / TRIM / SELL
    reason = Column(Text, nullable=True)
    confidence_score = Column(Float, nullable=True)
    price = Column(Float, nullable=True)
    pnl_pct = Column(Float, nullable=True)
    sms_sent = Column(Boolean, nullable=False, default=False)


class NewsLog(_Base):
    __tablename__ = "news_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    source = Column(String(64), nullable=True)
    headline = Column(Text, nullable=False)
    ticker = Column(String(16), nullable=True, index=True)
    sentiment = Column(String(16), nullable=True)   # positive / negative / neutral
    confidence = Column(Float, nullable=True)
    is_emergency = Column(Boolean, nullable=False, default=False)


class CalibrationData(_Base):
    __tablename__ = "calibration_data"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    ticker = Column(String(16), nullable=False, index=True)
    features = Column(Text, nullable=False)  # JSON
    label = Column(Integer, nullable=False)   # 1 = win, 0 = loss
    predicted_prob = Column(Float, nullable=True)


_Base.metadata.create_all(_ENGINE)
_SessionFactory = sessionmaker(bind=_ENGINE)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _since(hours: int) -> datetime:
    return _now_utc() - timedelta(hours=hours)


# ------------------------------------------------------------------ #
# Public insert helpers                                                 #
# ------------------------------------------------------------------ #

def insert_signal(
    ticker: str,
    signal_type: str,
    raw_score: float,
    action: str,
    *,
    calibrated_score_1_10: float | None = None,
    price: float | None = None,
    kelly_fraction: float | None = None,
    evidence_breakdown: dict | None = None,
    sms_sent: bool = False,
) -> int:
    """Insert a signal event and return its row id."""
    with Session(_ENGINE) as session:
        row = SignalLog(
            timestamp=_now_utc(),
            ticker=ticker,
            signal_type=signal_type,
            raw_score=raw_score,
            calibrated_score_1_10=calibrated_score_1_10,
            action=action,
            price=price,
            kelly_fraction=kelly_fraction,
            evidence_breakdown=json.dumps(evidence_breakdown) if evidence_breakdown else None,
            sms_sent=sms_sent,
        )
        session.add(row)
        session.commit()
        return row.id  # type: ignore[return-value]


def insert_portfolio_action(
    ticker: str,
    action_type: str,
    *,
    reason: str | None = None,
    confidence_score: float | None = None,
    price: float | None = None,
    pnl_pct: float | None = None,
    sms_sent: bool = False,
) -> int:
    with Session(_ENGINE) as session:
        row = PortfolioLog(
            timestamp=_now_utc(),
            ticker=ticker,
            action_type=action_type,
            reason=reason,
            confidence_score=confidence_score,
            price=price,
            pnl_pct=pnl_pct,
            sms_sent=sms_sent,
        )
        session.add(row)
        session.commit()
        return row.id  # type: ignore[return-value]


def insert_news(
    headline: str,
    *,
    source: str | None = None,
    ticker: str | None = None,
    sentiment: str | None = None,
    confidence: float | None = None,
    is_emergency: bool = False,
) -> int:
    with Session(_ENGINE) as session:
        row = NewsLog(
            timestamp=_now_utc(),
            source=source,
            headline=headline,
            ticker=ticker,
            sentiment=sentiment,
            confidence=confidence,
            is_emergency=is_emergency,
        )
        session.add(row)
        session.commit()
        return row.id  # type: ignore[return-value]


def insert_calibration_sample(
    ticker: str,
    features: dict,
    label: int,
    *,
    predicted_prob: float | None = None,
) -> int:
    with Session(_ENGINE) as session:
        row = CalibrationData(
            timestamp=_now_utc(),
            ticker=ticker,
            features=json.dumps(features),
            label=label,
            predicted_prob=predicted_prob,
        )
        session.add(row)
        session.commit()
        return row.id  # type: ignore[return-value]


# ------------------------------------------------------------------ #
# Public query helpers                                                  #
# ------------------------------------------------------------------ #

def get_signals_since(hours: int = 24) -> list[SignalLog]:
    cutoff = _since(hours)
    with Session(_ENGINE) as session:
        stmt = select(SignalLog).where(SignalLog.timestamp >= cutoff).order_by(
            SignalLog.timestamp.desc()
        )
        return list(session.scalars(stmt))


def get_portfolio_actions_since(hours: int = 24) -> list[PortfolioLog]:
    cutoff = _since(hours)
    with Session(_ENGINE) as session:
        stmt = select(PortfolioLog).where(PortfolioLog.timestamp >= cutoff).order_by(
            PortfolioLog.timestamp.desc()
        )
        return list(session.scalars(stmt))
