"""Explicit opt-in SQLite storage for analysis results only."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import DateTime, JSON, Integer, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    """SQLAlchemy metadata root."""


class HistoryRecord(Base):
    """One explicitly saved risk assessment; uploaded bytes are never stored."""

    __tablename__ = "analysis_history"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    result: Mapped[dict[str, Any]] = mapped_column(JSON)


_engine = None
_sessions = None


def _session_factory() -> Any:
    global _engine, _sessions
    if _sessions is None:
        url = os.getenv(
            "AUTHENTICITY_DATABASE_URL",
            f"sqlite:///{Path(__file__).resolve().parents[2] / 'history.db'}",
        )
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        _engine = create_engine(url, connect_args=connect_args, future=True)
        Base.metadata.create_all(_engine)
        _sessions = sessionmaker(_engine, expire_on_commit=False)
    return _sessions


def save_result(result: dict[str, Any]) -> dict[str, Any]:
    """Persist a caller-approved result, excluding any raw upload field."""
    sessions = _session_factory()
    # Defense in depth: endpoint accepts only generated analysis+assessment results.
    safe_result = {
        key: value
        for key, value in result.items()
        if key not in {"raw_text", "image_bytes", "upload"}
    }
    with sessions() as session:
        record = HistoryRecord(result=safe_result)
        session.add(record)
        session.commit()
        session.refresh(record)
        return {"id": record.id, "created_at": record.created_at.isoformat()}


def delete_result(record_id: int) -> bool:
    """Delete an explicitly saved row; return false if the id does not exist."""
    sessions = _session_factory()
    with sessions() as session:
        record = session.get(HistoryRecord, record_id)
        if record is None:
            return False
        session.delete(record)
        session.commit()
        return True
