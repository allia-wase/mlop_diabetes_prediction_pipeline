"""SQLite persistence for uploaded retraining data and retraining run history."""
from __future__ import annotations

import datetime
from pathlib import Path

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, Boolean, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

from src.preprocessing import FEATURE_COLUMNS, TARGET_COLUMN

DB_DIR = Path(__file__).resolve().parent.parent / "data" / "db"
DB_PATH = DB_DIR / "retraining.db"


class Base(DeclarativeBase):
    pass


class UploadBatch(Base):
    __tablename__ = "upload_batches"

    id = Column(Integer, primary_key=True)
    filename = Column(String, nullable=False)
    uploaded_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))
    row_count = Column(Integer, nullable=False)
    used_for_retraining = Column(Boolean, default=False)

    rows = relationship("UploadedRow", back_populates="batch", cascade="all, delete-orphan")


class UploadedRow(Base):
    __tablename__ = "uploaded_rows"

    id = Column(Integer, primary_key=True)
    batch_id = Column(Integer, ForeignKey("upload_batches.id"), nullable=False)
    batch = relationship("UploadBatch", back_populates="rows")

    # dynamically declared feature columns below at class-definition time
    for _col in FEATURE_COLUMNS + [TARGET_COLUMN]:
        locals()[_col] = Column(Float, nullable=False)
    del _col


class RetrainingRun(Base):
    __tablename__ = "retraining_runs"

    id = Column(Integer, primary_key=True)
    run_at = Column(DateTime, default=datetime.datetime.utcnow)
    n_new_rows = Column(Integer, nullable=False)
    metrics_before_json = Column(Text, nullable=False)
    metrics_after_json = Column(Text, nullable=False)


_engine = None
_SessionLocal = None


def get_engine():
    global _engine
    if _engine is None:
        DB_DIR.mkdir(parents=True, exist_ok=True)
        _engine = create_engine(f"sqlite:///{DB_PATH}", future=True)
        Base.metadata.create_all(_engine)
    return _engine


def get_session() -> Session:
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), future=True)
    return _SessionLocal()
