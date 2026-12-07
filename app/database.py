from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import STATISTICS_DATABASE_URL


Base = declarative_base()
engine = create_engine(
    STATISTICS_DATABASE_URL,
    pool_pre_ping=True,
    future=True,
)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)


class PipelineRun(Base):
    __tablename__ = "pipeline_runs"

    id = Column(Integer, primary_key=True)
    run_id = Column(String(255), unique=True, nullable=False, index=True)
    run_at = Column(DateTime(timezone=True), nullable=False, index=True)
    status = Column(String(32), nullable=False)
    symbol = Column(String(32), nullable=False)
    interval = Column(String(8), nullable=False)
    new_rows = Column(Integer, nullable=False, default=0)
    dataset_rows = Column(Integer, nullable=False, default=0)
    candidate_mae = Column(Float, nullable=True)
    production_mae = Column(Float, nullable=True)
    baseline_mae = Column(Float, nullable=True)
    champion_version = Column(String(32), nullable=True)
    promoted = Column(Boolean, nullable=False, default=False)
    message = Column(Text, nullable=True)


class ModelState(Base):
    __tablename__ = "model_state"

    model_name = Column(String(128), primary_key=True)
    production_version = Column(String(32), nullable=True)
    production_mae = Column(Float, nullable=True)
    last_trained_candle = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False)


def create_tables() -> None:
    Base.metadata.create_all(bind=engine)


def _to_utc_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def get_model_state(model_name: str) -> dict[str, Any] | None:
    create_tables()
    with SessionLocal() as session:
        state = session.get(ModelState, model_name)
        if state is None:
            return None
        return {
            "production_version": state.production_version,
            "production_mae": state.production_mae,
            "last_trained_candle": state.last_trained_candle,
        }


def record_pipeline_run(summary: dict[str, Any]) -> None:
    create_tables()
    run_id = str(summary["run_id"])
    run_at = _to_utc_datetime(summary.get("run_at")) or datetime.now(timezone.utc)
    promoted = bool(summary.get("promoted", False))

    with SessionLocal.begin() as session:
        run = session.query(PipelineRun).filter_by(run_id=run_id).one_or_none()
        if run is None:
            run = PipelineRun(run_id=run_id, run_at=run_at)
            session.add(run)

        run.run_at = run_at
        run.status = str(summary.get("status", "UNKNOWN"))
        run.symbol = str(summary.get("symbol", "BTCUSDT"))
        run.interval = str(summary.get("interval", "5m"))
        run.new_rows = int(summary.get("new_rows") or 0)
        run.dataset_rows = int(summary.get("dataset_rows") or 0)
        run.candidate_mae = summary.get("candidate_mae")
        run.production_mae = summary.get("production_mae")
        run.baseline_mae = summary.get("baseline_mae")
        run.champion_version = (
            str(summary["champion_version"])
            if summary.get("champion_version") is not None
            else None
        )
        run.promoted = promoted
        run.message = summary.get("message")

        should_update_model_state = (
            promoted
            or summary.get("training_performed", False)
            or summary.get("champion_version") is not None
        )
        if should_update_model_state:
            state = session.get(ModelState, str(summary.get("model_name", "btc_5m_return")))
            if state is None:
                state = ModelState(
                    model_name=str(summary.get("model_name", "btc_5m_return")),
                    updated_at=run_at,
                )
                session.add(state)

            if summary.get("champion_version") is not None:
                state.production_version = str(summary["champion_version"])
            current_production_mae = (
                summary.get("candidate_mae")
                if promoted and summary.get("candidate_mae") is not None
                else summary.get("production_mae")
            )
            if current_production_mae is not None:
                state.production_mae = float(current_production_mae)
            if summary.get("training_performed") and summary.get("trained_through"):
                state.last_trained_candle = _to_utc_datetime(summary["trained_through"])
            state.updated_at = run_at
