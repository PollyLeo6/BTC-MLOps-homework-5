from __future__ import annotations

import math
import threading
from datetime import datetime, timezone

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from app.config import (
    FEATURE_COLUMNS,
    FEATURE_DATASET_PATH,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    SYMBOL,
)
from app.database import create_tables


app = FastAPI(
    title="Прогноз BTC/USDT",
    description="Прогноз цены закрытия следующей пятиминутной свечи.",
    version="1.0.0",
)

_model_lock = threading.Lock()
_cached_model = None
_cached_version: str | None = None


@app.on_event("startup")
def initialize_statistics_database() -> None:
    create_tables()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _get_champion_model():
    global _cached_model, _cached_version

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    try:
        version = str(client.get_model_version_by_alias(MODEL_NAME, "champion").version)
    except MlflowException as error:
        raise HTTPException(
            status_code=503,
            detail="Прод-модель ещё не создана. Дождитесь первого обучения в Airflow.",
        ) from error

    if _cached_model is None or _cached_version != version:
        with _model_lock:
            if _cached_model is None or _cached_version != version:
                try:
                    _cached_model = mlflow.pyfunc.load_model(
                        f"models:/{MODEL_NAME}/{version}"
                    )
                    _cached_version = version
                except MlflowException as error:
                    raise HTTPException(
                        status_code=503,
                        detail="MLflow не смог загрузить прод-модель.",
                    ) from error

    return _cached_model, _cached_version


@app.get("/predict")
def predict_next_candle() -> dict[str, object]:
    if not FEATURE_DATASET_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="CSV с данными пока не создан. Запустите DAG в Airflow.",
        )

    dataset = pd.read_csv(
        FEATURE_DATASET_PATH,
        parse_dates=["open_time"],
    )
    dataset["open_time"] = pd.to_datetime(dataset["open_time"], utc=True)
    available = dataset.dropna(subset=[*FEATURE_COLUMNS, "close"])
    if available.empty:
        raise HTTPException(
            status_code=503,
            detail="Пока недостаточно свечей для расчёта признаков.",
        )

    latest = available.iloc[-1]
    model, version = _get_champion_model()
    features = pd.DataFrame(
        [{column: float(latest[column]) for column in FEATURE_COLUMNS}],
        columns=FEATURE_COLUMNS,
    )
    predicted_log_return = float(np.asarray(model.predict(features)).reshape(-1)[0])
    if not math.isfinite(predicted_log_return):
        raise HTTPException(
            status_code=503,
            detail="Модель вернула некорректное значение.",
        )

    current_close = float(latest["close"])
    predicted_close = current_close * math.exp(predicted_log_return)
    return {
        "symbol": SYMBOL,
        "interval": "5m",
        "last_candle_open_time": latest["open_time"].isoformat(),
        "last_close": current_close,
        "predicted_log_return": predicted_log_return,
        "predicted_change_percent": (math.exp(predicted_log_return) - 1) * 100,
        "predicted_next_close": predicted_close,
        "model_name": MODEL_NAME,
        "model_version": version,
        "served_at": datetime.now(timezone.utc).isoformat(),
    }
