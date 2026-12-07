from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from app.config import (
    EXPERIMENT_NAME,
    FEATURE_COLUMNS,
    FEATURE_DATASET_PATH,
    MIN_NEW_CANDLES_FOR_RETRAIN,
    MIN_TRAINING_ROWS,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    OPTUNA_TRIALS,
    SYMBOL,
    TARGET_COLUMN,
    TEST_WINDOW_DAYS,
)
from app.database import get_model_state


def _get_champion_version(client: MlflowClient) -> str | None:
    try:
        version = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        return None
    return str(version.version)


def _skip_training(
    run_id: str,
    ingestion_summary: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    champion_version = _get_champion_version(client)

    with mlflow.start_run(
        run_name="training_skipped",
        tags={
            "pipeline_run_id": run_id,
            "run_role": "training_skipped",
            "status": "skipped",
        },
    ):
        mlflow.log_params(
            {
                "symbol": SYMBOL,
                "interval": "5m",
                "skip_reason": reason,
                "new_rows": int(ingestion_summary.get("new_rows") or 0),
            }
        )
        mlflow.log_metric(
            "dataset_rows",
            float(ingestion_summary.get("dataset_rows") or 0),
        )

    return {
        **ingestion_summary,
        "status": "SKIPPED",
        "message": reason,
        "training_performed": False,
        "champion_version": champion_version,
        "model_name": MODEL_NAME,
        "run_id": run_id,
    }


def _model_from_params(params: dict[str, Any]) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=int(params["max_iter"]),
        learning_rate=float(params["learning_rate"]),
        max_leaf_nodes=int(params["max_leaf_nodes"]),
        l2_regularization=float(params["l2_regularization"]),
        random_state=42,
        early_stopping=False,
    )


def _tune_model(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[dict[str, Any], float]:
    split_index = int(len(X) * 0.8)
    if split_index < 100 or len(X) - split_index < 20:
        return {
            "max_iter": 100,
            "learning_rate": 0.06,
            "max_leaf_nodes": 15,
            "l2_regularization": 0.1,
        }, float("nan")

    X_fit = X.iloc[: split_index - 1]
    y_fit = y.iloc[: split_index - 1]
    X_validation = X.iloc[split_index:]
    y_validation = y.iloc[split_index:]

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_iter": trial.suggest_int("max_iter", 60, 180, step=30),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                0.02,
                0.15,
                log=True,
            ),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 31, step=4),
            "l2_regularization": trial.suggest_float(
                "l2_regularization",
                0.0,
                2.0,
            ),
        }
        model = _model_from_params(params)
        model.fit(X_fit, y_fit)
        predictions = model.predict(X_validation)
        return float(mean_absolute_error(y_validation, predictions))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=OPTUNA_TRIALS, n_jobs=1)
    return study.best_params, float(study.best_value)


def _find_registered_version(
    client: MlflowClient,
    run_id: str,
    model_info: Any,
) -> str:
    if model_info.registered_model_version is not None:
        return str(model_info.registered_model_version)

    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    matching_versions = [version for version in versions if version.run_id == run_id]
    if not matching_versions:
        raise RuntimeError("MLflow сохранил модель, но не вернул номер её версии")
    return str(max(matching_versions, key=lambda version: int(version.version)).version)


def train_compare_and_promote(
    ingestion_summary: dict[str, Any],
) -> dict[str, Any]:
    run_id = str(ingestion_summary["run_id"])
    latest_open_time = ingestion_summary.get("latest_open_time")
    if not latest_open_time or not FEATURE_DATASET_PATH.exists():
        return _skip_training(
            run_id,
            ingestion_summary,
            "Нет закрытых свечей для обучения.",
        )

    dataset = pd.read_csv(
        FEATURE_DATASET_PATH,
        parse_dates=["open_time"],
    )
    dataset["open_time"] = pd.to_datetime(dataset["open_time"], utc=True)
    dataset = dataset.dropna(subset=[*FEATURE_COLUMNS, TARGET_COLUMN])
    dataset = dataset.sort_values("open_time").reset_index(drop=True)
    if len(dataset) < MIN_TRAINING_ROWS:
        return _skip_training(
            run_id,
            ingestion_summary,
            f"Для обучения нужно минимум {MIN_TRAINING_ROWS} готовых строк.",
        )

    latest_candle = pd.to_datetime(latest_open_time, utc=True)
    state = get_model_state(MODEL_NAME)
    last_trained_candle = state.get("last_trained_candle") if state else None
    if last_trained_candle is not None:
        elapsed_candles = (
            latest_candle - pd.to_datetime(last_trained_candle, utc=True)
        ).total_seconds() / 300
        if elapsed_candles < MIN_NEW_CANDLES_FOR_RETRAIN:
            return _skip_training(
                run_id,
                ingestion_summary,
                "Нужно накопить ещё свечи до следующего переобучения.",
            )

    test_cutoff = latest_candle - pd.Timedelta(days=TEST_WINDOW_DAYS)
    training_rows = dataset.loc[
        dataset["open_time"] < test_cutoff - pd.Timedelta(minutes=5)
    ]
    test_rows = dataset.loc[dataset["open_time"] >= test_cutoff]
    if len(training_rows) < MIN_TRAINING_ROWS or len(test_rows) < 100:
        split_index = int(len(dataset) * 0.8)
        training_rows = dataset.iloc[: split_index - 1]
        test_rows = dataset.iloc[split_index:]
    if len(training_rows) < MIN_TRAINING_ROWS or len(test_rows) < 100:
        return _skip_training(
            run_id,
            ingestion_summary,
            "Недостаточно данных для временного разделения train и test.",
        )

    X_train = training_rows.loc[:, FEATURE_COLUMNS]
    y_train = training_rows[TARGET_COLUMN].astype(float)
    X_test = test_rows.loc[:, FEATURE_COLUMNS]
    y_test = test_rows[TARGET_COLUMN].astype(float)
    best_params, tuning_mae = _tune_model(X_train, y_train)
    candidate = _model_from_params(best_params)
    candidate.fit(X_train, y_train)
    candidate_predictions = candidate.predict(X_test)

    candidate_mae = float(mean_absolute_error(y_test, candidate_predictions))
    candidate_rmse = float(np.sqrt(mean_squared_error(y_test, candidate_predictions)))
    baseline_predictions = np.zeros(len(y_test), dtype=float)
    baseline_mae = float(mean_absolute_error(y_test, baseline_predictions))
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, baseline_predictions)))

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    previous_version = _get_champion_version(client)
    production_mae = None
    if previous_version is not None:
        production_model = mlflow.pyfunc.load_model(
            f"models:/{MODEL_NAME}@champion"
        )
        production_predictions = production_model.predict(X_test)
        production_mae = float(mean_absolute_error(y_test, production_predictions))

    promoted = (
        previous_version is None
        or production_mae is None
        or candidate_mae < production_mae
    )
    evaluation = {
        "symbol": SYMBOL,
        "interval": "5m",
        "training_rows": int(len(training_rows)),
        "fresh_test_rows": int(len(test_rows)),
        "fresh_test_from": test_rows["open_time"].iloc[0].isoformat(),
        "fresh_test_through": test_rows["open_time"].iloc[-1].isoformat(),
        "candidate_mae": candidate_mae,
        "candidate_rmse": candidate_rmse,
        "production_mae": production_mae,
        "baseline_mae": baseline_mae,
        "promoted": promoted,
    }

    with mlflow.start_run(
        run_name="candidate_training",
        tags={
            "pipeline_run_id": run_id,
            "run_role": "candidate_training",
            "symbol": SYMBOL,
        },
    ) as active_run:
        mlflow.log_params(
            {
                "symbol": SYMBOL,
                "interval": "5m",
                "training_rows": len(training_rows),
                "fresh_test_rows": len(test_rows),
                "optuna_trials": OPTUNA_TRIALS,
                "max_iter": int(best_params["max_iter"]),
                "learning_rate": float(best_params["learning_rate"]),
                "max_leaf_nodes": int(best_params["max_leaf_nodes"]),
                "l2_regularization": float(best_params["l2_regularization"]),
                "previous_champion_version": previous_version or "none",
            }
        )
        mlflow.log_metrics(
            {
                "candidate_mae": candidate_mae,
                "candidate_rmse": candidate_rmse,
                "baseline_mae": baseline_mae,
                "baseline_rmse": baseline_rmse,
                "optuna_validation_mae": tuning_mae,
                "promoted": float(promoted),
            }
        )
        if production_mae is not None:
            mlflow.log_metric("production_mae", production_mae)
            mlflow.log_metric(
                "mae_improvement_over_production",
                production_mae - candidate_mae,
            )

        model_info = mlflow.sklearn.log_model(
            candidate,
            name="model",
            registered_model_name=MODEL_NAME,
            serialization_format="cloudpickle",
            input_example=X_train.head(3),
            await_registration_for=120,
        )
        mlflow.log_text(
            json.dumps(evaluation, ensure_ascii=False, indent=2),
            "evaluation.json",
        )
        version = _find_registered_version(client, active_run.info.run_id, model_info)
        if promoted:
            client.set_registered_model_alias(
                MODEL_NAME,
                "champion",
                int(version),
            )

    champion_version = version if promoted else previous_version
    return {
        **ingestion_summary,
        "run_id": run_id,
        "status": "TRAINED",
        "message": (
            "Кандидат назначен прод-моделью."
            if promoted
            else "Текущая прод-модель сохранила преимущество."
        ),
        "training_performed": True,
        "candidate_mae": candidate_mae,
        "production_mae": production_mae,
        "baseline_mae": baseline_mae,
        "champion_version": champion_version,
        "candidate_version": version,
        "promoted": promoted,
        "model_name": MODEL_NAME,
        "trained_through": latest_candle.isoformat(),
        "mlflow_run_id": active_run.info.run_id,
        "training_finished_at": datetime.now(timezone.utc).isoformat(),
    }
