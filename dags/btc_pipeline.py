from __future__ import annotations

from datetime import timedelta

from airflow.decorators import dag, task
from airflow.operators.python import get_current_context
from airflow.utils.trigger_rule import TriggerRule
import pendulum

from app.data_pipeline import fetch_and_prepare
from app.database import record_pipeline_run
from app.training import train_compare_and_promote


@dag(
    dag_id="btc_5m_mlops_pipeline",
    description="Собрать свечи BTC/USDT, обучить и сравнить модель.",
    schedule="*/5 * * * *",
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=1),
    },
    tags=["mlops", "binance", "btc"],
)
def btc_5m_mlops_pipeline():
    @task
    def collect_and_prepare() -> dict:
        context = get_current_context()
        run_id = context["dag_run"].run_id
        return fetch_and_prepare(run_id)

    @task
    def train_compare_promote(ingestion_summary: dict) -> dict:
        return train_compare_and_promote(ingestion_summary)

    @task(trigger_rule=TriggerRule.ALL_DONE)
    def save_run_statistics() -> None:
        context = get_current_context()
        task_instance = context["ti"]
        dag_run = context["dag_run"]
        ingestion_summary = task_instance.xcom_pull(
            task_ids="collect_and_prepare"
        )
        training_summary = task_instance.xcom_pull(
            task_ids="train_compare_promote"
        )
        task_states = {
            instance.task_id: instance.state
            for instance in dag_run.get_task_instances()
        }

        if training_summary:
            summary = dict(training_summary)
        elif ingestion_summary:
            summary = dict(ingestion_summary)
            summary.update(
                {
                    "status": "FAILED",
                    "message": "Не удалось обучить модель. Подробности есть в логе задачи Airflow.",
                    "training_performed": False,
                }
            )
        else:
            summary = {
                "run_id": dag_run.run_id,
                "status": "FAILED",
                "symbol": "BTCUSDT",
                "interval": "5m",
                "new_rows": 0,
                "dataset_rows": 0,
                "message": "Не удалось загрузить данные. Подробности есть в логе задачи Airflow.",
                "training_performed": False,
            }

        if (
            task_states.get("collect_and_prepare") != "success"
            or task_states.get("train_compare_promote") not in {"success", "skipped"}
        ):
            summary["status"] = "FAILED"

        logical_date = context.get("logical_date")
        summary["run_at"] = (
            logical_date.in_timezone("UTC")
            if logical_date is not None
            else pendulum.now("UTC")
        )
        record_pipeline_run(summary)

    ingestion_result = collect_and_prepare()
    training_result = train_compare_promote(ingestion_result)
    stats_result = save_run_statistics()
    ingestion_result >> stats_result
    training_result >> stats_result


btc_5m_mlops_pipeline()
