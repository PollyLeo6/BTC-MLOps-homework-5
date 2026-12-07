import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", str(PROJECT_DIR / "data"))).expanduser()
RAW_CANDLES_PATH = DATA_DIR / "raw_candles.csv"
FEATURE_DATASET_PATH = DATA_DIR / "btc_5m_dataset.csv"

BINANCE_BASE_URL = os.getenv(
    "BINANCE_BASE_URL",
    "https://data-api.binance.vision",
).rstrip("/")
SYMBOL = os.getenv("BINANCE_SYMBOL", "BTCUSDT")
INTERVAL = "5m"
INTERVAL_MILLISECONDS = 5 * 60 * 1000
BOOTSTRAP_DAYS = int(os.getenv("BOOTSTRAP_DAYS", "30"))
FETCH_LIMIT = 1000

FEATURE_COLUMNS = (
    "return_1",
    "return_3",
    "return_12",
    "volatility_12",
    "volume_change_1",
    "range_percent",
    "trade_count_change_1",
)
TARGET_COLUMN = "target_next_log_return"
MODEL_NAME = "btc_5m_return"
EXPERIMENT_NAME = "btc_5m_forecast"
MIN_TRAINING_ROWS = 500
MIN_NEW_CANDLES_FOR_RETRAIN = 12
TEST_WINDOW_DAYS = 7
OPTUNA_TRIALS = int(os.getenv("OPTUNA_TRIALS", "5"))

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
STATISTICS_DATABASE_URL = os.getenv(
    "STATISTICS_DATABASE_URL",
    f"sqlite:///{DATA_DIR / 'pipeline_stats.db'}",
)
