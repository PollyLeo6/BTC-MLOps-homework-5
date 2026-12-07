from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np
import pandas as pd
import requests

from app.config import (
    BINANCE_BASE_URL,
    BOOTSTRAP_DAYS,
    DATA_DIR,
    FEATURE_COLUMNS,
    FEATURE_DATASET_PATH,
    FETCH_LIMIT,
    INTERVAL,
    INTERVAL_MILLISECONDS,
    RAW_CANDLES_PATH,
    SYMBOL,
    TARGET_COLUMN,
)


RAW_COLUMNS = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trade_count",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
)

NUMERIC_COLUMNS = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trade_count",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
)


def parse_klines(payload: Sequence[Sequence[Any]]) -> pd.DataFrame:
    parsed_rows = []
    for row in payload:
        if len(row) == len(RAW_COLUMNS):
            parsed_rows.append(dict(zip(RAW_COLUMNS, row)))

    candles = pd.DataFrame(parsed_rows, columns=RAW_COLUMNS)
    if candles.empty:
        return candles

    candles["open_time"] = pd.to_numeric(candles["open_time"], errors="coerce")
    for column in NUMERIC_COLUMNS:
        candles[column] = pd.to_numeric(candles[column], errors="coerce")
    candles["ignore"] = candles["ignore"].astype(str)
    return candles.dropna(subset=["open_time", *NUMERIC_COLUMNS])


def _request_page(
    session: requests.Session,
    start_time_ms: int,
    end_time_ms: int,
) -> list[list[Any]]:
    url = f"{BINANCE_BASE_URL}/api/v3/klines"
    params = {
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "startTime": start_time_ms,
        "endTime": end_time_ms,
        "limit": FETCH_LIMIT,
    }

    for attempt in range(4):
        try:
            response = session.get(url, params=params, timeout=30)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 3:
                    response.raise_for_status()
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else 2**attempt
                time.sleep(min(delay, 30))
                continue

            response.raise_for_status()
            result = response.json()
            if not isinstance(result, list):
                raise ValueError("Binance вернул ответ не в формате списка свечей")
            return result
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)

    return []


def fetch_klines(start_time_ms: int, end_time_ms: int) -> pd.DataFrame:
    pages = []
    next_start_ms = start_time_ms

    with requests.Session() as session:
        while next_start_ms <= end_time_ms:
            payload = _request_page(session, next_start_ms, end_time_ms)
            page = parse_klines(payload)
            if page.empty:
                break

            pages.append(page)
            last_open_time = int(page["open_time"].max())
            updated_start_ms = last_open_time + INTERVAL_MILLISECONDS
            if updated_start_ms <= next_start_ms:
                raise RuntimeError("Не удалось перейти к следующей странице свечей")
            next_start_ms = updated_start_ms

    if not pages:
        return pd.DataFrame(columns=RAW_COLUMNS)
    return pd.concat(pages, ignore_index=True)


def _read_raw_candles() -> pd.DataFrame:
    if not RAW_CANDLES_PATH.exists():
        return pd.DataFrame(columns=RAW_COLUMNS)
    return pd.read_csv(RAW_CANDLES_PATH)


def _clean_candles(candles: pd.DataFrame, now_ms: int) -> pd.DataFrame:
    if candles.empty:
        return pd.DataFrame(columns=RAW_COLUMNS)

    cleaned = candles.copy()
    cleaned["open_time"] = pd.to_numeric(cleaned["open_time"], errors="coerce")
    for column in NUMERIC_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=["open_time", *NUMERIC_COLUMNS])
    cleaned = cleaned.loc[
        (cleaned["close_time"] < now_ms)
        & (cleaned["open"] > 0)
        & (cleaned["close"] > 0)
        & (cleaned["high"] >= cleaned["low"])
        & (cleaned["volume"] >= 0)
    ]
    cleaned["open_time"] = cleaned["open_time"].astype("int64")
    cleaned["trade_count"] = cleaned["trade_count"].astype("int64")
    cleaned = cleaned.sort_values("open_time")
    return cleaned.drop_duplicates(subset=["open_time"], keep="last").reset_index(drop=True)


def build_feature_dataset(candles: pd.DataFrame) -> pd.DataFrame:
    if candles.empty:
        return pd.DataFrame(
            columns=["open_time", "close", *FEATURE_COLUMNS, TARGET_COLUMN]
        )

    dataset = candles.copy()
    dataset["open_time"] = pd.to_datetime(
        dataset["open_time"],
        unit="ms",
        utc=True,
    )
    close = dataset["close"].astype(float)
    dataset["return_1"] = np.log((close / close.shift(1)).where(close.shift(1) > 0))
    dataset["return_3"] = np.log((close / close.shift(3)).where(close.shift(3) > 0))
    dataset["return_12"] = np.log((close / close.shift(12)).where(close.shift(12) > 0))
    dataset["volatility_12"] = dataset["return_1"].rolling(12).std()
    dataset["volume_change_1"] = np.log1p(
        dataset["volume"].astype(float).clip(lower=0)
    ).diff()
    dataset["range_percent"] = (
        (dataset["high"].astype(float) - dataset["low"].astype(float))
        / dataset["open"].astype(float)
    )
    dataset["trade_count_change_1"] = np.log1p(
        dataset["trade_count"].astype(float).clip(lower=0)
    ).diff()
    next_close = close.shift(-1)
    dataset[TARGET_COLUMN] = np.log((next_close / close).where(close > 0))

    keep_columns = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "trade_count",
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]
    return dataset.loc[:, keep_columns].replace([np.inf, -np.inf], np.nan)


def _write_csv_atomically(frame: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    frame.to_csv(temporary_path, index=False)
    temporary_path.replace(path)


def fetch_and_prepare(run_id: str) -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    old_candles = _read_raw_candles()

    if old_candles.empty:
        start_time_ms = now_ms - BOOTSTRAP_DAYS * 24 * 60 * 60 * 1000
    else:
        previous_latest = int(pd.to_numeric(old_candles["open_time"]).max())
        start_time_ms = max(0, previous_latest - 2 * INTERVAL_MILLISECONDS)

    fetched = fetch_klines(start_time_ms, now_ms)
    combined = pd.concat([old_candles, fetched], ignore_index=True)
    cleaned = _clean_candles(combined, now_ms)
    old_open_times = set(
        pd.to_numeric(
            old_candles.get("open_time", pd.Series(dtype="int64")),
            errors="coerce",
        )
        .dropna()
        .astype("int64")
        .tolist()
    )
    new_rows = int((~cleaned["open_time"].isin(old_open_times)).sum())

    _write_csv_atomically(cleaned, RAW_CANDLES_PATH)
    dataset = build_feature_dataset(cleaned)
    _write_csv_atomically(dataset, FEATURE_DATASET_PATH)

    latest_open_time = None
    if not dataset.empty:
        latest_open_time = dataset["open_time"].iloc[-1].isoformat()

    return {
        "run_id": run_id,
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "new_rows": new_rows,
        "dataset_rows": int(len(dataset)),
        "latest_open_time": latest_open_time,
        "dataset_path": str(FEATURE_DATASET_PATH),
    }