"""CSV ingestion and normalization for intraday OHLCV data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from spy_lab.config import DEFAULT_CLEANED_PARQUET, MARKET_TIMEZONE
from spy_lab.data.storage import save_ohlcv_parquet
from spy_lab.data.validation import REQUIRED_COLUMNS, DataValidationError, validate_ohlcv

PRICE_ALIASES = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
}

TIMESTAMP_ALIASES = {"timestamp", "datetime", "date"}
TIME_ALIASES = {"time"}


def _canonical_name(column: object) -> str:
    return str(column).strip().lower().replace(" ", "_")


def _find_column(columns: list[str], candidates: set[str]) -> str | None:
    for column in columns:
        if _canonical_name(column) in candidates:
            return column
    return None


def _parse_timestamp(series: pd.Series, timezone: str) -> pd.Series:
    timestamps = pd.to_datetime(series, errors="coerce")

    if getattr(timestamps.dt, "tz", None) is None:
        timestamps = timestamps.dt.tz_localize(
            timezone,
            ambiguous="NaT",
            nonexistent="shift_forward",
        )
    else:
        timestamps = timestamps.dt.tz_convert(timezone)

    return timestamps


def normalize_ohlcv_columns(
    df: pd.DataFrame,
    *,
    timezone: str = MARKET_TIMEZONE,
    duplicate_policy: str = "raise",
) -> pd.DataFrame:
    """Normalize a raw CSV dataframe to timestamp/open/high/low/close/volume.

    Common column spellings and case variants are accepted. If separate date and
    time columns are present, they are combined before timestamp parsing.
    """

    if duplicate_policy not in {"raise", "drop"}:
        raise ValueError("duplicate_policy must be either 'raise' or 'drop'.")

    raw = df.copy()
    columns = list(raw.columns)

    date_column = _find_column(columns, {"date"})
    time_column = _find_column(columns, TIME_ALIASES)
    timestamp_column = _find_column(columns, TIMESTAMP_ALIASES)

    if date_column and time_column and date_column != time_column:
        timestamp_values = raw[date_column].astype(str).str.strip() + " " + raw[time_column].astype(str).str.strip()
    elif timestamp_column:
        timestamp_values = raw[timestamp_column]
    else:
        raise DataValidationError(
            "Could not find a timestamp column. Accepted names include timestamp, datetime, date, and date+time."
        )

    normalized = pd.DataFrame({"timestamp": _parse_timestamp(timestamp_values, timezone)})

    renamed_columns = {_canonical_name(column): column for column in raw.columns}
    for canonical in ["open", "high", "low", "close", "volume"]:
        source = renamed_columns.get(canonical)
        if source is None:
            raise DataValidationError(f"Could not find required price/volume column '{canonical}'.")
        normalized[canonical] = pd.to_numeric(raw[source], errors="coerce")

    normalized = normalized.dropna(subset=["timestamp"]).sort_values("timestamp")

    if normalized["timestamp"].duplicated().any():
        if duplicate_policy == "drop":
            normalized = normalized.drop_duplicates(subset=["timestamp"], keep="first")
        else:
            duplicates = int(normalized["timestamp"].duplicated().sum())
            raise DataValidationError(f"Found {duplicates} duplicate timestamps.")

    normalized = normalized.loc[:, REQUIRED_COLUMNS].reset_index(drop=True)
    return validate_ohlcv(normalized)


def ingest_csv(
    csv_path: str | Path,
    *,
    timezone: str = MARKET_TIMEZONE,
    duplicate_policy: str = "raise",
) -> pd.DataFrame:
    """Load, normalize, and validate a raw OHLCV CSV file."""

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file does not exist: {path}")

    raw = pd.read_csv(path)
    return normalize_ohlcv_columns(raw, timezone=timezone, duplicate_policy=duplicate_policy)


def ingest_csv_to_parquet(
    csv_path: str | Path,
    output_path: str | Path = DEFAULT_CLEANED_PARQUET,
    *,
    timezone: str = MARKET_TIMEZONE,
    duplicate_policy: str = "raise",
) -> Path:
    """Ingest a raw CSV file and save normalized OHLCV data as Parquet."""

    cleaned = ingest_csv(csv_path, timezone=timezone, duplicate_policy=duplicate_policy)
    return save_ohlcv_parquet(cleaned, output_path)
