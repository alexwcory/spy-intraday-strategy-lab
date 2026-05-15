"""Validation helpers for normalized OHLCV data."""

from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


class DataValidationError(ValueError):
    """Raised when market data fails validation."""


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Validate normalized OHLCV data and return a copy with canonical ordering.

    The input is expected to contain timestamp-aware bars in columns:
    timestamp, open, high, low, close, and volume.
    """

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required OHLCV columns: {missing}")

    validated = df.loc[:, REQUIRED_COLUMNS].copy()

    if validated.empty:
        raise DataValidationError("OHLCV data is empty after normalization.")

    if validated["timestamp"].isna().any():
        raise DataValidationError("Timestamp column contains unparseable values.")

    for column in ["open", "high", "low", "close", "volume"]:
        if validated[column].isna().any():
            bad_count = int(validated[column].isna().sum())
            raise DataValidationError(f"Column '{column}' contains {bad_count} non-numeric or missing values.")

    if validated["timestamp"].duplicated().any():
        duplicates = int(validated["timestamp"].duplicated().sum())
        raise DataValidationError(f"Found {duplicates} duplicate timestamps.")

    high_invalid = (
        (validated["high"] < validated["open"])
        | (validated["high"] < validated["close"])
        | (validated["high"] < validated["low"])
    )
    if high_invalid.any():
        raise DataValidationError(f"Found {int(high_invalid.sum())} rows where high is below OHLC values.")

    low_invalid = (
        (validated["low"] > validated["open"])
        | (validated["low"] > validated["close"])
        | (validated["low"] > validated["high"])
    )
    if low_invalid.any():
        raise DataValidationError(f"Found {int(low_invalid.sum())} rows where low is above OHLC values.")

    negative_volume = validated["volume"] < 0
    if negative_volume.any():
        raise DataValidationError(f"Found {int(negative_volume.sum())} rows with negative volume.")

    return validated.sort_values("timestamp").reset_index(drop=True)
