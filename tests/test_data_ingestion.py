from __future__ import annotations

import pandas as pd
import pytest

from spy_lab.data.ingestion import normalize_ohlcv_columns
from spy_lab.data.validation import DataValidationError


def test_normalizes_common_ohlcv_columns() -> None:
    raw = pd.DataFrame(
        {
            "Datetime": ["2021-01-04 09:30:00", "2021-01-04 09:31:00"],
            "Open": ["370.0", "371.0"],
            "HIGH": [372.0, 372.5],
            "Low": [369.5, 370.5],
            "Close": [371.5, 372.0],
            "Volume": [1000, 1200],
        }
    )

    normalized = normalize_ohlcv_columns(raw)

    assert list(normalized.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert str(normalized["timestamp"].dt.tz) == "America/New_York"
    assert normalized["open"].tolist() == [370.0, 371.0]


def test_combines_separate_date_and_time_columns() -> None:
    raw = pd.DataFrame(
        {
            "Date": ["2021-01-04", "2021-01-04"],
            "Time": ["09:30:00", "09:31:00"],
            "open": [370.0, 371.0],
            "high": [372.0, 372.0],
            "low": [369.0, 370.0],
            "close": [371.0, 371.5],
            "volume": [100, 200],
        }
    )

    normalized = normalize_ohlcv_columns(raw)

    assert normalized["timestamp"].iloc[0].hour == 9
    assert normalized["timestamp"].iloc[0].minute == 30


def test_rejects_invalid_ohlc_relationships() -> None:
    raw = pd.DataFrame(
        {
            "timestamp": ["2021-01-04 09:30:00"],
            "open": [370.0],
            "high": [369.0],
            "low": [368.0],
            "close": [370.5],
            "volume": [100],
        }
    )

    with pytest.raises(DataValidationError, match="high"):
        normalize_ohlcv_columns(raw)
