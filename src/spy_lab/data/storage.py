"""Storage helpers for cleaned OHLCV data."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd


def save_ohlcv_parquet(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Persist normalized OHLCV data to a Parquet file."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    return path


def load_ohlcv_parquet(path: str | Path) -> pd.DataFrame:
    """Load normalized OHLCV data from Parquet."""

    parquet_path = Path(path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file does not exist: {parquet_path}")
    return pd.read_parquet(parquet_path, engine="pyarrow")


def query_parquet(path: str | Path, sql: str) -> pd.DataFrame:
    """Run a DuckDB SQL query against a processed Parquet file.

    Use the table name `ohlcv` in the query.
    """

    parquet_path = Path(path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file does not exist: {parquet_path}")

    with duckdb.connect(database=":memory:") as connection:
        connection.execute("CREATE VIEW ohlcv AS SELECT * FROM read_parquet(?)", [str(parquet_path)])
        return connection.execute(sql).fetchdf()
