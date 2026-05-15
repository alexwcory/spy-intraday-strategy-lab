"""CLI entry points for SPY strategy lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spy_lab.backtesting import BacktestConfig, BacktestEngine
from spy_lab.config import DEFAULT_CLEANED_PARQUET, PROCESSED_DATA_DIR, RAW_DATA_DIR
from spy_lab.data import ingest_csv_to_parquet, load_ohlcv_parquet
from spy_lab.strategies import MovingAverageCrossoverStrategy


def find_default_csv(raw_dir: Path = RAW_DATA_DIR) -> Path | None:
    """Return the only CSV in data/raw, or None if zero or many exist."""

    csv_files = sorted(raw_dir.glob("*.csv"))
    if len(csv_files) == 1:
        return csv_files[0]
    return None


def run_backtest(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv) if args.csv else find_default_csv()
    if csv_path is None:
        print("No CSV path provided and data/raw/ does not contain exactly one CSV file.")
        print("Place your SPY intraday CSV in data/raw/ and rerun, or pass --csv path/to/file.csv.")
        return 1

    if not csv_path.exists():
        print(f"CSV file does not exist: {csv_path}")
        return 1

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    parquet_path = Path(args.parquet)
    if args.force or not parquet_path.exists():
        print(f"Ingesting CSV: {csv_path}")
        ingest_csv_to_parquet(csv_path, parquet_path, duplicate_policy=args.duplicate_policy)
        print(f"Saved cleaned Parquet: {parquet_path}")
    else:
        print(f"Using existing cleaned Parquet: {parquet_path}")

    data = load_ohlcv_parquet(parquet_path)
    strategy = MovingAverageCrossoverStrategy(fast_window=args.fast_window, slow_window=args.slow_window)
    engine = BacktestEngine(
        BacktestConfig(
            initial_cash=args.initial_cash,
            transaction_cost_bps=args.transaction_cost_bps,
            slippage_bps=args.slippage_bps,
        )
    )
    result = engine.run(data, strategy)

    equity_path = PROCESSED_DATA_DIR / "equity_curve.csv"
    trades_path = PROCESSED_DATA_DIR / "trades.csv"
    metrics_path = PROCESSED_DATA_DIR / "metrics.json"

    result.equity_curve.to_csv(equity_path, index=False)
    result.trades.to_csv(trades_path, index=False)
    metrics_path.write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")

    print("\nMetrics")
    print("-------")
    for key, value in result.metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nOutputs")
    print(f"equity_curve: {equity_path}")
    print(f"trades: {trades_path}")
    print(f"metrics: {metrics_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Phase 1 SPY intraday MA crossover backtest.")
    parser.add_argument("--csv", type=str, default=None, help="Path to raw SPY intraday CSV.")
    parser.add_argument("--parquet", type=str, default=str(DEFAULT_CLEANED_PARQUET), help="Cleaned Parquet output path.")
    parser.add_argument("--force", action="store_true", help="Re-ingest CSV even if cleaned Parquet already exists.")
    parser.add_argument(
        "--duplicate-policy",
        choices=["raise", "drop"],
        default="drop",
        help="How to handle duplicate timestamps during ingestion. The runnable demo drops exact timestamp duplicates by default.",
    )
    parser.add_argument("--fast-window", type=int, default=20)
    parser.add_argument("--slow-window", type=int, default=50)
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    parser.add_argument("--transaction-cost-bps", type=float, default=1.0)
    parser.add_argument("--slippage-bps", type=float, default=1.0)
    return parser


def main() -> int:
    parser = build_parser()
    return run_backtest(parser.parse_args())
