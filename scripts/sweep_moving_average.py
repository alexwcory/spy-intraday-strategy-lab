"""Run a small moving-average crossover parameter sweep."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spy_lab.backtesting import BacktestConfig, BacktestEngine, filter_by_date
from spy_lab.config import DEFAULT_CLEANED_PARQUET, PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DATA_DIR
from spy_lab.data import ingest_csv_to_parquet, load_ohlcv_parquet
from spy_lab.strategies import MovingAverageCrossoverStrategy


FAST_WINDOWS = [10, 20, 50, 100]
SLOW_WINDOWS = [50, 100, 200, 500]


def find_default_csv(raw_dir: Path = RAW_DATA_DIR) -> Path | None:
    csv_files = sorted(raw_dir.glob("*.csv"))
    if len(csv_files) == 1:
        return csv_files[0]
    return None


def ensure_parquet(args: argparse.Namespace) -> Path:
    parquet_path = Path(args.parquet)
    csv_path = Path(args.csv) if args.csv else find_default_csv()

    if args.force or not parquet_path.exists():
        if csv_path is None:
            raise FileNotFoundError(
                "No cleaned Parquet exists and data/raw/ does not contain exactly one CSV. "
                "Pass --csv or run scripts/run_backtest.py first."
            )
        print(f"Ingesting CSV: {csv_path}")
        ingest_csv_to_parquet(csv_path, parquet_path, duplicate_policy=args.duplicate_policy)
    return parquet_path


def run_sweep(args: argparse.Namespace) -> pd.DataFrame:
    parquet_path = ensure_parquet(args)
    data = load_ohlcv_parquet(parquet_path)
    data = filter_by_date(data, args.start_date, args.end_date)
    if data.empty:
        raise ValueError("No rows remain after applying --start-date/--end-date filters.")

    rows: list[dict[str, float | int | str]] = []
    configs = [
        ("zero_cost", BacktestConfig(args.initial_cash, transaction_cost_bps=0.0, slippage_bps=0.0)),
        (
            "configured_cost",
            BacktestConfig(
                args.initial_cash,
                transaction_cost_bps=args.transaction_cost_bps,
                slippage_bps=args.slippage_bps,
            ),
        ),
    ]

    for cost_model, config in configs:
        engine = BacktestEngine(config)
        for fast_window in FAST_WINDOWS:
            for slow_window in SLOW_WINDOWS:
                if fast_window >= slow_window:
                    continue
                strategy = MovingAverageCrossoverStrategy(fast_window=fast_window, slow_window=slow_window)
                result = engine.run(data, strategy)
                rows.append(
                    {
                        "cost_model": cost_model,
                        "fast_window": fast_window,
                        "slow_window": slow_window,
                        "total_return": result.metrics["total_return"],
                        "sharpe_ratio": result.metrics["sharpe_ratio"],
                        "max_drawdown": result.metrics["max_drawdown"],
                        "number_of_trades": result.metrics["number_of_trades"],
                        "win_rate": result.metrics["win_rate"],
                        "exposure": result.metrics["exposure"],
                    }
                )
                print(
                    f"{cost_model} fast={fast_window} slow={slow_window} "
                    f"return={result.metrics['total_return']:.6f} trades={result.metrics['number_of_trades']}"
                )

    results = pd.DataFrame(rows)
    REPORTS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DATA_DIR / "ma_sweep_results.csv"
    results.to_csv(output_path, index=False)
    print(f"Saved sweep results: {output_path}")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sweep moving-average crossover parameters.")
    parser.add_argument("--csv", type=str, default=None, help="Path to raw SPY intraday CSV.")
    parser.add_argument("--parquet", type=str, default=str(DEFAULT_CLEANED_PARQUET), help="Cleaned Parquet path.")
    parser.add_argument("--force", action="store_true", help="Re-ingest CSV before running the sweep.")
    parser.add_argument("--duplicate-policy", choices=["raise", "drop"], default="drop")
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    parser.add_argument("--transaction-cost-bps", type=float, default=1.0)
    parser.add_argument("--slippage-bps", type=float, default=1.0)
    parser.add_argument("--start-date", type=str, default=None, help="Inclusive start timestamp/date filter.")
    parser.add_argument("--end-date", type=str, default=None, help="Inclusive end timestamp/date filter.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    run_sweep(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
