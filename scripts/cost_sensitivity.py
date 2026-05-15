"""Run moving-average strategy cost and slippage sensitivity scenarios."""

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


COST_BPS_SCENARIOS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]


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
            raise FileNotFoundError("Pass --csv or create the cleaned Parquet file first.")
        print(f"Ingesting CSV: {csv_path}")
        ingest_csv_to_parquet(csv_path, parquet_path, duplicate_policy=args.duplicate_policy)
    return parquet_path


def run_cost_sensitivity(args: argparse.Namespace) -> pd.DataFrame:
    parquet_path = ensure_parquet(args)
    data = load_ohlcv_parquet(parquet_path)
    data = filter_by_date(data, args.start_date, args.end_date)
    if data.empty:
        raise ValueError("No rows remain after applying --start-date/--end-date filters.")

    strategy = MovingAverageCrossoverStrategy(fast_window=args.fast_window, slow_window=args.slow_window)
    rows: list[dict[str, float | int]] = []

    for bps in COST_BPS_SCENARIOS:
        config = BacktestConfig(
            initial_cash=args.initial_cash,
            transaction_cost_bps=bps,
            slippage_bps=bps,
        )
        result = BacktestEngine(config).run(data, strategy)
        rows.append(
            {
                "cost_slippage_bps": bps,
                "total_return": result.metrics["total_return"],
                "cagr": result.metrics["cagr"],
                "sharpe_ratio": result.metrics["sharpe_ratio"],
                "max_drawdown": result.metrics["max_drawdown"],
                "number_of_trades": result.metrics["number_of_trades"],
                "average_trade_return": result.metrics["average_trade_return"],
                "total_estimated_costs": float(result.trades["fee"].sum()) if not result.trades.empty else 0.0,
                "total_estimated_slippage": float(result.trades["slippage_impact"].sum()) if not result.trades.empty else 0.0,
            }
        )
        print(
            f"bps={bps:g} return={result.metrics['total_return']:.6f} "
            f"sharpe={result.metrics['sharpe_ratio']:.6f} trades={result.metrics['number_of_trades']}"
        )

    output = pd.DataFrame(rows)
    REPORTS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DATA_DIR / "cost_sensitivity.csv"
    output.to_csv(output_path, index=False)
    print(f"Saved cost sensitivity: {output_path}")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run cost sensitivity for the MA crossover strategy.")
    parser.add_argument("--csv", type=str, default=None, help="Path to raw SPY intraday CSV.")
    parser.add_argument("--parquet", type=str, default=str(DEFAULT_CLEANED_PARQUET), help="Cleaned Parquet path.")
    parser.add_argument("--force", action="store_true", help="Re-ingest CSV before running.")
    parser.add_argument("--duplicate-policy", choices=["raise", "drop"], default="drop")
    parser.add_argument("--fast-window", type=int, default=20)
    parser.add_argument("--slow-window", type=int, default=50)
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    return parser


def main() -> int:
    run_cost_sensitivity(build_parser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
