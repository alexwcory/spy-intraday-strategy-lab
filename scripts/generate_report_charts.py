"""Generate matplotlib report charts from processed diagnostics artifacts."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spy_lab.backtesting.metrics import calculate_drawdown_series

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROCESSED_DIR / "reports"
FIGURES_DIR = PROCESSED_DIR / "figures"


def save_current(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def require_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"Skipping missing input: {path}")
        return None
    return pd.read_csv(path)


def downsample(frame: pd.DataFrame, max_rows: int = 25_000) -> pd.DataFrame:
    """Downsample dense intraday frames for plotting only."""

    if len(frame) <= max_rows:
        return frame
    positions = np.linspace(0, len(frame) - 1, max_rows).astype(int)
    return frame.iloc[positions].copy()


def plot_equity_curve() -> None:
    strategy = require_csv(REPORTS_DIR / "equity_curve.csv")
    buy_hold = require_csv(REPORTS_DIR / "buy_hold_equity_curve.csv")
    if strategy is None or buy_hold is None:
        return
    strategy["timestamp"] = pd.to_datetime(strategy["timestamp"], utc=True)
    buy_hold["timestamp"] = pd.to_datetime(buy_hold["timestamp"], utc=True)
    strategy = downsample(strategy)
    buy_hold = downsample(buy_hold)
    plt.figure(figsize=(12, 6))
    plt.plot(strategy["timestamp"], strategy["equity"], label="Strategy")
    plt.plot(buy_hold["timestamp"], buy_hold["equity"], label="Buy and hold")
    plt.title("Equity Curve vs Buy-and-Hold")
    plt.xlabel("Date")
    plt.ylabel("Equity")
    plt.legend()
    save_current(FIGURES_DIR / "equity_curve_vs_buy_hold.png")


def plot_drawdown_curve() -> None:
    strategy = require_csv(REPORTS_DIR / "equity_curve.csv")
    buy_hold = require_csv(REPORTS_DIR / "buy_hold_equity_curve.csv")
    if strategy is None or buy_hold is None:
        return
    strategy["timestamp"] = pd.to_datetime(strategy["timestamp"], utc=True)
    buy_hold["timestamp"] = pd.to_datetime(buy_hold["timestamp"], utc=True)
    strategy = downsample(strategy)
    buy_hold = downsample(buy_hold)
    plt.figure(figsize=(12, 6))
    plt.plot(strategy["timestamp"], calculate_drawdown_series(strategy["equity"]), label="Strategy")
    plt.plot(buy_hold["timestamp"], calculate_drawdown_series(buy_hold["equity"]), label="Buy and hold")
    plt.title("Drawdown Curve vs Buy-and-Hold")
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.legend()
    save_current(FIGURES_DIR / "drawdown_curve_vs_buy_hold.png")


def plot_annual_returns() -> None:
    annual = require_csv(REPORTS_DIR / "annual_returns.csv")
    if annual is None:
        return
    x = np.arange(len(annual))
    width = 0.4
    plt.figure(figsize=(12, 6))
    plt.bar(x - width / 2, annual["strategy_return"], width, label="Strategy")
    plt.bar(x + width / 2, annual["buy_and_hold_return"], width, label="Buy and hold")
    plt.xticks(x, annual["year"], rotation=45)
    plt.title("Annual Returns")
    plt.ylabel("Return")
    plt.legend()
    save_current(FIGURES_DIR / "annual_returns.png")


def plot_monthly_heatmap() -> None:
    monthly = require_csv(REPORTS_DIR / "monthly_returns.csv")
    if monthly is None:
        return
    monthly["period"] = pd.PeriodIndex(monthly["month"], freq="M")
    monthly["year"] = monthly["period"].dt.year
    monthly["month_num"] = monthly["period"].dt.month
    pivot = monthly.pivot(index="year", columns="month_num", values="strategy_return").sort_index()
    data = pivot.to_numpy(dtype=float)
    plt.figure(figsize=(12, 6))
    image = plt.imshow(data, aspect="auto", cmap="RdYlGn")
    plt.colorbar(image, label="Strategy return")
    plt.xticks(np.arange(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    plt.yticks(np.arange(len(pivot.index)), pivot.index)
    plt.title("Monthly Strategy Returns Heatmap")
    save_current(FIGURES_DIR / "monthly_returns_heatmap.png")


def plot_cost_sensitivity() -> None:
    costs = require_csv(REPORTS_DIR / "cost_sensitivity.csv")
    if costs is None:
        return
    plt.figure(figsize=(10, 5))
    plt.plot(costs["cost_slippage_bps"], costs["total_return"], marker="o")
    plt.title("Cost Sensitivity: Total Return")
    plt.xlabel("Transaction cost and slippage, each side (bps)")
    plt.ylabel("Total return")
    save_current(FIGURES_DIR / "cost_sensitivity_total_return.png")

    plt.figure(figsize=(10, 5))
    plt.plot(costs["cost_slippage_bps"], costs["sharpe_ratio"], marker="o")
    plt.title("Cost Sensitivity: Sharpe")
    plt.xlabel("Transaction cost and slippage, each side (bps)")
    plt.ylabel("Sharpe ratio")
    save_current(FIGURES_DIR / "cost_sensitivity_sharpe.png")


def plot_trade_distribution() -> None:
    completed = require_csv(REPORTS_DIR / "completed_trades.csv")
    if completed is None or completed.empty:
        return
    plt.figure(figsize=(10, 5))
    plt.hist(completed["trade_return"].dropna(), bins=80)
    plt.title("Trade Return Histogram")
    plt.xlabel("Trade return")
    plt.ylabel("Count")
    save_current(FIGURES_DIR / "trade_return_histogram.png")

    plt.figure(figsize=(10, 5))
    plt.scatter(completed["holding_period_minutes"], completed["trade_return"], s=8, alpha=0.35)
    plt.title("Holding Period vs Trade Return")
    plt.xlabel("Holding period (minutes)")
    plt.ylabel("Trade return")
    save_current(FIGURES_DIR / "holding_period_vs_return.png")


def plot_pnl_by_time_of_day() -> None:
    tod = require_csv(REPORTS_DIR / "time_of_day_diagnostics.csv")
    if tod is None:
        return
    plt.figure(figsize=(11, 5))
    plt.bar(tod["time_of_day_bucket"], tod["total_pnl_contribution"])
    plt.title("PnL by Time-of-Day Bucket")
    plt.xlabel("Entry time bucket")
    plt.ylabel("Total PnL")
    plt.xticks(rotation=30, ha="right")
    save_current(FIGURES_DIR / "pnl_by_time_of_day.png")


def plot_ma_heatmaps() -> None:
    sweep = require_csv(REPORTS_DIR / "ma_sweep_results.csv")
    if sweep is None:
        return
    if "configured_cost" in set(sweep["cost_model"]):
        sweep = sweep.loc[sweep["cost_model"] == "configured_cost"].copy()

    for value_column, filename, title in [
        ("sharpe_ratio", "ma_parameter_heatmap_sharpe.png", "MA Parameter Heatmap: Sharpe"),
        ("number_of_trades", "ma_parameter_heatmap_trade_count.png", "MA Parameter Heatmap: Trade Count"),
    ]:
        pivot = sweep.pivot(index="fast_window", columns="slow_window", values=value_column).sort_index()
        plt.figure(figsize=(8, 6))
        image = plt.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="viridis")
        plt.colorbar(image, label=value_column)
        plt.xticks(np.arange(len(pivot.columns)), pivot.columns)
        plt.yticks(np.arange(len(pivot.index)), pivot.index)
        plt.xlabel("Slow window")
        plt.ylabel("Fast window")
        plt.title(title)
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                value = pivot.iloc[i, j]
                if pd.notna(value):
                    text = f"{value:.2f}" if value_column == "sharpe_ratio" else f"{int(value)}"
                    plt.text(j, i, text, ha="center", va="center", color="white", fontsize=8)
        save_current(FIGURES_DIR / filename)


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_equity_curve()
    plot_drawdown_curve()
    plot_annual_returns()
    plot_monthly_heatmap()
    plot_cost_sensitivity()
    plot_trade_distribution()
    plot_pnl_by_time_of_day()
    plot_ma_heatmaps()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
