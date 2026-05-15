"""Expanded diagnostics and benchmark-relative reporting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from spy_lab.backtesting.engine import BacktestConfig, BacktestResult
from spy_lab.backtesting.execution import apply_slippage, transaction_fee
from spy_lab.backtesting.metrics import calculate_metrics


TIME_OF_DAY_BUCKETS = [
    "9:30-10:00",
    "10:00-11:30",
    "11:30-13:30",
    "13:30-15:00",
    "15:00-16:00",
    "outside_regular_hours",
]

HOLDING_PERIOD_BUCKETS = [
    "0-5 minutes",
    "5-15 minutes",
    "15-30 minutes",
    "30-60 minutes",
    "1-2 hours",
    "2+ hours",
]


def buy_and_hold_equity_curve(data: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    """Create a same-period buy-and-hold equity curve with one opening buy."""

    if data.empty:
        raise ValueError("data cannot be empty.")

    first = data.iloc[0]
    buy_price = apply_slippage(float(first["open"]), "BUY", config.slippage_bps)
    fee_rate = config.transaction_cost_bps / 10_000.0
    shares = int(np.floor(config.initial_cash / (buy_price * (1.0 + fee_rate))))
    notional = shares * buy_price
    fee = transaction_fee(notional, config.transaction_cost_bps)
    slippage_impact = (buy_price - float(first["open"])) * shares
    cash = config.initial_cash - notional - fee

    curve = pd.DataFrame(
        {
            "timestamp": data["timestamp"],
            "cash": cash,
            "position": shares,
            "close": data["close"],
        }
    )
    curve["equity"] = curve["cash"] + curve["position"] * curve["close"]
    curve["returns"] = curve["equity"].pct_change().fillna(0.0)
    curve["fee"] = 0.0
    curve["slippage_impact"] = 0.0
    curve.loc[curve.index[0], "fee"] = fee
    curve.loc[curve.index[0], "slippage_impact"] = slippage_impact
    curve.attrs["starting_equity"] = float(config.initial_cash)
    return curve


def benchmark_relative_metrics(
    strategy_equity: pd.DataFrame,
    strategy_trades: pd.DataFrame,
    buy_hold_equity: pd.DataFrame,
) -> dict[str, float]:
    """Calculate strategy metrics relative to buy-and-hold SPY."""

    buy_hold_metrics = calculate_metrics(buy_hold_equity, pd.DataFrame())
    strategy_metrics = calculate_metrics(strategy_equity, strategy_trades)
    aligned = strategy_equity[["timestamp", "returns"]].merge(
        buy_hold_equity[["timestamp", "returns"]],
        on="timestamp",
        how="inner",
        suffixes=("_strategy", "_buy_hold"),
    )

    correlation = 0.0
    beta = 0.0
    if len(aligned) > 1:
        strategy_returns = aligned["returns_strategy"]
        benchmark_returns = aligned["returns_buy_hold"]
        if strategy_returns.std(ddof=1) > 0 and benchmark_returns.std(ddof=1) > 0:
            correlation = float(strategy_returns.corr(benchmark_returns))
        benchmark_variance = float(benchmark_returns.var(ddof=1))
        if benchmark_variance > 0:
            beta = float(strategy_returns.cov(benchmark_returns) / benchmark_variance)

    exposure = float(strategy_metrics["exposure"])
    exposure_adjusted_return = float(strategy_metrics["total_return"] / exposure) if exposure > 0 else 0.0

    return {
        "buy_and_hold_total_return": float(buy_hold_metrics["total_return"]),
        "buy_and_hold_cagr": float(buy_hold_metrics["cagr"]),
        "buy_and_hold_sharpe": float(buy_hold_metrics["sharpe_ratio"]),
        "buy_and_hold_max_drawdown": float(buy_hold_metrics["max_drawdown"]),
        "strategy_excess_return_vs_buy_and_hold": float(
            strategy_metrics["total_return"] - buy_hold_metrics["total_return"]
        ),
        "strategy_correlation_to_buy_and_hold_returns": correlation,
        "strategy_beta_to_buy_and_hold_returns": beta,
        "exposure_adjusted_return": exposure_adjusted_return,
    }


def _period_returns(strategy_equity: pd.DataFrame, buy_hold_equity: pd.DataFrame, frequency: str) -> pd.DataFrame:
    strategy = strategy_equity[["timestamp", "equity"]].copy()
    buy_hold = buy_hold_equity[["timestamp", "equity"]].copy()
    strategy["timestamp"] = pd.to_datetime(strategy["timestamp"])
    buy_hold["timestamp"] = pd.to_datetime(buy_hold["timestamp"])
    if strategy["timestamp"].dt.tz is not None:
        strategy["timestamp"] = strategy["timestamp"].dt.tz_localize(None)
    if buy_hold["timestamp"].dt.tz is not None:
        buy_hold["timestamp"] = buy_hold["timestamp"].dt.tz_localize(None)

    def grouped_returns(frame: pd.DataFrame) -> pd.Series:
        grouped = frame.groupby(frame["timestamp"].dt.to_period(frequency))["equity"]
        return grouped.apply(lambda values: (values.iloc[-1] / values.iloc[0]) - 1.0)

    result = pd.DataFrame(
        {
            "strategy_return": grouped_returns(strategy),
            "buy_and_hold_return": grouped_returns(buy_hold),
        }
    )
    result.index = result.index.astype(str)
    period_column = "year" if frequency == "Y" else "month"
    return result.reset_index(names=period_column)


def monthly_and_annual_returns(
    strategy_equity: pd.DataFrame,
    buy_hold_equity: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create annual and monthly return summaries for strategy and buy-and-hold."""

    return _period_returns(strategy_equity, buy_hold_equity, "Y"), _period_returns(strategy_equity, buy_hold_equity, "M")


def completed_trade_log(trades: pd.DataFrame) -> pd.DataFrame:
    """Pair BUY rows with following SELL rows into completed trades."""

    rows: list[dict[str, object]] = []
    entry: pd.Series | None = None
    for _, trade in trades.iterrows():
        if trade["side"] == "BUY":
            entry = trade
        elif trade["side"] == "SELL" and entry is not None:
            rows.append(
                {
                    "entry_timestamp": entry["timestamp"],
                    "exit_timestamp": trade["timestamp"],
                    "entry_price": entry["price"],
                    "exit_price": trade["price"],
                    "shares": trade["shares"],
                    "pnl": trade["pnl"],
                    "gross_pnl": trade.get("gross_pnl", np.nan),
                    "trade_return": trade["trade_return"],
                    "gross_trade_return": trade.get("gross_trade_return", np.nan),
                    "holding_period_minutes": trade.get("holding_period_minutes", np.nan),
                    "total_fee": float(entry.get("fee", 0.0)) + float(trade.get("fee", 0.0)),
                    "total_slippage_impact": float(entry.get("slippage_impact", 0.0))
                    + float(trade.get("slippage_impact", 0.0)),
                }
            )
            entry = None
    completed = pd.DataFrame(rows)
    if not completed.empty:
        completed["entry_timestamp"] = pd.to_datetime(completed["entry_timestamp"])
        completed["exit_timestamp"] = pd.to_datetime(completed["exit_timestamp"])
    return completed


def assign_time_of_day_bucket(timestamp: pd.Timestamp | str) -> str:
    """Assign a trade entry timestamp to a regular-session time bucket."""

    ts = pd.Timestamp(timestamp)
    minutes = ts.hour * 60 + ts.minute
    if 570 <= minutes < 600:
        return "9:30-10:00"
    if 600 <= minutes < 690:
        return "10:00-11:30"
    if 690 <= minutes < 810:
        return "11:30-13:30"
    if 810 <= minutes < 900:
        return "13:30-15:00"
    if 900 <= minutes <= 960:
        return "15:00-16:00"
    return "outside_regular_hours"


def assign_holding_period_bucket(minutes: float) -> str:
    """Assign holding period minutes to a fixed bucket."""

    if minutes < 5:
        return "0-5 minutes"
    if minutes < 15:
        return "5-15 minutes"
    if minutes < 30:
        return "15-30 minutes"
    if minutes < 60:
        return "30-60 minutes"
    if minutes < 120:
        return "1-2 hours"
    return "2+ hours"


def _profit_factor(pnl: pd.Series) -> float:
    gains = pnl.loc[pnl > 0].sum()
    losses = pnl.loc[pnl < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / abs(losses))


def _bucket_summary(completed: pd.DataFrame, bucket_column: str, ordered_buckets: list[str]) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for bucket in ordered_buckets:
        group = completed.loc[completed[bucket_column] == bucket]
        trade_returns = group["trade_return"].dropna()
        rows.append(
            {
                bucket_column: bucket,
                "number_of_trades": int(len(group)),
                "win_rate": float((group["pnl"] > 0).mean()) if len(group) else 0.0,
                "average_trade_return": float(trade_returns.mean()) if not trade_returns.empty else 0.0,
                "median_trade_return": float(trade_returns.median()) if not trade_returns.empty else 0.0,
                "total_pnl_contribution": float(group["pnl"].sum()) if len(group) else 0.0,
                "profit_factor": _profit_factor(group["pnl"]) if len(group) else 0.0,
                "average_holding_period_minutes": float(group["holding_period_minutes"].mean()) if len(group) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def time_of_day_diagnostics(trades: pd.DataFrame) -> pd.DataFrame:
    """Summarize completed trades by entry time bucket."""

    completed = completed_trade_log(trades)
    if completed.empty:
        return _bucket_summary(pd.DataFrame(columns=["time_of_day_bucket", "pnl", "trade_return", "holding_period_minutes"]), "time_of_day_bucket", TIME_OF_DAY_BUCKETS)
    completed["time_of_day_bucket"] = completed["entry_timestamp"].apply(assign_time_of_day_bucket)
    return _bucket_summary(completed, "time_of_day_bucket", TIME_OF_DAY_BUCKETS)


def holding_period_diagnostics(trades: pd.DataFrame) -> pd.DataFrame:
    """Summarize completed trades by holding-period bucket."""

    completed = completed_trade_log(trades)
    if completed.empty:
        return _bucket_summary(pd.DataFrame(columns=["holding_period_bucket", "pnl", "trade_return", "holding_period_minutes"]), "holding_period_bucket", HOLDING_PERIOD_BUCKETS)
    completed["holding_period_bucket"] = completed["holding_period_minutes"].apply(assign_holding_period_bucket)
    summary = _bucket_summary(completed, "holding_period_bucket", HOLDING_PERIOD_BUCKETS)
    return summary.drop(columns=["average_holding_period_minutes"])


def trade_distribution_diagnostics(trades: pd.DataFrame) -> dict[str, float]:
    """Calculate return percentiles and concentration diagnostics for completed trades."""

    completed = completed_trade_log(trades)
    if completed.empty:
        return {
            "trade_return_p5": 0.0,
            "trade_return_p25": 0.0,
            "trade_return_p50": 0.0,
            "trade_return_p75": 0.0,
            "trade_return_p95": 0.0,
            "top_5_winning_trades_contribution": 0.0,
            "bottom_5_losing_trades_contribution": 0.0,
            "largest_win_as_percent_of_total_profit": 0.0,
            "largest_loss_as_percent_of_total_loss": 0.0,
        }

    returns = completed["trade_return"].dropna()
    pnl = completed["pnl"].dropna()
    winners = pnl.loc[pnl > 0].sort_values(ascending=False)
    losers = pnl.loc[pnl < 0].sort_values()
    total_profit = winners.sum()
    total_loss = abs(losers.sum())

    return {
        "trade_return_p5": float(returns.quantile(0.05)),
        "trade_return_p25": float(returns.quantile(0.25)),
        "trade_return_p50": float(returns.quantile(0.50)),
        "trade_return_p75": float(returns.quantile(0.75)),
        "trade_return_p95": float(returns.quantile(0.95)),
        "top_5_winning_trades_contribution": float(winners.head(5).sum()),
        "bottom_5_losing_trades_contribution": float(losers.head(5).sum()),
        "largest_win_as_percent_of_total_profit": float(winners.iloc[0] / total_profit) if total_profit > 0 else 0.0,
        "largest_loss_as_percent_of_total_loss": float(abs(losers.iloc[0]) / total_loss) if total_loss > 0 else 0.0,
    }


def save_reporting_artifacts(
    data: pd.DataFrame,
    result: BacktestResult,
    config: BacktestConfig,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Save expanded diagnostics and return written file paths."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    buy_hold_curve = buy_and_hold_equity_curve(data, config)
    annual_returns, monthly_returns = monthly_and_annual_returns(result.equity_curve, buy_hold_curve)
    benchmark_metrics = benchmark_relative_metrics(result.equity_curve, result.trades, buy_hold_curve)
    time_of_day = time_of_day_diagnostics(result.trades)
    holding_period = holding_period_diagnostics(result.trades)
    distribution = trade_distribution_diagnostics(result.trades)
    completed = completed_trade_log(result.trades)

    paths = {
        "buy_hold_equity_curve": output_path / "buy_hold_equity_curve.csv",
        "benchmark_relative_metrics": output_path / "benchmark_relative_metrics.json",
        "annual_returns": output_path / "annual_returns.csv",
        "monthly_returns": output_path / "monthly_returns.csv",
        "time_of_day_diagnostics": output_path / "time_of_day_diagnostics.csv",
        "holding_period_diagnostics": output_path / "holding_period_diagnostics.csv",
        "trade_distribution_diagnostics": output_path / "trade_distribution_diagnostics.json",
        "completed_trades": output_path / "completed_trades.csv",
    }

    buy_hold_curve.to_csv(paths["buy_hold_equity_curve"], index=False)
    annual_returns.to_csv(paths["annual_returns"], index=False)
    monthly_returns.to_csv(paths["monthly_returns"], index=False)
    time_of_day.to_csv(paths["time_of_day_diagnostics"], index=False)
    holding_period.to_csv(paths["holding_period_diagnostics"], index=False)
    completed.to_csv(paths["completed_trades"], index=False)
    paths["benchmark_relative_metrics"].write_text(json.dumps(benchmark_metrics, indent=2), encoding="utf-8")
    paths["trade_distribution_diagnostics"].write_text(json.dumps(distribution, indent=2), encoding="utf-8")
    return paths
