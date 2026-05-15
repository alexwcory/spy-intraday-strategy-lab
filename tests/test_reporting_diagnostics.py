from __future__ import annotations

import pandas as pd
import pytest

from spy_lab.backtesting import BacktestConfig, BacktestEngine
from spy_lab.backtesting.metrics import (
    calculate_cagr,
    calculate_calmar_ratio,
    calculate_drawdown_durations,
    calculate_sortino_ratio,
)
from spy_lab.reporting import (
    assign_holding_period_bucket,
    assign_time_of_day_bucket,
    benchmark_relative_metrics,
    buy_and_hold_equity_curve,
)
from spy_lab.strategies.base import Strategy


class AlwaysLongStrategy(Strategy):
    name = "always_long"

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"target_position": [1] * len(data)}, index=data.index)


def make_bars() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-01-01", periods=5, freq="D", tz="America/New_York"),
            "open": [100.0, 100.0, 105.0, 110.0, 120.0],
            "high": [101.0, 106.0, 111.0, 121.0, 122.0],
            "low": [99.0, 99.0, 104.0, 109.0, 119.0],
            "close": [100.0, 105.0, 110.0, 120.0, 121.0],
            "volume": [1000, 1000, 1000, 1000, 1000],
        }
    )


def test_cagr_calculation() -> None:
    assert calculate_cagr(100.0, 121.0, 2.0) == pytest.approx(0.10)


def test_sortino_calculation() -> None:
    returns = pd.Series([0.04, -0.01, 0.03, -0.03])
    expected = returns.mean() / returns.loc[returns < 0].std(ddof=1)

    assert calculate_sortino_ratio(returns, periods_per_year=1.0) == pytest.approx(expected)


def test_calmar_calculation() -> None:
    assert calculate_calmar_ratio(0.10, -0.20) == pytest.approx(0.50)


def test_drawdown_duration_calculation() -> None:
    equity_curve = pd.DataFrame(
        {
            "timestamp": pd.date_range("2021-01-01", periods=6, freq="D", tz="America/New_York"),
            "equity": [100.0, 90.0, 80.0, 100.0, 110.0, 105.0],
        }
    )

    durations = calculate_drawdown_durations(equity_curve)

    assert durations["longest_drawdown_duration_days"] == pytest.approx(2.0)


def test_holding_period_bucket_assignment() -> None:
    assert assign_holding_period_bucket(4.99) == "0-5 minutes"
    assert assign_holding_period_bucket(5.0) == "5-15 minutes"
    assert assign_holding_period_bucket(45.0) == "30-60 minutes"
    assert assign_holding_period_bucket(120.0) == "2+ hours"


def test_time_of_day_bucket_assignment() -> None:
    assert assign_time_of_day_bucket(pd.Timestamp("2021-01-04 09:45")) == "9:30-10:00"
    assert assign_time_of_day_bucket(pd.Timestamp("2021-01-04 10:00")) == "10:00-11:30"
    assert assign_time_of_day_bucket(pd.Timestamp("2021-01-04 15:30")) == "15:00-16:00"
    assert assign_time_of_day_bucket(pd.Timestamp("2021-01-04 08:00")) == "outside_regular_hours"


def test_benchmark_relative_metrics_output_shape() -> None:
    config = BacktestConfig(initial_cash=10_000.0, transaction_cost_bps=0.0, slippage_bps=0.0)
    data = make_bars()
    result = BacktestEngine(config).run(data, AlwaysLongStrategy())
    buy_hold = buy_and_hold_equity_curve(data, config)

    metrics = benchmark_relative_metrics(result.equity_curve, result.trades, buy_hold)

    assert {
        "buy_and_hold_total_return",
        "buy_and_hold_cagr",
        "buy_and_hold_sharpe",
        "buy_and_hold_max_drawdown",
        "strategy_excess_return_vs_buy_and_hold",
        "strategy_correlation_to_buy_and_hold_returns",
        "strategy_beta_to_buy_and_hold_returns",
        "exposure_adjusted_return",
    }.issubset(metrics)
