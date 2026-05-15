"""Backtesting components."""

from spy_lab.backtesting.engine import BacktestConfig, BacktestResult, BacktestEngine
from spy_lab.backtesting.metrics import calculate_metrics
from spy_lab.backtesting.diagnostics import (
    buy_and_hold_benchmark,
    calculate_signal_diagnostics,
    calculate_trade_diagnostics,
    cash_benchmark,
    filter_by_date,
    run_strategy_benchmarks,
    validate_accounting,
)

__all__ = [
    "BacktestConfig",
    "BacktestEngine",
    "BacktestResult",
    "buy_and_hold_benchmark",
    "calculate_metrics",
    "calculate_signal_diagnostics",
    "calculate_trade_diagnostics",
    "cash_benchmark",
    "filter_by_date",
    "run_strategy_benchmarks",
    "validate_accounting",
]
