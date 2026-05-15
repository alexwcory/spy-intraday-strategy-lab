"""Diagnostics and benchmark helpers for Phase 1.5 validation."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from spy_lab.backtesting.engine import BacktestConfig, BacktestEngine, BacktestResult
from spy_lab.backtesting.execution import apply_slippage, transaction_fee
from spy_lab.strategies.base import Strategy


def filter_by_date(data: pd.DataFrame, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
    """Filter OHLCV data by inclusive timestamp bounds."""

    filtered = data.copy()
    if start_date:
        start = pd.Timestamp(start_date)
        if filtered["timestamp"].dt.tz is not None and start.tzinfo is None:
            start = start.tz_localize(filtered["timestamp"].dt.tz)
        filtered = filtered.loc[filtered["timestamp"] >= start]
    if end_date:
        end = pd.Timestamp(end_date)
        if "T" not in end_date and " " not in end_date:
            end = end + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        if filtered["timestamp"].dt.tz is not None and end.tzinfo is None:
            end = end.tz_localize(filtered["timestamp"].dt.tz)
        filtered = filtered.loc[filtered["timestamp"] <= end]
    return filtered.reset_index(drop=True)


def validate_accounting(result: BacktestResult, config: BacktestConfig, tolerance: float = 1e-8) -> dict[str, bool | float]:
    """Check core accounting invariants in a completed backtest."""

    equity_curve = result.equity_curve
    trades = result.trades
    equity_expected = equity_curve["cash"] + equity_curve["position"] * equity_curve["close"]
    equity_diff = (equity_curve["equity"] - equity_expected).abs()

    trade_fee_diff = pd.Series(dtype=float)
    if not trades.empty:
        expected_fees = trades["notional"].abs() * (config.transaction_cost_bps / 10_000.0)
        trade_fee_diff = (trades["fee"] - expected_fees).abs()

    return {
        "equity_identity_ok": bool((equity_diff <= tolerance).all()),
        "max_equity_identity_diff": float(equity_diff.max()) if not equity_diff.empty else 0.0,
        "cash_nonnegative_ok": bool((equity_curve["cash"] >= -tolerance).all()),
        "long_only_ok": bool((equity_curve["position"] >= 0).all()),
        "whole_shares_ok": bool(np.allclose(equity_curve["position"], equity_curve["position"].round())),
        "fee_calculation_ok": bool((trade_fee_diff <= tolerance).all()) if not trade_fee_diff.empty else True,
        "max_fee_diff": float(trade_fee_diff.max()) if not trade_fee_diff.empty else 0.0,
        "target_position_binary_ok": bool(set(equity_curve["target_position"].dropna().unique()).issubset({0, 1})),
    }


def calculate_trade_diagnostics(trades: pd.DataFrame, equity_curve: pd.DataFrame) -> dict[str, float | int | None]:
    """Summarize trade frequency, holding periods, costs, and returns."""

    sells = trades.loc[trades["side"] == "SELL"].copy() if not trades.empty else pd.DataFrame()
    entries = trades.loc[trades["side"] == "BUY"].copy() if not trades.empty else pd.DataFrame()
    trading_days = equity_curve["timestamp"].dt.date.nunique() if not equity_curve.empty else 0
    years = max(trading_days / 252.0, 0.0)

    if not sells.empty and "holding_period_minutes" in sells.columns:
        holding_periods = sells["holding_period_minutes"].dropna()
    else:
        holding_periods = pd.Series(dtype=float)

    return {
        "first_trade_timestamp": str(trades["timestamp"].iloc[0]) if not trades.empty else None,
        "last_trade_timestamp": str(trades["timestamp"].iloc[-1]) if not trades.empty else None,
        "long_entries": int(len(entries)),
        "exits": int(len(sells)),
        "average_holding_period_minutes": float(holding_periods.mean()) if not holding_periods.empty else 0.0,
        "median_holding_period_minutes": float(holding_periods.median()) if not holding_periods.empty else 0.0,
        "trades_per_year": float(len(sells) / years) if years else 0.0,
        "average_trades_per_day": float(len(sells) / trading_days) if trading_days else 0.0,
        "average_gross_trade_return_before_costs": float(sells["gross_trade_return"].mean()) if not sells.empty else 0.0,
        "average_net_trade_return_after_costs": float(sells["trade_return"].mean()) if not sells.empty else 0.0,
        "total_estimated_transaction_costs": float(trades["fee"].sum()) if not trades.empty else 0.0,
        "total_estimated_slippage_impact": float(trades["slippage_impact"].sum()) if not trades.empty else 0.0,
    }


def calculate_signal_diagnostics(signals: pd.DataFrame) -> dict[str, float | int | bool | None]:
    """Summarize target-position behavior before execution shifting."""

    target = signals["target_position"].fillna(0).astype(int)
    changes = target.diff().fillna(target.iloc[0]).ne(0)
    entries = (target.diff().fillna(target.iloc[0]) == 1)
    exits = (target.diff().fillna(0) == -1)
    change_times = pd.to_datetime(signals.loc[changes, "timestamp"]) if "timestamp" in signals.columns else pd.Series(dtype="datetime64[ns]")

    if len(change_times) > 1:
        average_time_between_trades = change_times.diff().dropna().mean()
        average_minutes = average_time_between_trades.total_seconds() / 60.0
    else:
        average_minutes = 0.0

    return {
        "position_changes": int(changes.sum()),
        "percentage_bars_long": float(target.mean()),
        "long_entries": int(entries.sum()),
        "exits": int(exits.sum()),
        "average_time_between_position_changes_minutes": float(average_minutes),
        "target_position_binary_ok": bool(set(target.unique()).issubset({0, 1})),
    }


def buy_and_hold_benchmark(data: pd.DataFrame, config: BacktestConfig) -> dict[str, float | int | str]:
    """Calculate a same-period buy-and-hold benchmark with one opening buy."""

    if data.empty:
        raise ValueError("data cannot be empty.")

    first = data.iloc[0]
    last = data.iloc[-1]
    buy_price = apply_slippage(float(first["open"]), "BUY", config.slippage_bps)
    fee_rate = config.transaction_cost_bps / 10_000.0
    shares = int(np.floor(config.initial_cash / (buy_price * (1.0 + fee_rate))))
    buy_notional = shares * buy_price
    buy_fee = transaction_fee(buy_notional, config.transaction_cost_bps)
    cash = config.initial_cash - buy_notional - buy_fee
    ending_equity = cash + shares * float(last["close"])

    return {
        "name": "buy_and_hold",
        "start_timestamp": str(first["timestamp"]),
        "end_timestamp": str(last["timestamp"]),
        "shares": shares,
        "ending_equity": float(ending_equity),
        "total_return": float((ending_equity / config.initial_cash) - 1.0),
        "transaction_costs": float(buy_fee),
        "slippage_impact": float((buy_price - float(first["open"])) * shares),
    }


def cash_benchmark(config: BacktestConfig) -> dict[str, float | str]:
    """Return a no-trade cash baseline."""

    return {
        "name": "cash",
        "ending_equity": float(config.initial_cash),
        "total_return": 0.0,
    }


def run_strategy_benchmarks(
    data: pd.DataFrame,
    strategy: Strategy,
    configured: BacktestConfig,
) -> dict[str, object]:
    """Compare configured strategy, zero-cost strategy, buy-and-hold, and cash."""

    zero_cost_config = BacktestConfig(
        initial_cash=configured.initial_cash,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    configured_result = BacktestEngine(configured).run(data, strategy)
    zero_cost_result = BacktestEngine(zero_cost_config).run(data, strategy)

    return {
        "config": asdict(configured),
        "configured_strategy": configured_result.metrics,
        "zero_cost_strategy": zero_cost_result.metrics,
        "buy_and_hold": buy_and_hold_benchmark(data, configured),
        "cash": cash_benchmark(configured),
    }
