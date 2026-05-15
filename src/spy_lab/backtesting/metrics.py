"""Performance metrics for backtest outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def infer_years(equity_curve: pd.DataFrame) -> float:
    """Infer elapsed years from an equity curve timestamp column."""

    if "timestamp" not in equity_curve.columns or len(equity_curve) < 2:
        return 0.0
    start = pd.Timestamp(equity_curve["timestamp"].iloc[0])
    end = pd.Timestamp(equity_curve["timestamp"].iloc[-1])
    elapsed_days = max((end - start).total_seconds() / 86_400.0, 0.0)
    return elapsed_days / 365.25


def infer_periods_per_year(equity_curve: pd.DataFrame) -> float:
    """Infer return periods per year from timestamps and row count."""

    years = infer_years(equity_curve)
    if years <= 0 or len(equity_curve) < 2:
        return 252.0
    return (len(equity_curve) - 1) / years


def calculate_cagr(starting_equity: float, ending_equity: float, years: float) -> float:
    """Calculate compound annual growth rate."""

    if starting_equity <= 0 or ending_equity <= 0 or years < (1.0 / 365.25):
        return 0.0
    log_growth = np.log(ending_equity / starting_equity) / years
    if log_growth > 700:
        return float("inf")
    if log_growth < -700:
        return -1.0
    return float(np.exp(log_growth) - 1.0)


def calculate_sortino_ratio(returns: pd.Series, periods_per_year: float) -> float:
    """Calculate annualized Sortino ratio from periodic returns."""

    clean_returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
    downside = clean_returns.loc[clean_returns < 0]
    if len(clean_returns) < 2 or len(downside) < 2:
        return 0.0
    downside_std = downside.std(ddof=1)
    if downside_std <= 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * clean_returns.mean() / downside_std)


def calculate_drawdown_series(equity: pd.Series) -> pd.Series:
    """Calculate percentage drawdown from an equity series."""

    running_max = equity.cummax()
    return (equity / running_max) - 1.0


def calculate_drawdown_durations(equity_curve: pd.DataFrame) -> dict[str, float]:
    """Calculate drawdown duration diagnostics in calendar days."""

    if equity_curve.empty or "timestamp" not in equity_curve.columns:
        return {
            "longest_drawdown_duration_days": 0.0,
            "average_drawdown_duration_days": 0.0,
            "time_to_recovery_days": 0.0,
        }

    equity = equity_curve["equity"].reset_index(drop=True)
    timestamps = pd.to_datetime(equity_curve["timestamp"]).reset_index(drop=True)
    running_max = equity.cummax()
    in_drawdown = False
    start_time: pd.Timestamp | None = None
    recovered_durations: list[float] = []
    all_durations: list[float] = []
    last_duration = 0.0

    for i in range(len(equity)):
        is_drawdown = equity.iloc[i] < running_max.iloc[i]
        if is_drawdown and not in_drawdown:
            in_drawdown = True
            start_time = timestamps.iloc[i]
        elif not is_drawdown and in_drawdown and start_time is not None:
            duration = (timestamps.iloc[i] - start_time).total_seconds() / 86_400.0
            recovered_durations.append(duration)
            all_durations.append(duration)
            last_duration = duration
            in_drawdown = False
            start_time = None

    if in_drawdown and start_time is not None:
        duration = (timestamps.iloc[-1] - start_time).total_seconds() / 86_400.0
        all_durations.append(duration)
        last_duration = duration

    return {
        "longest_drawdown_duration_days": float(max(all_durations)) if all_durations else 0.0,
        "average_drawdown_duration_days": float(np.mean(all_durations)) if all_durations else 0.0,
        "time_to_recovery_days": float(last_duration if recovered_durations else 0.0),
    }


def calculate_calmar_ratio(cagr: float, max_drawdown: float) -> float:
    """Calculate Calmar ratio."""

    if max_drawdown >= 0:
        return 0.0
    return float(cagr / abs(max_drawdown))


def calculate_metrics(equity_curve: pd.DataFrame, trades: pd.DataFrame) -> dict[str, float | int]:
    """Calculate simple performance metrics from an equity curve and trade log."""

    if equity_curve.empty:
        raise ValueError("equity_curve cannot be empty.")
    if "equity" not in equity_curve.columns or "returns" not in equity_curve.columns:
        raise ValueError("equity_curve must contain equity and returns columns.")

    starting_equity = float(equity_curve.attrs.get("starting_equity", equity_curve["equity"].iloc[0]))
    ending_equity = float(equity_curve["equity"].iloc[-1])
    total_return = (ending_equity / starting_equity) - 1.0 if starting_equity else 0.0
    years = infer_years(equity_curve)
    periods_per_year = infer_periods_per_year(equity_curve)
    cagr = calculate_cagr(starting_equity, ending_equity, years)

    returns = equity_curve["returns"].replace([np.inf, -np.inf], np.nan).dropna()
    sharpe_ratio = 0.0
    if len(returns) > 1 and returns.std(ddof=1) > 0:
        sharpe_ratio = float(np.sqrt(periods_per_year) * returns.mean() / returns.std(ddof=1))
    annualized_volatility = float(returns.std(ddof=1) * np.sqrt(periods_per_year)) if len(returns) > 1 else 0.0
    sortino_ratio = calculate_sortino_ratio(returns, periods_per_year)

    drawdown = calculate_drawdown_series(equity_curve["equity"])
    max_drawdown = float(drawdown.min())
    calmar_ratio = calculate_calmar_ratio(cagr, max_drawdown)
    drawdown_durations = calculate_drawdown_durations(equity_curve)

    completed_trades = trades.loc[trades["side"] == "SELL"].copy() if not trades.empty else pd.DataFrame()
    number_of_trades = int(len(completed_trades))

    if number_of_trades:
        trade_returns = completed_trades["trade_return"].dropna()
        win_rate = float((completed_trades["pnl"] > 0).mean())
        average_trade_return = float(trade_returns.mean()) if not trade_returns.empty else 0.0
        median_trade_return = float(trade_returns.median()) if not trade_returns.empty else 0.0
        best_trade = float(trade_returns.max()) if not trade_returns.empty else 0.0
        worst_trade = float(trade_returns.min()) if not trade_returns.empty else 0.0
        holding_periods = completed_trades["holding_period_minutes"].dropna() if "holding_period_minutes" in completed_trades else pd.Series(dtype=float)
        average_holding_period = float(holding_periods.mean()) if not holding_periods.empty else 0.0
        median_holding_period = float(holding_periods.median()) if not holding_periods.empty else 0.0
    else:
        win_rate = 0.0
        average_trade_return = 0.0
        median_trade_return = 0.0
        best_trade = 0.0
        worst_trade = 0.0
        average_holding_period = 0.0
        median_holding_period = 0.0

    exposure = float((equity_curve["position"] > 0).mean()) if "position" in equity_curve.columns else 0.0
    trading_days = equity_curve["timestamp"].dt.date.nunique() if "timestamp" in equity_curve.columns else 0
    trades_per_day = float(number_of_trades / trading_days) if trading_days else 0.0
    trades_per_year = float(number_of_trades / years) if years else 0.0

    return {
        "total_return": float(total_return),
        "cagr": cagr,
        "annualized_volatility": annualized_volatility,
        "win_rate": win_rate,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "calmar_ratio": calmar_ratio,
        "max_drawdown": max_drawdown,
        "longest_drawdown_duration_days": drawdown_durations["longest_drawdown_duration_days"],
        "average_drawdown_duration_days": drawdown_durations["average_drawdown_duration_days"],
        "time_to_recovery_days": drawdown_durations["time_to_recovery_days"],
        "number_of_trades": number_of_trades,
        "average_trade_return": average_trade_return,
        "median_trade_return": median_trade_return,
        "best_trade": best_trade,
        "worst_trade": worst_trade,
        "average_holding_period_minutes": average_holding_period,
        "median_holding_period_minutes": median_holding_period,
        "trades_per_day": trades_per_day,
        "trades_per_year": trades_per_year,
        "exposure": exposure,
    }
