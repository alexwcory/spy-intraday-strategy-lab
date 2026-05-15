"""Performance metrics for backtest outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_metrics(equity_curve: pd.DataFrame, trades: pd.DataFrame) -> dict[str, float | int]:
    """Calculate simple performance metrics from an equity curve and trade log."""

    if equity_curve.empty:
        raise ValueError("equity_curve cannot be empty.")
    if "equity" not in equity_curve.columns or "returns" not in equity_curve.columns:
        raise ValueError("equity_curve must contain equity and returns columns.")

    starting_equity = float(equity_curve["equity"].iloc[0])
    ending_equity = float(equity_curve["equity"].iloc[-1])
    total_return = (ending_equity / starting_equity) - 1.0 if starting_equity else 0.0

    returns = equity_curve["returns"].replace([np.inf, -np.inf], np.nan).dropna()
    sharpe_ratio = 0.0
    if len(returns) > 1 and returns.std(ddof=1) > 0:
        sharpe_ratio = float(np.sqrt(252) * returns.mean() / returns.std(ddof=1))

    running_max = equity_curve["equity"].cummax()
    drawdown = (equity_curve["equity"] / running_max) - 1.0
    max_drawdown = float(drawdown.min())

    completed_trades = trades.loc[trades["side"] == "SELL"].copy() if not trades.empty else pd.DataFrame()
    number_of_trades = int(len(completed_trades))

    if number_of_trades:
        trade_returns = completed_trades["trade_return"].dropna()
        win_rate = float((completed_trades["pnl"] > 0).mean())
        average_trade_return = float(trade_returns.mean()) if not trade_returns.empty else 0.0
        best_trade = float(trade_returns.max()) if not trade_returns.empty else 0.0
        worst_trade = float(trade_returns.min()) if not trade_returns.empty else 0.0
    else:
        win_rate = 0.0
        average_trade_return = 0.0
        best_trade = 0.0
        worst_trade = 0.0

    exposure = float((equity_curve["position"] > 0).mean()) if "position" in equity_curve.columns else 0.0

    return {
        "total_return": float(total_return),
        "win_rate": win_rate,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown,
        "number_of_trades": number_of_trades,
        "average_trade_return": average_trade_return,
        "best_trade": best_trade,
        "worst_trade": worst_trade,
        "exposure": exposure,
    }
