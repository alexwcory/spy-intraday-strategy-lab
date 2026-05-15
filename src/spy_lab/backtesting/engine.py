"""Long-only next-bar open backtesting engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from spy_lab.backtesting.execution import apply_slippage, transaction_fee
from spy_lab.backtesting.metrics import calculate_metrics
from spy_lab.strategies.base import Strategy


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for the Phase 1 long-only backtester."""

    initial_cash: float = 100_000.0
    transaction_cost_bps: float = 1.0
    slippage_bps: float = 1.0


@dataclass(frozen=True)
class BacktestResult:
    """Backtest outputs."""

    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict[str, float | int]


class BacktestEngine:
    """Backtest long-only target positions with next-bar open execution.

    Signals are generated using bar t. The desired target position is shifted by
    one bar and executed at bar t+1 open, preventing look-ahead bias.
    """

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def run(self, data: pd.DataFrame, strategy: Strategy) -> BacktestResult:
        self._validate_input(data)
        bars = data.sort_values("timestamp").reset_index(drop=True).copy()
        signals = strategy.generate_signals(bars)

        if "target_position" not in signals.columns:
            raise ValueError("Strategy signals must include target_position.")

        execution_targets = signals["target_position"].shift(1).fillna(0).clip(0, 1).astype(int)

        cash = float(self.config.initial_cash)
        shares = 0
        entry: dict[str, float | int | pd.Timestamp] | None = None
        equity_rows: list[dict[str, object]] = []
        trade_rows: list[dict[str, object]] = []

        execution_bars = bars[["timestamp", "open", "close"]].itertuples(index=False, name=None)
        for i, (timestamp, open_value, close_value) in enumerate(execution_bars):
            desired_position = int(execution_targets.iloc[i])
            open_price = float(open_value)
            close_price = float(close_value)

            if desired_position == 1 and shares == 0:
                buy_price = apply_slippage(open_price, "BUY", self.config.slippage_bps)
                fee_rate = self.config.transaction_cost_bps / 10_000.0
                affordable_shares = int(np.floor(cash / (buy_price * (1.0 + fee_rate))))
                if affordable_shares > 0:
                    notional = affordable_shares * buy_price
                    fee = transaction_fee(notional, self.config.transaction_cost_bps)
                    slippage_impact = (buy_price - open_price) * affordable_shares
                    cash -= notional + fee
                    shares = affordable_shares
                    entry = {
                        "timestamp": timestamp,
                        "price": buy_price,
                        "raw_price": open_price,
                        "shares": shares,
                        "total_cost": notional + fee,
                        "fee": fee,
                        "slippage_impact": slippage_impact,
                    }
                    trade_rows.append(
                        {
                            "timestamp": timestamp,
                            "side": "BUY",
                            "price": buy_price,
                            "raw_price": open_price,
                            "shares": shares,
                            "notional": notional,
                            "fee": fee,
                            "slippage_impact": slippage_impact,
                            "cash_after": cash,
                            "pnl": np.nan,
                            "gross_pnl": np.nan,
                            "trade_return": np.nan,
                            "gross_trade_return": np.nan,
                            "holding_period_minutes": np.nan,
                        }
                    )

            elif desired_position == 0 and shares > 0:
                sell_price = apply_slippage(open_price, "SELL", self.config.slippage_bps)
                notional = shares * sell_price
                fee = transaction_fee(notional, self.config.transaction_cost_bps)
                slippage_impact = (open_price - sell_price) * shares
                proceeds = notional - fee
                cash += proceeds

                entry_cost = float(entry["total_cost"]) if entry else 0.0
                entry_raw_price = float(entry["raw_price"]) if entry else sell_price
                entry_timestamp = entry["timestamp"] if entry else timestamp
                pnl = proceeds - entry_cost
                gross_pnl = shares * (open_price - entry_raw_price)
                trade_return = pnl / entry_cost if entry_cost else 0.0
                gross_trade_return = (open_price / entry_raw_price) - 1.0 if entry_raw_price else 0.0
                holding_period = (timestamp - entry_timestamp).total_seconds() / 60.0
                trade_rows.append(
                    {
                        "timestamp": timestamp,
                        "side": "SELL",
                        "price": sell_price,
                        "raw_price": open_price,
                        "shares": shares,
                        "notional": notional,
                        "fee": fee,
                        "slippage_impact": slippage_impact,
                        "cash_after": cash,
                        "pnl": pnl,
                        "gross_pnl": gross_pnl,
                        "trade_return": trade_return,
                        "gross_trade_return": gross_trade_return,
                        "holding_period_minutes": holding_period,
                    }
                )
                shares = 0
                entry = None

            equity = cash + shares * close_price
            equity_rows.append(
                {
                    "timestamp": timestamp,
                    "cash": cash,
                    "position": shares,
                    "close": close_price,
                    "equity": equity,
                    "target_position": desired_position,
                }
            )

        equity_curve = pd.DataFrame(equity_rows)
        equity_curve["returns"] = equity_curve["equity"].pct_change().fillna(0.0)

        trades = pd.DataFrame(
            trade_rows,
            columns=[
                "timestamp",
                "side",
                "price",
                "raw_price",
                "shares",
                "notional",
                "fee",
                "slippage_impact",
                "cash_after",
                "pnl",
                "gross_pnl",
                "trade_return",
                "gross_trade_return",
                "holding_period_minutes",
            ],
        )
        metrics = calculate_metrics(equity_curve, trades)
        return BacktestResult(equity_curve=equity_curve, trades=trades, metrics=metrics)

    @staticmethod
    def _validate_input(data: pd.DataFrame) -> None:
        required = {"timestamp", "open", "high", "low", "close", "volume"}
        missing = required.difference(data.columns)
        if missing:
            raise ValueError(f"Backtest data is missing columns: {sorted(missing)}")
        if data.empty:
            raise ValueError("Backtest data cannot be empty.")
