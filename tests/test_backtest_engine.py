from __future__ import annotations

import pandas as pd

from spy_lab.backtesting import BacktestConfig, BacktestEngine
from spy_lab.strategies.base import Strategy


class OneBarSignalStrategy(Strategy):
    name = "one_bar_signal"

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"target_position": [0, 1, 0, 0]}, index=data.index)


def make_bars() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2021-01-04 09:30", periods=4, freq="min", tz="America/New_York"),
            "open": [100.0, 101.0, 102.0, 103.0],
            "high": [101.0, 102.0, 103.0, 104.0],
            "low": [99.0, 100.0, 101.0, 102.0],
            "close": [100.5, 101.5, 102.5, 103.5],
            "volume": [1000, 1000, 1000, 1000],
        }
    )


def test_backtester_outputs_expected_shapes() -> None:
    engine = BacktestEngine(BacktestConfig(initial_cash=1_000.0, transaction_cost_bps=0.0, slippage_bps=0.0))

    result = engine.run(make_bars(), OneBarSignalStrategy())

    assert len(result.equity_curve) == 4
    assert {"cash", "position", "equity", "returns"}.issubset(result.equity_curve.columns)
    assert {"total_return", "number_of_trades", "exposure"}.issubset(result.metrics)


def test_signal_executes_on_next_bar_open() -> None:
    engine = BacktestEngine(BacktestConfig(initial_cash=1_000.0, transaction_cost_bps=0.0, slippage_bps=0.0))

    result = engine.run(make_bars(), OneBarSignalStrategy())

    buy = result.trades.loc[result.trades["side"] == "BUY"].iloc[0]
    sell = result.trades.loc[result.trades["side"] == "SELL"].iloc[0]

    assert buy["timestamp"] == make_bars()["timestamp"].iloc[2]
    assert buy["price"] == 102.0
    assert sell["timestamp"] == make_bars()["timestamp"].iloc[3]
    assert sell["price"] == 103.0
