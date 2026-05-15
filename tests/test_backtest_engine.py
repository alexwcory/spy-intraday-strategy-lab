from __future__ import annotations

import pandas as pd
import pytest

from spy_lab.backtesting import BacktestConfig, BacktestEngine, filter_by_date, validate_accounting
from spy_lab.strategies.base import Strategy


class OneBarSignalStrategy(Strategy):
    name = "one_bar_signal"

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"target_position": [0, 1, 0, 0]}, index=data.index)


class BuyAndHoldSignalStrategy(Strategy):
    name = "buy_and_hold_signal"

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"target_position": [1] * len(data)}, index=data.index)


class OneLosingTradeStrategy(Strategy):
    name = "one_losing_trade"

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"target_position": [1, 0, 0]}, index=data.index)


class NeverLongStrategy(Strategy):
    name = "never_long"

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"target_position": [0] * len(data)}, index=data.index)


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


def test_simple_buy_and_hold_equity_identity() -> None:
    bars = pd.DataFrame(
        {
            "timestamp": pd.date_range("2021-01-04 09:30", periods=3, freq="min", tz="America/New_York"),
            "open": [100.0, 110.0, 120.0],
            "high": [101.0, 111.0, 121.0],
            "low": [99.0, 109.0, 119.0],
            "close": [100.0, 110.0, 120.0],
            "volume": [1000, 1000, 1000],
        }
    )
    config = BacktestConfig(initial_cash=1_000.0, transaction_cost_bps=0.0, slippage_bps=0.0)
    result = BacktestEngine(config).run(bars, BuyAndHoldSignalStrategy())

    assert result.trades.loc[result.trades["side"] == "BUY", "shares"].iloc[0] == 9
    assert result.equity_curve["equity"].iloc[-1] == pytest.approx(1_090.0)
    assert validate_accounting(result, config)["equity_identity_ok"] is True


def test_simple_losing_trade_pnl() -> None:
    bars = pd.DataFrame(
        {
            "timestamp": pd.date_range("2021-01-04 09:30", periods=3, freq="min", tz="America/New_York"),
            "open": [100.0, 100.0, 90.0],
            "high": [101.0, 101.0, 91.0],
            "low": [99.0, 99.0, 89.0],
            "close": [100.0, 100.0, 90.0],
            "volume": [1000, 1000, 1000],
        }
    )
    config = BacktestConfig(initial_cash=1_000.0, transaction_cost_bps=0.0, slippage_bps=0.0)
    result = BacktestEngine(config).run(bars, OneLosingTradeStrategy())
    sell = result.trades.loc[result.trades["side"] == "SELL"].iloc[0]

    assert sell["pnl"] == pytest.approx(-100.0)
    assert sell["trade_return"] == pytest.approx(-0.10)
    assert result.equity_curve["equity"].iloc[-1] == pytest.approx(900.0)


def test_transaction_costs_are_not_double_counted() -> None:
    bars = pd.DataFrame(
        {
            "timestamp": pd.date_range("2021-01-04 09:30", periods=3, freq="min", tz="America/New_York"),
            "open": [100.0, 100.0, 100.0],
            "high": [101.0, 101.0, 101.0],
            "low": [99.0, 99.0, 99.0],
            "close": [100.0, 100.0, 100.0],
            "volume": [1000, 1000, 1000],
        }
    )
    config = BacktestConfig(initial_cash=1_000.0, transaction_cost_bps=100.0, slippage_bps=0.0)
    result = BacktestEngine(config).run(bars, OneLosingTradeStrategy())
    sell = result.trades.loc[result.trades["side"] == "SELL"].iloc[0]

    assert result.trades["fee"].sum() == pytest.approx(18.0)
    assert sell["gross_pnl"] == pytest.approx(0.0)
    assert sell["pnl"] == pytest.approx(-18.0)
    assert result.equity_curve["equity"].iloc[-1] == pytest.approx(982.0)


def test_slippage_is_not_double_counted() -> None:
    bars = pd.DataFrame(
        {
            "timestamp": pd.date_range("2021-01-04 09:30", periods=3, freq="min", tz="America/New_York"),
            "open": [100.0, 100.0, 100.0],
            "high": [101.0, 101.0, 101.0],
            "low": [99.0, 99.0, 99.0],
            "close": [100.0, 100.0, 100.0],
            "volume": [1000, 1000, 1000],
        }
    )
    config = BacktestConfig(initial_cash=1_000.0, transaction_cost_bps=0.0, slippage_bps=100.0)
    result = BacktestEngine(config).run(bars, OneLosingTradeStrategy())
    sell = result.trades.loc[result.trades["side"] == "SELL"].iloc[0]

    assert result.trades["slippage_impact"].sum() == pytest.approx(18.0)
    assert sell["gross_pnl"] == pytest.approx(0.0)
    assert sell["pnl"] == pytest.approx(-18.0)
    assert result.equity_curve["equity"].iloc[-1] == pytest.approx(982.0)


def test_no_trades_when_target_position_never_changes() -> None:
    config = BacktestConfig(initial_cash=1_000.0, transaction_cost_bps=0.0, slippage_bps=0.0)

    result = BacktestEngine(config).run(make_bars(), NeverLongStrategy())

    assert result.trades.empty
    assert result.equity_curve["position"].sum() == 0
    assert result.equity_curve["equity"].iloc[-1] == pytest.approx(1_000.0)


def test_date_only_end_date_includes_full_day() -> None:
    bars = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2021-01-04 09:30", "2021-01-04 16:00", "2021-01-05 09:30"]
            ).tz_localize("America/New_York"),
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "volume": [1000, 1000, 1000],
        }
    )

    filtered = filter_by_date(bars, end_date="2021-01-04")

    assert len(filtered) == 2
