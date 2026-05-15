from __future__ import annotations

import pandas as pd
import pytest

from spy_lab.backtesting.metrics import calculate_metrics


def test_metrics_calculation() -> None:
    equity_curve = pd.DataFrame(
        {
            "timestamp": pd.date_range("2021-01-04", periods=4, freq="D", tz="America/New_York"),
            "equity": [100.0, 110.0, 105.0, 120.0],
            "returns": [0.0, 0.10, -0.0454545, 0.1428571],
            "position": [0, 10, 10, 0],
        }
    )
    trades = pd.DataFrame(
        {
            "timestamp": pd.date_range("2021-01-04", periods=2, freq="D", tz="America/New_York"),
            "side": ["SELL", "SELL"],
            "pnl": [10.0, -5.0],
            "trade_return": [0.10, -0.05],
        }
    )

    metrics = calculate_metrics(equity_curve, trades)

    assert metrics["total_return"] == pytest.approx(0.2)
    assert metrics["number_of_trades"] == 2
    assert metrics["win_rate"] == 0.5
    assert metrics["average_trade_return"] == pytest.approx(0.025)
    assert metrics["best_trade"] == pytest.approx(0.10)
    assert metrics["worst_trade"] == pytest.approx(-0.05)
    assert metrics["exposure"] == 0.5
