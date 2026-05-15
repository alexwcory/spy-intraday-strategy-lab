from __future__ import annotations

import pandas as pd

from spy_lab.strategies import MovingAverageCrossoverStrategy


def test_moving_average_crossover_generates_long_only_targets() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2021-01-04 09:30", periods=6, freq="min", tz="America/New_York"),
            "close": [10.0, 10.0, 10.0, 12.0, 14.0, 16.0],
        }
    )
    strategy = MovingAverageCrossoverStrategy(fast_window=2, slow_window=3)

    signals = strategy.generate_signals(data)

    assert "target_position" in signals.columns
    assert signals["target_position"].tolist() == [0, 0, 0, 1, 1, 1]
    assert set(signals["target_position"].unique()).issubset({0, 1})
