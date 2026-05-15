"""Moving average crossover strategy."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from spy_lab.strategies.base import Strategy


@dataclass(frozen=True)
class MovingAverageCrossoverStrategy(Strategy):
    """Long-only moving average crossover using current and past closes only."""

    fast_window: int = 20
    slow_window: int = 50

    @property
    def name(self) -> str:
        return f"ma_crossover_{self.fast_window}_{self.slow_window}"

    def __post_init__(self) -> None:
        if self.fast_window <= 0 or self.slow_window <= 0:
            raise ValueError("Moving average windows must be positive integers.")
        if self.fast_window >= self.slow_window:
            raise ValueError("fast_window must be less than slow_window.")

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        if "close" not in data.columns:
            raise ValueError("MovingAverageCrossoverStrategy requires a close column.")

        signals = pd.DataFrame(index=data.index)
        signals["timestamp"] = data["timestamp"].values if "timestamp" in data.columns else data.index
        signals["fast_ma"] = data["close"].rolling(self.fast_window, min_periods=self.fast_window).mean()
        signals["slow_ma"] = data["close"].rolling(self.slow_window, min_periods=self.slow_window).mean()
        signals["target_position"] = (signals["fast_ma"] > signals["slow_ma"]).astype(int)
        return signals
