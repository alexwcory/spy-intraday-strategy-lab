"""Trading strategy interfaces and implementations."""

from spy_lab.strategies.base import Strategy
from spy_lab.strategies.moving_average import MovingAverageCrossoverStrategy

__all__ = ["MovingAverageCrossoverStrategy", "Strategy"]
