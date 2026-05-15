"""Execution price and fee helpers."""

from __future__ import annotations


def bps_to_decimal(bps: float) -> float:
    """Convert basis points to a decimal rate."""

    return bps / 10_000.0


def apply_slippage(price: float, side: str, slippage_bps: float) -> float:
    """Return side-adjusted execution price after slippage."""

    rate = bps_to_decimal(slippage_bps)
    if side == "BUY":
        return price * (1.0 + rate)
    if side == "SELL":
        return price * (1.0 - rate)
    raise ValueError("side must be BUY or SELL.")


def transaction_fee(notional: float, transaction_cost_bps: float) -> float:
    """Calculate transaction cost for a filled notional value."""

    return abs(notional) * bps_to_decimal(transaction_cost_bps)
