# Architecture

## Long-Term Vision

`spy-intraday-strategy-lab` is intended to become a modular SPY intraday strategy research platform. The goal is disciplined research infrastructure, not a guaranteed profitable bot.

The long-term system should support historical and intraday data ingestion, clean OHLCV storage, transparent rule-based strategies, realistic backtesting, regime-aware evaluation, walk-forward validation, Monte Carlo stress testing, paper trading, and eventually an evolutionary loop for generating and mutating strategies.

## Data Layer

The data layer is responsible for moving raw vendor CSV files into a normalized downstream format:

```text
timestamp, open, high, low, close, volume
```

Phase 1 uses pandas for ingestion and validation, then writes Parquet with pyarrow. DuckDB is included so later analysis can query processed Parquet directly without loading every workflow into memory.

Key rules:

- raw data remains in `data/raw/`
- cleaned data is written to `data/processed/`
- timestamps are sorted and timezone-aware where practical
- duplicate timestamps are rejected by default
- OHLCV relationships and nonnegative volume are validated

## Strategy Layer

Strategies expose a simple interface:

```python
generate_signals(data) -> DataFrame
```

The returned frame must include `target_position`. Phase 1 includes `MovingAverageCrossoverStrategy`, a long-only baseline that uses rolling means of current and past closes only.

The strategy layer is intentionally parameterized so later walk-forward validation and mutation can tune strategy settings.

## Backtesting Layer

The Phase 1 backtester consumes cleaned OHLCV data and strategy signals. To avoid look-ahead bias, a signal calculated from bar `t` is shifted forward and can only execute on bar `t+1`.

Execution assumptions:

- next-bar open fills
- long-only
- no leverage
- no shorting
- all-in/all-out sizing for the baseline
- configurable transaction costs and slippage in basis points

The engine produces an equity curve, execution-level trade log, and metrics dictionary.

## Metrics Layer

Phase 1 metrics are intentionally simple:

- total return
- win rate
- Sharpe ratio
- max drawdown
- number of completed trades
- average trade return
- best trade
- worst trade
- exposure

Later phases should refine intraday annualization and add robustness measures such as profit factor, return consistency, tail risk, and parameter sensitivity.

## Phase 2 Direction

Phase 2 should add regime evaluation and walk-forward validation:

- define market regimes for bull, bear/crash, and range-bound periods
- split the historical dataset into sequential train/test windows
- evaluate strategy parameters only on past training windows
- test selected parameters on the next unseen window
- report robustness by regime and window
- preserve the Phase 1 no-look-ahead execution rule
