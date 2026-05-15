# spy-intraday-strategy-lab

An intraday SPY trading strategy research platform. The project is designed to ingest real SPY market data, clean it into a dependable OHLCV schema, run transparent rule-based strategies, and evaluate them with realistic backtesting assumptions.

This is not financial advice. It does not guarantee profitable trading. The Phase 1 moving-average crossover is a research baseline, not a trading recommendation.

## Phase 1 Scope

Phase 1 implements a working vertical slice:

- ingest a real intraday SPY CSV
- normalize and validate OHLCV data
- save cleaned bars as Parquet
- load processed data for downstream research
- generate moving-average crossover target positions
- backtest with next-bar open execution
- include transaction costs and slippage
- save equity curve, trades, and metrics
- run focused pytest coverage

## Setup

Use Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Data

Place your real SPY intraday CSV in:

```text
data/raw/
```

The script can auto-detect the CSV if exactly one `.csv` file exists in `data/raw/`.

Accepted timestamp columns include `timestamp`, `datetime`, `date`, `time`, `Date`, `Datetime`, `DATE`, and `TIME`. If separate date and time columns exist, they are combined.

Accepted OHLCV columns include common case variants of:

```text
open, high, low, close, volume
```

The cleaned schema is:

```text
timestamp, open, high, low, close, volume
```

Naive timestamps are localized to `America/New_York` by default.
Duplicate timestamps are dropped by the demo script by default. For strict audits, pass `--duplicate-policy raise`.

## Run Backtest

With explicit CSV path:

```bash
python scripts/run_backtest.py --csv data/raw/spy_1min_2008_2021_cleaned.csv --force
```

Or auto-detect the only CSV in `data/raw/`:

```bash
python scripts/run_backtest.py --force
```

Outputs are saved to:

```text
data/processed/spy_intraday_cleaned.parquet
data/processed/equity_curve.csv
data/processed/trades.csv
data/processed/metrics.json
```

## Run Tests

```bash
pytest
```

## Current Limitations

- Long-only only.
- No leverage and no shorting.
- Single baseline strategy.
- Simple all-in/all-out sizing.
- Sharpe ratio uses a simple 252-period annualization placeholder; intraday annualization should be refined in later phases.
- No broker integration, live trading, machine learning, evolution loop, regime evaluation, or walk-forward validation yet.

## Planned Future Phases

Phase 2 should add regime labeling and sequential walk-forward validation. Later phases can add Monte Carlo stress testing, strategy robustness ranking, paper trading, and an agentic strategy-generation loop that proposes transparent rule-based variants.
