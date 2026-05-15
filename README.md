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

Useful parameter controls:

```bash
python scripts/run_backtest.py \
  --csv data/raw/spy_1min_2008_2021_cleaned.csv \
  --fast-window 50 \
  --slow-window 200 \
  --transaction-cost-bps 0 \
  --slippage-bps 0 \
  --start-date 2018-01-01 \
  --end-date 2020-12-31
```

Outputs are saved to:

```text
data/processed/spy_intraday_cleaned.parquet
data/processed/equity_curve.csv
data/processed/trades.csv
data/processed/metrics.json
data/processed/benchmarks.json
data/processed/accounting_checks.json
data/processed/trade_diagnostics.json
data/processed/signal_diagnostics.json
data/processed/first_10_trades.csv
data/processed/last_10_trades.csv
data/processed/buy_hold_equity_curve.csv
data/processed/benchmark_relative_metrics.json
data/processed/annual_returns.csv
data/processed/monthly_returns.csv
data/processed/time_of_day_diagnostics.csv
data/processed/holding_period_diagnostics.csv
data/processed/trade_distribution_diagnostics.json
data/processed/completed_trades.csv
```

## Phase 1.5 Validation

The initial moving-average crossover is only a baseline. Bad results are expected and useful: they help validate that the research engine is applying costs, slippage, execution timing, and accounting honestly before more strategies are added.

Phase 1.5 adds:

- accounting checks for cash, position, equity identity, fees, no leverage, and long-only behavior
- benchmark comparison against buy-and-hold SPY, cash, zero-cost strategy, and configured-cost strategy
- trade diagnostics such as holding period, trades per year, costs, slippage impact, and gross vs net trade return
- signal diagnostics such as position changes, percent long, entries, exits, and binary target-position validation

Run the validation backtest:

```bash
python scripts/run_backtest.py --csv data/raw/spy_1min_2008_2021_cleaned.csv --force
```

Run a small moving-average parameter sweep:

```bash
python scripts/sweep_moving_average.py --csv data/raw/spy_1min_2008_2021_cleaned.csv
```

Sweep results are saved to:

```text
data/processed/ma_sweep_results.csv
```

## Diagnostics And Reporting

Total return alone is not enough. A strategy can show a high return while taking severe drawdowns, relying on one outlier trade, trading too often for realistic costs, or simply behaving like buy-and-hold with extra complexity. The diagnostics layer compares the strategy against buy-and-hold SPY and adds CAGR, volatility, Sortino, Calmar, drawdown duration, benchmark correlation, beta, and exposure-adjusted return.

Cost sensitivity is especially important for intraday systems. Run:

```bash
python scripts/cost_sensitivity.py --csv data/raw/spy_1min_2008_2021_cleaned.csv
```

This writes:

```text
data/processed/cost_sensitivity.csv
```

If performance collapses as cost/slippage assumptions rise, the strategy is likely depending on tiny per-trade edges that may not survive execution friction.

Time-of-day and holding-period diagnostics help locate where the baseline is doing useful work and where it is just churning. They bucket completed trades by entry time and holding duration, then report win rate, average return, median return, PnL contribution, and profit factor.

Benchmark comparison matters because SPY has strong long-term drift. A strategy that makes money but underperforms buy-and-hold, has high beta, or only wins by being invested most of the time may not be adding enough value to justify complexity.

Generate charts after running the backtest, cost sensitivity, and optionally the MA sweep:

```bash
python scripts/generate_report_charts.py
```

Charts are saved to:

```text
reports/figures/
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
- Annualization is inferred from elapsed time and bar count, but market-session calendar handling can still be refined.
- No broker integration, live trading, machine learning, evolution loop, regime evaluation, or walk-forward validation yet.

## Planned Future Phases

Phase 2 should add regime labeling and sequential walk-forward validation. Later phases can add Monte Carlo stress testing, strategy robustness ranking, paper trading, and an agentic strategy-generation loop that proposes transparent rule-based variants.
