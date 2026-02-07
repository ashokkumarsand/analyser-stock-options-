# NSE Options Backtesting

Python application for fetching NSE (National Stock Exchange of India) options data and backtesting trading strategies.

## Features

- **Data Pipeline**: Fetch options data from NSE bhav copy archives, jugaad-data, and nsepython
- **Parquet Storage**: Columnar storage with DuckDB query engine
- **Options Pricing**: Vectorized Black-Scholes with IV solver and full Greeks
- **Strategy Framework**: Fluent builder API with 12+ preset strategies (iron condors, butterflies, straddles, etc.)
- **Backtesting Engine**: Daily-loop engine with position tracking, slippage models, and margin estimation
- **Analysis**: Sharpe, Sortino, max drawdown, win rate, profit factor, and more
- **Visualization**: Payoff diagrams, equity curves, IV surfaces, OI analysis
- **CLI**: Full command-line interface via Typer + Rich

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick Start

```bash
# Fetch data
nse-optbt data fetch --symbol NIFTY --from-date 2024-01-01 --to-date 2024-12-31

# Enrich with IV and Greeks
nse-optbt data enrich --symbol NIFTY

# Run a backtest
nse-optbt backtest run --symbol NIFTY --strategy short-straddle --from-date 2024-01-01 --to-date 2024-12-31

# Analyze results
nse-optbt analyze metrics --backtest-id <id>
```

## Strategy Examples

```python
from nse_optbt.strategy import presets, StrategyBuilder

# Preset - one line
strategy = presets.iron_condor(put_sell_otm=0.04, call_sell_otm=0.04)

# Builder - flexible
strategy = (
    StrategyBuilder("Jade Lizard")
    .sell_put(otm_pct=0.03, lots=1)
    .sell_call(otm_pct=0.02, lots=1)
    .buy_call(otm_pct=0.05, lots=1)
    .enter_at_dte(20, 35)
    .exit_at_dte(1)
    .stop_loss(pct=100)
    .build()
)
```

## Supported Symbols

- NIFTY 50
- Bank Nifty
- Fin Nifty
- Midcap Nifty

## Testing

```bash
pytest
```
