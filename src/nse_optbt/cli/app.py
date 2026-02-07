"""Root Typer application for the nse-optbt CLI.

Registers sub-command groups for data management, backtesting, and
analysis operations.

Usage::

    nse-optbt data fetch --symbol NIFTY --months 6
    nse-optbt backtest run --strategy short_straddle
    nse-optbt analyze metrics
"""

from __future__ import annotations

import typer

from .analyze_cmd import analyze_app
from .backtest_cmd import backtest_app
from .data_cmd import data_app

app = typer.Typer(
    name="nse-optbt",
    help="NSE Options Backtesting Tool -- fetch data, run backtests, and analyze results.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

app.add_typer(data_app, name="data", help="Data management commands")
app.add_typer(backtest_app, name="backtest", help="Backtesting commands")
app.add_typer(analyze_app, name="analyze", help="Analysis commands")


@app.callback()
def main() -> None:
    """NSE Options Backtesting Tool.

    Use the sub-commands below to fetch data, run backtests, and
    analyze results.
    """
    pass
