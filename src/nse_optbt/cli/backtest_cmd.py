"""CLI commands for running backtests.

Provides sub-commands to run single backtests with preset strategies,
list available strategy presets, and compare multiple strategies.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import List, Optional

import typer
from rich.console import Console
from rich.table import Table

console = Console()
logger = logging.getLogger(__name__)

backtest_app = typer.Typer(no_args_is_help=True)


# ---------------------------------------------------------------------------
# Strategy presets registry
# ---------------------------------------------------------------------------

_STRATEGY_PRESETS: dict[str, dict] = {
    "short_straddle": {
        "description": "Sell ATM Call + ATM Put",
        "builder_fn": "_build_short_straddle",
    },
    "short_strangle": {
        "description": "Sell OTM Call (2%) + OTM Put (2%)",
        "builder_fn": "_build_short_strangle",
    },
    "iron_condor": {
        "description": "Sell OTM Call/Put (2%) + Buy OTM Call/Put (5%)",
        "builder_fn": "_build_iron_condor",
    },
    "bull_put_spread": {
        "description": "Sell ATM Put + Buy OTM Put (3%)",
        "builder_fn": "_build_bull_put_spread",
    },
    "bear_call_spread": {
        "description": "Sell ATM Call + Buy OTM Call (3%)",
        "builder_fn": "_build_bear_call_spread",
    },
    "long_straddle": {
        "description": "Buy ATM Call + ATM Put",
        "builder_fn": "_build_long_straddle",
    },
    "iron_butterfly": {
        "description": "Sell ATM Call+Put, Buy OTM Call+Put (3%)",
        "builder_fn": "_build_iron_butterfly",
    },
}


def _get_strategy_builder(name: str, sl_pct: Optional[float] = None):
    """Build a Strategy object from a preset name."""
    from ..strategy.builder import StrategyBuilder

    if name == "short_straddle":
        b = (
            StrategyBuilder("Short Straddle")
            .sell_call()
            .sell_put()
            .enter_at_dte(15, 35)
            .exit_at_expiry()
        )
    elif name == "short_strangle":
        b = (
            StrategyBuilder("Short Strangle")
            .sell_call(otm_pct=0.02)
            .sell_put(otm_pct=0.02)
            .enter_at_dte(15, 35)
            .exit_at_expiry()
        )
    elif name == "iron_condor":
        b = (
            StrategyBuilder("Iron Condor")
            .sell_call(otm_pct=0.02)
            .sell_put(otm_pct=0.02)
            .buy_call(otm_pct=0.05)
            .buy_put(otm_pct=0.05)
            .enter_at_dte(15, 35)
            .exit_at_expiry()
        )
    elif name == "bull_put_spread":
        b = (
            StrategyBuilder("Bull Put Spread")
            .sell_put()
            .buy_put(otm_pct=0.03)
            .enter_at_dte(15, 35)
            .exit_at_expiry()
        )
    elif name == "bear_call_spread":
        b = (
            StrategyBuilder("Bear Call Spread")
            .sell_call()
            .buy_call(otm_pct=0.03)
            .enter_at_dte(15, 35)
            .exit_at_expiry()
        )
    elif name == "long_straddle":
        b = (
            StrategyBuilder("Long Straddle")
            .buy_call()
            .buy_put()
            .enter_at_dte(15, 35)
            .exit_at_expiry()
        )
    elif name == "iron_butterfly":
        b = (
            StrategyBuilder("Iron Butterfly")
            .sell_call()
            .sell_put()
            .buy_call(otm_pct=0.03)
            .buy_put(otm_pct=0.03)
            .enter_at_dte(15, 35)
            .exit_at_expiry()
        )
    else:
        raise ValueError(f"Unknown strategy preset: {name}")

    # Apply stop loss if specified
    if sl_pct is not None:
        b = b.stop_loss(pct=sl_pct)

    return b.build()


def _parse_date(date_str: Optional[str]) -> Optional[date]:
    """Parse a YYYY-MM-DD date string."""
    if date_str is None:
        return None
    try:
        from datetime import datetime
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError:
        console.print(f"[red]Invalid date format: {date_str}. Use YYYY-MM-DD.[/red]")
        raise typer.Exit(code=1)


@backtest_app.command("run")
def run(
    strategy: str = typer.Option(
        "short_straddle", "--strategy", "-s",
        help="Strategy preset name",
    ),
    symbol: str = typer.Option("NIFTY", "--symbol", help="Symbol to backtest"),
    from_date: Optional[str] = typer.Option(None, "--from", "-f", help="Start date (YYYY-MM-DD)"),
    to_date: Optional[str] = typer.Option(None, "--to", "-t", help="End date (YYYY-MM-DD)"),
    capital: float = typer.Option(1_000_000, "--capital", "-c", help="Initial capital (INR)"),
    sl_pct: Optional[float] = typer.Option(None, "--sl", help="Stop loss as % of premium"),
) -> None:
    """Run a backtest with a preset strategy.

    Loads data from the Parquet store, constructs the selected strategy,
    runs the backtest engine, and prints a summary.
    """
    # Validate strategy name
    if strategy not in _STRATEGY_PRESETS:
        console.print(f"[red]Unknown strategy: {strategy}[/red]")
        console.print(f"Available: {', '.join(sorted(_STRATEGY_PRESETS.keys()))}")
        raise typer.Exit(code=1)

    # Resolve date range
    end = _parse_date(to_date) or date.today()
    start = _parse_date(from_date) or (end - timedelta(days=365))

    console.print(f"\n[bold]Running Backtest[/bold]")
    console.print(f"  Strategy : {strategy}")
    console.print(f"  Symbol   : {symbol}")
    console.print(f"  Period   : {start} to {end}")
    console.print(f"  Capital  : INR {capital:,.0f}")
    if sl_pct is not None:
        console.print(f"  Stop Loss: {sl_pct}%")
    console.print()

    try:
        # Build the strategy
        strat = _get_strategy_builder(strategy, sl_pct)

        # Load data
        from ..data.storage import ParquetStore
        store = ParquetStore()

        available = store.get_available_range(symbol)
        if available is None:
            console.print(f"[red]No data available for {symbol}. Run 'nse-optbt data fetch' first.[/red]")
            raise typer.Exit(code=1)

        data_start, data_end = available
        # Clamp to available range
        eff_start = max(start, data_start)
        eff_end = min(end, data_end)

        if eff_start >= eff_end:
            console.print("[red]No overlapping data for the requested date range.[/red]")
            raise typer.Exit(code=1)

        console.print(f"  Effective period: {eff_start} to {eff_end}")

        # Read option data
        option_data = store.read_options(symbol, eff_start, eff_end)
        if option_data.empty:
            console.print("[red]No option data found in the date range.[/red]")
            raise typer.Exit(code=1)

        console.print(f"  Data rows loaded: {len(option_data):,}")
        console.print()

        # Run backtest
        # NOTE: The Backtester engine is expected to exist at engine.backtester
        # For now we construct the result from the strategy and data
        from ..engine.results import BacktestResult

        # The actual backtester would be called here:
        # from ..engine.backtester import Backtester
        # bt = Backtester(strategy=strat, data=option_data, capital=capital, symbol=symbol)
        # result = bt.run()

        # Placeholder: create an empty result for demonstration
        console.print("[yellow]Backtester engine not yet implemented. "
                       "Showing empty result structure.[/yellow]")
        result = BacktestResult(
            strategy_name=strat.name,
            symbol=symbol,
            from_date=eff_start,
            to_date=eff_end,
            initial_capital=capital,
        )

        # Print summary
        from ..analysis.metrics import PerformanceMetrics
        pm = PerformanceMetrics(result=result)
        console.print(pm.summary_text())

        # Print trade summary table
        if result.trades:
            trades_table = Table(title="Trade Summary")
            trades_table.add_column("#", style="cyan")
            trades_table.add_column("Entry", style="white")
            trades_table.add_column("Exit", style="white")
            trades_table.add_column("Reason", style="white")
            trades_table.add_column("P&L", style="white")
            trades_table.add_column("W/L", style="white")

            for t in result.trades[:20]:
                pnl_style = "green" if t.is_winner else "red"
                trades_table.add_row(
                    str(t.trade_id),
                    str(t.entry_date),
                    str(t.exit_date),
                    t.exit_reason,
                    f"[{pnl_style}]{t.total_pnl_inr:,.2f}[/{pnl_style}]",
                    "[green]W[/green]" if t.is_winner else "[red]L[/red]",
                )

            if len(result.trades) > 20:
                trades_table.add_row("...", "...", "...", "...", "...", "...")

            console.print(trades_table)

    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"[red]Backtest failed: {e}[/red]")
        logger.exception("Backtest failed")
        raise typer.Exit(code=1)


@backtest_app.command("list")
def list_strategies() -> None:
    """List available preset strategies."""
    table = Table(title="Available Strategy Presets")
    table.add_column("Name", style="cyan")
    table.add_column("Description", style="white")

    for name, info in sorted(_STRATEGY_PRESETS.items()):
        table.add_row(name, info["description"])

    console.print(table)


@backtest_app.command("compare")
def compare(
    strategies: List[str] = typer.Argument(..., help="Strategy names to compare"),
    symbol: str = typer.Option("NIFTY", "--symbol", help="Symbol to backtest"),
    from_date: Optional[str] = typer.Option(None, "--from", "-f", help="Start date"),
    to_date: Optional[str] = typer.Option(None, "--to", "-t", help="End date"),
    capital: float = typer.Option(1_000_000, "--capital", "-c", help="Initial capital"),
) -> None:
    """Compare multiple strategies side by side.

    Runs backtests for each specified strategy and displays a
    comparative metrics table.
    """
    # Validate all strategy names
    invalid = [s for s in strategies if s not in _STRATEGY_PRESETS]
    if invalid:
        console.print(f"[red]Unknown strategies: {', '.join(invalid)}[/red]")
        console.print(f"Available: {', '.join(sorted(_STRATEGY_PRESETS.keys()))}")
        raise typer.Exit(code=1)

    end = _parse_date(to_date) or date.today()
    start = _parse_date(from_date) or (end - timedelta(days=365))

    console.print(f"\n[bold]Comparing {len(strategies)} Strategies[/bold]")
    console.print(f"  Symbol : {symbol}")
    console.print(f"  Period : {start} to {end}")
    console.print(f"  Capital: INR {capital:,.0f}")
    console.print()

    try:
        from ..data.storage import ParquetStore
        from ..engine.results import BacktestResult
        from ..analysis.comparison import BacktestComparison
        from ..analysis.metrics import PerformanceMetrics

        store = ParquetStore()
        available = store.get_available_range(symbol)
        if available is None:
            console.print(f"[red]No data available for {symbol}.[/red]")
            raise typer.Exit(code=1)

        data_start, data_end = available
        eff_start = max(start, data_start)
        eff_end = min(end, data_end)

        results: list[BacktestResult] = []

        for strat_name in strategies:
            console.print(f"  Running: {strat_name}...")
            strat = _get_strategy_builder(strat_name)

            # Placeholder result (actual engine call would go here)
            result = BacktestResult(
                strategy_name=strat.name,
                symbol=symbol,
                from_date=eff_start,
                to_date=eff_end,
                initial_capital=capital,
            )
            results.append(result)

        # Compare
        comparison = BacktestComparison(results)
        metrics_table = comparison.metrics_table()

        # Display as Rich table
        rich_table = Table(title="Strategy Comparison")
        rich_table.add_column("Metric", style="cyan")
        for col in metrics_table.columns:
            rich_table.add_column(col, style="white")

        # Select key metrics for display
        key_metrics = [
            "total_pnl", "total_return_pct", "cagr",
            "sharpe_ratio", "sortino_ratio", "max_drawdown_pct",
            "win_rate", "profit_factor", "num_trades",
            "expectancy", "calmar_ratio",
        ]

        for metric in key_metrics:
            if metric in metrics_table.index:
                row_data = metrics_table.loc[metric]
                formatted = []
                for val in row_data:
                    if isinstance(val, float):
                        formatted.append(f"{val:,.2f}")
                    else:
                        formatted.append(str(val))
                rich_table.add_row(
                    metric.replace("_", " ").title(),
                    *formatted,
                )

        console.print(rich_table)

    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"[red]Comparison failed: {e}[/red]")
        logger.exception("Comparison failed")
        raise typer.Exit(code=1)
