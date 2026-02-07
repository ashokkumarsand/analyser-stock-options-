"""CLI commands for running backtests.

Provides sub-commands to run single backtests with preset strategies,
list available strategy presets, compare multiple strategies, and
run fully custom or weekly-expiry backtests.
"""

from __future__ import annotations

import logging
import re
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


# ---------------------------------------------------------------------------
# Leg parser  —  "sell ce 24600"  /  "buy pe otm5%"  /  "sell ce atm"
# ---------------------------------------------------------------------------

def _parse_leg(leg_str: str) -> dict:
    """Parse a leg specification string.

    Supported formats::

        sell ce 24600       # fixed strike
        buy  pe 22000       # fixed strike
        sell ce atm         # at-the-money
        sell pe otm5%       # 5 % OTM
        buy  ce otm500pts   # 500 points OTM
        sell ce itm3%       # 3 % ITM

    Returns a dict with keys: action, option_type, strike_kwargs (dict
    that can be unpacked into StrategyBuilder.sell_call / etc.).
    """
    parts = leg_str.strip().lower().split()
    if len(parts) != 3:
        raise typer.BadParameter(
            f"Invalid leg: '{leg_str}'. "
            "Format: 'sell/buy ce/pe <strike|atm|otmN%|otmNpts>'"
        )

    action, opt_type, strike_spec = parts

    if action not in ("sell", "buy"):
        raise typer.BadParameter(f"Invalid action '{action}'. Use 'sell' or 'buy'.")

    if opt_type in ("ce", "call"):
        opt_type = "CE"
    elif opt_type in ("pe", "put"):
        opt_type = "PE"
    else:
        raise typer.BadParameter(f"Invalid type '{opt_type}'. Use ce/call or pe/put.")

    # Parse strike specification
    strike_kwargs: dict = {}
    if strike_spec == "atm":
        pass  # default is ATM
    elif m := re.fullmatch(r"otm([\d.]+)%", strike_spec):
        strike_kwargs["otm_pct"] = float(m.group(1)) / 100.0
    elif m := re.fullmatch(r"otm([\d.]+)pts?", strike_spec):
        strike_kwargs["otm_points"] = float(m.group(1))
    elif m := re.fullmatch(r"itm([\d.]+)%", strike_spec):
        strike_kwargs["itm_pct"] = float(m.group(1)) / 100.0
    elif m := re.fullmatch(r"itm([\d.]+)pts?", strike_spec):
        strike_kwargs["itm_points"] = float(m.group(1))
    else:
        try:
            strike_kwargs["strike"] = float(strike_spec)
        except ValueError:
            raise typer.BadParameter(
                f"Invalid strike '{strike_spec}'. "
                "Use a number, 'atm', 'otm5%', 'otm500pts', 'itm3%'."
            )

    return {"action": action, "option_type": opt_type, "strike_kwargs": strike_kwargs}


def _build_from_legs(
    legs: List[str],
    *,
    name: str = "Custom Strategy",
    entry_dte_min: int = 2,
    entry_dte_max: int = 7,
    every_expiry: bool = False,
    max_positions: int = 1,
    exit_at_expiry: bool = True,
    hold_days: Optional[int] = None,
    sl_pct: Optional[float] = None,
    tp_pct: Optional[float] = None,
):
    """Build a Strategy from --leg spec strings."""
    from ..strategy.builder import StrategyBuilder

    b = StrategyBuilder(name)

    for leg_str in legs:
        parsed = _parse_leg(leg_str)
        action = parsed["action"]
        opt = parsed["option_type"]
        kw = parsed["strike_kwargs"]

        if action == "sell" and opt == "CE":
            b.sell_call(**kw)
        elif action == "sell" and opt == "PE":
            b.sell_put(**kw)
        elif action == "buy" and opt == "CE":
            b.buy_call(**kw)
        elif action == "buy" and opt == "PE":
            b.buy_put(**kw)

    # Entry
    if every_expiry:
        b.enter_every_expiry()
    b.enter_at_dte(entry_dte_min, entry_dte_max)
    b.max_positions(max_positions)

    # Exit
    if exit_at_expiry:
        b.exit_at_expiry()
    if hold_days is not None:
        b.max_holding(hold_days)
    if sl_pct is not None:
        b.stop_loss(pct=sl_pct)
    if tp_pct is not None:
        b.take_profit(pct=tp_pct)

    return b.build()


# ---------------------------------------------------------------------------
# Shared trade output
# ---------------------------------------------------------------------------

def _print_trades(result, *, show_legs: bool = True, max_trades: int = 50) -> None:
    """Print detailed trade-by-trade results."""
    if not result.trades:
        console.print("[yellow]No trades executed.[/yellow]")
        return

    trades_table = Table(title="Trade Details")
    trades_table.add_column("#", style="cyan", width=4)
    trades_table.add_column("Entry", style="white")
    trades_table.add_column("Exit", style="white")
    trades_table.add_column("Reason", style="white")
    trades_table.add_column("Legs", style="dim")
    trades_table.add_column("P&L", justify="right")
    trades_table.add_column("W/L", justify="center", width=3)

    for t in result.trades[:max_trades]:
        # Build legs summary
        legs_parts = []
        for lg in t.legs:
            d = "S" if lg.direction == "SELL" else "B"
            legs_parts.append(
                f"{d} {lg.option_type} {lg.strike:,.0f} "
                f"@{lg.entry_price:.1f}->{lg.exit_price:.1f}"
            )
        legs_str = "\n".join(legs_parts) if show_legs else f"{len(t.legs)} legs"

        pnl_style = "green" if t.is_winner else "red"
        trades_table.add_row(
            str(t.trade_id),
            str(t.entry_date),
            str(t.exit_date),
            t.exit_reason,
            legs_str,
            f"[{pnl_style}]{t.total_pnl_inr:,.0f}[/{pnl_style}]",
            "[green]W[/green]" if t.is_winner else "[red]L[/red]",
        )

    if len(result.trades) > max_trades:
        trades_table.add_row("...", "...", "...", "...", "...", "...", "...")

    console.print(trades_table)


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

        # Run backtest using the actual engine
        from ..engine.backtest import Backtester

        console.print("  Running backtester...")
        console.print()

        bt = Backtester(
            strategy=strat,
            symbol=symbol,
            from_date=eff_start,
            to_date=eff_end,
            store=store,
            capital=capital,
        )
        result = bt.run()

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
        from ..engine.backtest import Backtester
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

            bt = Backtester(
                strategy=strat,
                symbol=symbol,
                from_date=eff_start,
                to_date=eff_end,
                store=store,
                capital=capital,
            )
            result = bt.run()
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


# ---------------------------------------------------------------------------
# backtest custom  —  fully custom strategy via --leg specs
# ---------------------------------------------------------------------------

@backtest_app.command("custom")
def custom(
    leg: List[str] = typer.Option(
        ..., "--leg", "-l",
        help=(
            "Leg spec (repeatable). Format: 'sell/buy ce/pe <strike>'. "
            "Strike can be a number (24600), 'atm', 'otm5%', 'otm500pts', 'itm3%'."
        ),
    ),
    symbol: str = typer.Option("NIFTY", "--symbol", help="Underlying symbol"),
    expiry: Optional[str] = typer.Option(
        None, "--expiry", "-e",
        help="Target expiry date (YYYY-MM-DD). Overrides DTE-based entry.",
    ),
    from_date: Optional[str] = typer.Option(None, "--from", "-f", help="Start / entry date (YYYY-MM-DD)"),
    to_date: Optional[str] = typer.Option(None, "--to", "-t", help="End / exit date (YYYY-MM-DD)"),
    hold_days: Optional[int] = typer.Option(None, "--hold-days", help="Max holding period in days"),
    exit_at_expiry: bool = typer.Option(True, "--exit-at-expiry/--no-exit-at-expiry", help="Exit at expiry"),
    sl_pct: Optional[float] = typer.Option(None, "--sl", help="Stop loss as %% of premium"),
    tp_pct: Optional[float] = typer.Option(None, "--tp", help="Take profit as %% of max profit"),
    capital: float = typer.Option(1_000_000, "--capital", "-c", help="Initial capital (INR)"),
    name: str = typer.Option("Custom Strategy", "--name", "-n", help="Strategy name"),
) -> None:
    """Run a custom strategy defined via --leg options.

    Examples::

      # Sell specific strikes for a given expiry
      nse-optbt backtest custom \\
        --leg "sell ce 24600" --leg "sell pe 22250" \\
        --expiry 2024-07-04 --from 2024-06-27

      # Iron condor with OTM percentages
      nse-optbt backtest custom \\
        --leg "sell ce otm3%" --leg "sell pe otm3%" \\
        --leg "buy ce otm6%" --leg "buy pe otm6%" \\
        --from 2024-06-03 --to 2024-07-05

      # Buy straddle with stop loss
      nse-optbt backtest custom \\
        --leg "buy ce atm" --leg "buy pe atm" \\
        --from 2024-06-10 --to 2024-06-20 --sl 50
    """
    try:
        from ..data.storage import ParquetStore
        from ..engine.backtest import Backtester
        from ..analysis.metrics import PerformanceMetrics

        store = ParquetStore()

        # Resolve dates
        expiry_date = _parse_date(expiry)
        start = _parse_date(from_date)
        end = _parse_date(to_date)

        # If expiry given but no from_date, enter 7 days before expiry
        if expiry_date and not start:
            start = expiry_date - timedelta(days=7)
        # If expiry given but no to_date, end at expiry
        if expiry_date and not end:
            end = expiry_date

        # Fallback defaults
        if not end:
            available = store.get_available_range(symbol)
            if available is None:
                console.print(f"[red]No data for {symbol}. Run 'nse-optbt data fetch' first.[/red]")
                raise typer.Exit(code=1)
            end = available[1]
        if not start:
            start = end - timedelta(days=30)

        # Clamp to available data
        available = store.get_available_range(symbol)
        if available is None:
            console.print(f"[red]No data for {symbol}. Run 'nse-optbt data fetch' first.[/red]")
            raise typer.Exit(code=1)
        eff_start = max(start, available[0])
        eff_end = min(end, available[1])

        # Compute DTE range from dates
        if expiry_date:
            dte_from_start = (expiry_date - eff_start).days
            entry_dte_min = max(0, dte_from_start - 2)
            entry_dte_max = dte_from_start + 2
        else:
            entry_dte_min = 0
            entry_dte_max = 45

        strat = _build_from_legs(
            leg,
            name=name,
            entry_dte_min=entry_dte_min,
            entry_dte_max=entry_dte_max,
            every_expiry=False,
            max_positions=1,
            exit_at_expiry=exit_at_expiry,
            hold_days=hold_days,
            sl_pct=sl_pct,
            tp_pct=tp_pct,
        )

        console.print(f"\n[bold]Custom Backtest: {name}[/bold]")
        console.print(f"  Symbol : {symbol}")
        console.print(f"  Period : {eff_start} to {eff_end}")
        if expiry_date:
            console.print(f"  Expiry : {expiry_date}")
        console.print(f"  Legs   : {', '.join(leg)}")
        console.print(f"  Capital: INR {capital:,.0f}")
        if sl_pct is not None:
            console.print(f"  SL     : {sl_pct}%")
        if tp_pct is not None:
            console.print(f"  TP     : {tp_pct}%")
        console.print()

        bt = Backtester(
            strategy=strat, symbol=symbol,
            from_date=eff_start, to_date=eff_end,
            store=store, capital=capital,
        )
        result = bt.run()

        pm = PerformanceMetrics(result=result)
        console.print(pm.summary_text())
        _print_trades(result)

    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"[red]Custom backtest failed: {e}[/red]")
        logger.exception("Custom backtest failed")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# backtest weekly  —  trade every weekly expiry cycle
# ---------------------------------------------------------------------------

@backtest_app.command("weekly")
def weekly(
    leg: Optional[List[str]] = typer.Option(
        None, "--leg", "-l",
        help="Leg spec (repeatable). Same format as 'custom' command.",
    ),
    preset: Optional[str] = typer.Option(
        None, "--preset", "-p",
        help="Use a preset strategy instead of --leg (overrides DTE to weekly).",
    ),
    symbol: str = typer.Option("NIFTY", "--symbol", help="Underlying symbol"),
    from_date: Optional[str] = typer.Option(None, "--from", "-f", help="Start date (YYYY-MM-DD)"),
    to_date: Optional[str] = typer.Option(None, "--to", "-t", help="End date (YYYY-MM-DD)"),
    entry_dte_min: int = typer.Option(2, "--dte-min", help="Min DTE for entry (default: 2)"),
    entry_dte_max: int = typer.Option(7, "--dte-max", help="Max DTE for entry (default: 7)"),
    sl_pct: Optional[float] = typer.Option(None, "--sl", help="Stop loss as %% of premium"),
    tp_pct: Optional[float] = typer.Option(None, "--tp", help="Take profit as %% of max profit"),
    capital: float = typer.Option(1_000_000, "--capital", "-c", help="Initial capital (INR)"),
    max_positions: int = typer.Option(1, "--max-pos", help="Max concurrent positions"),
) -> None:
    """Backtest a strategy on every weekly expiry cycle.

    Enters a fresh position each week targeting the upcoming Thursday
    expiry, holds until expiry, then repeats for the next week.

    Supply legs via --leg or pick a preset via --preset.

    Examples::

      # Sell far OTM strangle every week
      nse-optbt backtest weekly \\
        --leg "sell ce otm5%" --leg "sell pe otm5%" \\
        --from 2024-06-03 --to 2024-07-05

      # Weekly iron condor
      nse-optbt backtest weekly \\
        --leg "sell ce otm3%" --leg "sell pe otm3%" \\
        --leg "buy ce otm6%" --leg "buy pe otm6%" \\
        --from 2024-06-03 --to 2024-07-05

      # Use a preset in weekly mode
      nse-optbt backtest weekly --preset short_straddle \\
        --from 2024-06-03 --to 2024-07-05

      # With stop loss
      nse-optbt backtest weekly \\
        --leg "sell ce otm5%" --leg "sell pe otm5%" \\
        --from 2024-06-03 --to 2024-07-05 --sl 100
    """
    if not leg and not preset:
        console.print("[red]Provide --leg specs or --preset.[/red]")
        console.print("  Example: --leg 'sell ce otm5%' --leg 'sell pe otm5%'")
        console.print(f"  Presets: {', '.join(sorted(_STRATEGY_PRESETS.keys()))}")
        raise typer.Exit(code=1)

    try:
        from ..data.storage import ParquetStore
        from ..engine.backtest import Backtester
        from ..analysis.metrics import PerformanceMetrics
        from ..strategy.builder import StrategyBuilder

        store = ParquetStore()

        available = store.get_available_range(symbol)
        if available is None:
            console.print(f"[red]No data for {symbol}. Run 'nse-optbt data fetch' first.[/red]")
            raise typer.Exit(code=1)

        end = _parse_date(to_date) or available[1]
        start = _parse_date(from_date) or (end - timedelta(days=30))
        eff_start = max(start, available[0])
        eff_end = min(end, available[1])

        # Build strategy
        if preset:
            if preset not in _STRATEGY_PRESETS:
                console.print(f"[red]Unknown preset: {preset}[/red]")
                console.print(f"Available: {', '.join(sorted(_STRATEGY_PRESETS.keys()))}")
                raise typer.Exit(code=1)
            # Rebuild the preset with weekly entry timing
            strat = _get_strategy_builder(preset, sl_pct)
            # Override entry to weekly
            strat.entry.timing = __import__(
                "nse_optbt.strategy.signals", fromlist=["EntryTiming"]
            ).EntryTiming.EVERY_EXPIRY
            strat.entry.dte_min = entry_dte_min
            strat.entry.dte_max = entry_dte_max
            strat.entry.max_positions = max_positions
            strategy_desc = f"{preset} (weekly)"
        else:
            strat = _build_from_legs(
                leg,
                name="Weekly Custom",
                entry_dte_min=entry_dte_min,
                entry_dte_max=entry_dte_max,
                every_expiry=True,
                max_positions=max_positions,
                exit_at_expiry=True,
                sl_pct=sl_pct,
                tp_pct=tp_pct,
            )
            strategy_desc = ", ".join(leg)

        console.print(f"\n[bold]Weekly Backtest[/bold]")
        console.print(f"  Symbol  : {symbol}")
        console.print(f"  Period  : {eff_start} to {eff_end}")
        console.print(f"  Strategy: {strategy_desc}")
        console.print(f"  Entry   : DTE {entry_dte_min}-{entry_dte_max}")
        console.print(f"  Capital : INR {capital:,.0f}")
        if sl_pct is not None:
            console.print(f"  SL      : {sl_pct}%")
        if tp_pct is not None:
            console.print(f"  TP      : {tp_pct}%")
        console.print()

        bt = Backtester(
            strategy=strat, symbol=symbol,
            from_date=eff_start, to_date=eff_end,
            store=store, capital=capital,
        )
        result = bt.run()

        pm = PerformanceMetrics(result=result)
        console.print(pm.summary_text())
        _print_trades(result)

    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"[red]Weekly backtest failed: {e}[/red]")
        logger.exception("Weekly backtest failed")
        raise typer.Exit(code=1)
