"""CLI commands for data management.

Provides sub-commands to fetch, validate, enrich, and inspect the
status of historical NSE options data.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table

console = Console()
logger = logging.getLogger(__name__)

data_app = typer.Typer(no_args_is_help=True)


def _parse_date(date_str: Optional[str]) -> Optional[date]:
    """Parse a YYYY-MM-DD date string, returning None if input is None."""
    if date_str is None:
        return None
    try:
        from datetime import datetime
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError:
        console.print(f"[red]Invalid date format: {date_str}. Use YYYY-MM-DD.[/red]")
        raise typer.Exit(code=1)


@data_app.command("fetch")
def fetch(
    symbol: str = typer.Option("NIFTY", "--symbol", "-s", help="Symbol to fetch data for"),
    from_date: Optional[str] = typer.Option(None, "--from", "-f", help="Start date (YYYY-MM-DD)"),
    to_date: Optional[str] = typer.Option(None, "--to", "-t", help="End date (YYYY-MM-DD)"),
    months: int = typer.Option(6, "--months", "-m", help="Number of months to fetch (if no dates specified)"),
    source: str = typer.Option("bhavcopy", "--source", help="Data source: bhavcopy, jugaad, nsepython"),
) -> None:
    """Fetch historical options data from NSE.

    Downloads option chain data for the specified symbol and date range,
    validates it, and stores it in Parquet format.
    """
    # Resolve date range
    end = _parse_date(to_date) or date.today()
    start = _parse_date(from_date) or (end - timedelta(days=months * 30))

    console.print(f"\n[bold]Fetching {symbol} data[/bold]")
    console.print(f"  Source : {source}")
    console.print(f"  Period : {start} to {end}")
    console.print()

    try:
        from ..config import get_config
        from ..data.storage import ParquetStore
        from ..data.metadata import MetadataStore
        from ..data.cleaning import validate_option_data

        cfg = get_config()
        store = ParquetStore()
        meta = MetadataStore()

        # Select fetcher
        if source == "bhavcopy":
            from ..data.fetchers.bhavcopy import BhavCopyFetcher
            fetcher = BhavCopyFetcher()
        elif source == "jugaad":
            from ..data.fetchers.jugaad import JugaadFetcher
            fetcher = JugaadFetcher()
        elif source == "nsepython":
            from ..data.fetchers.nsepython_f import NSEPythonFetcher
            fetcher = NSEPythonFetcher()
        else:
            console.print(f"[red]Unknown source: {source}[/red]")
            raise typer.Exit(code=1)

        # Generate trading days (weekdays as a rough approximation)
        trading_days: list[date] = []
        current = start
        while current <= end:
            if current.weekday() < 5:  # Monday to Friday
                trading_days.append(current)
            current += timedelta(days=1)

        # Filter out already-fetched dates
        unfetched = meta.get_unfetched_dates(symbol, start, end, trading_days)
        if not unfetched:
            console.print("[green]All dates already fetched. Nothing to do.[/green]")
            return

        console.print(f"  Dates to fetch: {len(unfetched)}")
        console.print()

        total_rows = 0
        errors = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Fetching...", total=len(unfetched))

            for trade_date in unfetched:
                try:
                    df = fetcher.fetch_option_chain(symbol=symbol, trade_date=trade_date)

                    if df is not None and not df.empty:
                        clean_df, warnings = validate_option_data(df)
                        for w in warnings:
                            logger.warning("%s: %s", trade_date, w)

                        store.write_options(clean_df, symbol)
                        meta.log_fetch(trade_date, symbol, source, len(clean_df), "success")
                        total_rows += len(clean_df)
                    else:
                        meta.log_fetch(trade_date, symbol, source, 0, "failure")
                        errors += 1

                except Exception as e:
                    logger.error("Error fetching %s for %s: %s", trade_date, symbol, e)
                    meta.log_fetch(trade_date, symbol, source, 0, "failure")
                    errors += 1

                progress.advance(task)

        console.print()
        console.print(f"[bold green]Fetch complete![/bold green]")
        console.print(f"  Total rows: {total_rows:,}")
        console.print(f"  Errors    : {errors}")

    except ImportError as e:
        console.print(f"[red]Missing dependency: {e}[/red]")
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        logger.exception("Fetch failed")
        raise typer.Exit(code=1)


@data_app.command("status")
def status(
    symbol: str = typer.Option("NIFTY", "--symbol", "-s", help="Symbol to check"),
) -> None:
    """Show data status -- available date ranges, row counts."""
    try:
        from ..data.storage import ParquetStore

        store = ParquetStore()
        info = store.data_status(symbol.upper())

        table = Table(title=f"Data Status: {symbol.upper()}")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")

        table.add_row("Symbol", info.get("symbol", "N/A"))
        table.add_row("Options Rows", f"{info.get('options_rows', 0):,}")
        table.add_row("Underlying Rows", f"{info.get('underlying_rows', 0):,}")

        opt_range = info.get("options_date_range")
        if opt_range:
            table.add_row("Options Date Range", f"{opt_range[0]} to {opt_range[1]}")
        else:
            table.add_row("Options Date Range", "No data")

        und_range = info.get("underlying_date_range")
        if und_range:
            table.add_row("Underlying Date Range", f"{und_range[0]} to {und_range[1]}")
        else:
            table.add_row("Underlying Date Range", "No data")

        table.add_row("Expiry Dates", f"{info.get('num_expiry_dates', 0):,}")
        table.add_row("Trading Days", f"{info.get('num_trading_days', 0):,}")

        console.print(table)

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(code=1)


@data_app.command("validate")
def validate(
    symbol: str = typer.Option("NIFTY", "--symbol", "-s", help="Symbol to validate"),
) -> None:
    """Validate stored data for gaps and issues."""
    try:
        from ..data.storage import ParquetStore

        store = ParquetStore()
        info = store.data_status(symbol.upper())

        console.print(f"\n[bold]Validating data for {symbol.upper()}[/bold]")
        console.print()

        opt_rows = info.get("options_rows", 0)
        if opt_rows == 0:
            console.print("[yellow]No options data found.[/yellow]")
            return

        opt_range = info.get("options_date_range")
        if not opt_range:
            console.print("[yellow]No date range found.[/yellow]")
            return

        start, end = opt_range
        console.print(f"  Date range: {start} to {end}")
        console.print(f"  Total rows: {opt_rows:,}")

        # Check for expected trading days vs actual
        expected_days = 0
        current = start
        while current <= end:
            if current.weekday() < 5:
                expected_days += 1
            current += timedelta(days=1)

        actual_days = info.get("num_trading_days", 0)
        # Holidays reduce actual days, so we check for a reasonable ratio
        coverage = (actual_days / expected_days * 100) if expected_days > 0 else 0

        table = Table(title="Validation Results")
        table.add_column("Check", style="cyan")
        table.add_column("Result", style="white")
        table.add_column("Status", style="white")

        # Coverage check
        status_icon = "[green]OK[/green]" if coverage >= 80 else "[yellow]WARN[/yellow]"
        table.add_row(
            "Trading Day Coverage",
            f"{actual_days}/{expected_days} ({coverage:.1f}%)",
            status_icon,
        )

        # Rows per day check
        avg_rows = opt_rows / actual_days if actual_days > 0 else 0
        status_icon = "[green]OK[/green]" if avg_rows > 50 else "[yellow]LOW[/yellow]"
        table.add_row(
            "Avg Rows/Day",
            f"{avg_rows:,.0f}",
            status_icon,
        )

        # Expiry count check
        num_expiries = info.get("num_expiry_dates", 0)
        months_span = max(1, (end - start).days / 30)
        expected_expiries = months_span * 4  # ~4 weekly expiries per month
        status_icon = "[green]OK[/green]" if num_expiries >= expected_expiries * 0.5 else "[yellow]LOW[/yellow]"
        table.add_row(
            "Expiry Dates Found",
            f"{num_expiries}",
            status_icon,
        )

        console.print(table)

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(code=1)


@data_app.command("enrich")
def enrich(
    symbol: str = typer.Option("NIFTY", "--symbol", "-s", help="Symbol to enrich"),
) -> None:
    """Enrich stored data with implied volatility and Greeks.

    Reads existing option data, computes IV using Newton-Raphson,
    then calculates delta, gamma, theta, vega, and rho for each row.
    """
    try:
        from ..config import get_config
        from ..data.storage import ParquetStore

        cfg = get_config()
        store = ParquetStore()
        info = store.data_status(symbol.upper())

        opt_range = info.get("options_date_range")
        if not opt_range:
            console.print("[yellow]No data found to enrich.[/yellow]")
            return

        start, end = opt_range
        console.print(f"\n[bold]Enriching {symbol.upper()} data with IV & Greeks[/bold]")
        console.print(f"  Date range: {start} to {end}")
        console.print()

        # Read all data
        df = store.read_options(symbol, start, end)
        if df.empty:
            console.print("[yellow]No data to enrich.[/yellow]")
            return

        console.print(f"  Rows to process: {len(df):,}")

        r = cfg.pricing.risk_free_rate
        q = cfg.pricing.dividend_yield

        # Compute DTE
        import pandas as pd
        import numpy as np

        df["date"] = pd.to_datetime(df["date"])
        df["expiry_date"] = pd.to_datetime(df["expiry_date"])
        df["dte"] = (df["expiry_date"] - df["date"]).dt.days
        df["T"] = df["dte"] / 365.0

        # Filter: only process rows with T > 0 and valid prices
        mask = (df["T"] > 0) & (df["close"] > 0) & (df["underlying_close"] > 0)
        enrichable = df[mask].copy()

        if enrichable.empty:
            console.print("[yellow]No valid rows to enrich after filtering.[/yellow]")
            return

        from ..pricing.black_scholes import bs_price

        # Compute IV using bisection (vectorized where possible)
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Computing IV and Greeks...", total=1)

            S = enrichable["underlying_close"].values
            K = enrichable["strike"].values
            T = enrichable["T"].values
            market_price = enrichable["close"].values
            option_types = enrichable["option_type"].values

            # Bisection IV solver (vectorized)
            iv_low = np.full_like(S, 0.01)
            iv_high = np.full_like(S, 5.0)
            iv_mid = np.full_like(S, 0.25)

            max_iter = cfg.pricing.iv_solver_max_iter
            tol = cfg.pricing.iv_solver_tolerance

            for _ in range(max_iter):
                # Compute BS price for calls and puts separately
                ce_mask = option_types == "CE"
                pe_mask = option_types == "PE"

                price_mid = np.zeros_like(S)
                if ce_mask.any():
                    price_mid[ce_mask] = bs_price(
                        S[ce_mask], K[ce_mask], T[ce_mask], r, iv_mid[ce_mask],
                        q, option_type="CE",
                    )
                if pe_mask.any():
                    price_mid[pe_mask] = bs_price(
                        S[pe_mask], K[pe_mask], T[pe_mask], r, iv_mid[pe_mask],
                        q, option_type="PE",
                    )

                diff = price_mid - market_price
                too_high = diff > tol
                too_low = diff < -tol
                iv_high = np.where(too_high, iv_mid, iv_high)
                iv_low = np.where(too_low, iv_mid, iv_low)
                iv_mid = (iv_low + iv_high) / 2.0

                if np.all(np.abs(diff) < tol):
                    break

            enrichable["iv"] = iv_mid

            # Compute Greeks
            from ..pricing.greeks import compute_all_greeks

            for otype in ["CE", "PE"]:
                otype_mask = enrichable["option_type"] == otype
                if not otype_mask.any():
                    continue

                sub = enrichable[otype_mask]
                greeks = compute_all_greeks(
                    S=sub["underlying_close"].values,
                    K=sub["strike"].values,
                    T=sub["T"].values,
                    r=r,
                    sigma=sub["iv"].values,
                    q=q,
                    option_type=otype,
                )
                for greek_name, greek_values in greeks.items():
                    enrichable.loc[otype_mask, greek_name] = greek_values

            progress.advance(task)

        # Write back enriched data
        enrichable = enrichable.drop(columns=["dte", "T"], errors="ignore")
        store.write_options(enrichable, symbol)

        console.print(f"\n[bold green]Enrichment complete![/bold green]")
        console.print(f"  Enriched rows: {len(enrichable):,}")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        logger.exception("Enrichment failed")
        raise typer.Exit(code=1)
