"""CLI commands for analysis and visualization.

Provides sub-commands to view trade logs, compute metrics, and
generate charts from backtest results.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

console = Console()
logger = logging.getLogger(__name__)

analyze_app = typer.Typer(no_args_is_help=True)

# Default location for persisted backtest results
_RESULTS_DIR = Path("data") / "results"


def _load_latest_result():
    """Load the most recent backtest result from disk.

    Looks for JSON files in the results directory and loads the
    newest one.
    """
    from ..engine.results import BacktestResult, TradeRecord, LegRecord, DailyEquity
    from datetime import date as date_type

    results_dir = _RESULTS_DIR
    if not results_dir.exists():
        return None

    json_files = sorted(results_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not json_files:
        return None

    latest = json_files[-1]
    try:
        data = json.loads(latest.read_text())

        # Reconstruct trades
        trades = []
        for td in data.get("trades", []):
            legs = []
            for ld in td.get("legs", []):
                legs.append(LegRecord(
                    option_type=ld["option_type"],
                    direction=ld["direction"],
                    strike=ld["strike"],
                    expiry_date=date_type.fromisoformat(ld["expiry_date"]),
                    lots=ld["lots"],
                    lot_size=ld["lot_size"],
                    entry_price=ld["entry_price"],
                    exit_price=ld["exit_price"],
                    entry_date=date_type.fromisoformat(ld["entry_date"]),
                    exit_date=date_type.fromisoformat(ld["exit_date"]),
                    pnl=ld["pnl"],
                    label=ld.get("label", ""),
                ))
            trades.append(TradeRecord(
                trade_id=td["trade_id"],
                strategy_name=td["strategy_name"],
                symbol=td["symbol"],
                entry_date=date_type.fromisoformat(td["entry_date"]),
                exit_date=date_type.fromisoformat(td["exit_date"]),
                exit_reason=td["exit_reason"],
                legs=legs,
                entry_premium=td.get("entry_premium", 0),
                exit_premium=td.get("exit_premium", 0),
                total_pnl=td.get("total_pnl", 0),
                total_pnl_inr=td.get("total_pnl_inr", 0),
                margin_used=td.get("margin_used", 0),
                max_drawdown=td.get("max_drawdown", 0),
                max_profit=td.get("max_profit", 0),
                holding_days=td.get("holding_days", 0),
            ))

        # Reconstruct equity
        daily_equity = []
        for ed in data.get("daily_equity", []):
            daily_equity.append(DailyEquity(
                date=date_type.fromisoformat(ed["date"]),
                equity=ed["equity"],
                daily_pnl=ed["daily_pnl"],
                cumulative_pnl=ed["cumulative_pnl"],
                open_positions=ed["open_positions"],
                margin_used=ed["margin_used"],
                mtm=ed.get("mtm", 0),
                drawdown=ed.get("drawdown", 0),
            ))

        result = BacktestResult(
            strategy_name=data["strategy_name"],
            symbol=data["symbol"],
            from_date=date_type.fromisoformat(data["from_date"]),
            to_date=date_type.fromisoformat(data["to_date"]),
            initial_capital=data["initial_capital"],
            trades=trades,
            daily_equity=daily_equity,
        )
        return result

    except (json.JSONDecodeError, KeyError, TypeError) as e:
        logger.error("Failed to load result from %s: %s", latest, e)
        return None


@analyze_app.command("trades")
def trades(
    backtest_id: Optional[str] = typer.Argument(
        None, help="Backtest result file to load (JSON). Uses latest if omitted.",
    ),
    export_csv: Optional[str] = typer.Option(
        None, "--csv", help="Export trade log to CSV file",
    ),
) -> None:
    """Show the trade log from the last or specified backtest."""
    result = _load_latest_result()

    if result is None:
        console.print("[yellow]No backtest results found.[/yellow]")
        console.print(
            "Run a backtest first with: nse-optbt backtest run"
        )
        raise typer.Exit(code=0)

    from ..analysis.trade_log import TradeLog
    tlog = TradeLog(result)

    if export_csv:
        tlog.to_csv(export_csv)
        console.print(f"[green]Trade log exported to {export_csv}[/green]")
        return

    trades_df = tlog.to_dataframe()
    if trades_df.empty:
        console.print("[yellow]No trades in the backtest result.[/yellow]")
        return

    # Display as Rich table
    table = Table(
        title=f"Trade Log: {result.strategy_name} ({result.symbol})",
    )
    table.add_column("#", style="cyan", width=5)
    table.add_column("Entry", style="white")
    table.add_column("Exit", style="white")
    table.add_column("Reason", style="white")
    table.add_column("Legs", style="white", justify="center")
    table.add_column("P&L (INR)", style="white", justify="right")
    table.add_column("Margin", style="white", justify="right")
    table.add_column("Days", style="white", justify="center")
    table.add_column("W/L", style="white", justify="center")

    for _, row in trades_df.iterrows():
        pnl_val = row["pnl_inr"]
        pnl_style = "green" if pnl_val >= 0 else "red"
        wl = "[green]W[/green]" if row["is_winner"] else "[red]L[/red]"

        table.add_row(
            str(int(row["trade_id"])),
            str(row["entry_date"].date()) if hasattr(row["entry_date"], "date") else str(row["entry_date"]),
            str(row["exit_date"].date()) if hasattr(row["exit_date"], "date") else str(row["exit_date"]),
            row["exit_reason"],
            str(int(row["num_legs"])),
            f"[{pnl_style}]{pnl_val:,.2f}[/{pnl_style}]",
            f"{row['margin_used']:,.0f}",
            str(int(row["holding_days"])),
            wl,
        )

    console.print(table)
    console.print(f"\n  Total trades: {len(trades_df)}")
    console.print(f"  Total P&L: INR {trades_df['pnl_inr'].sum():,.2f}")

    # Monthly summary
    monthly = tlog.summary_by_month()
    if not monthly.empty:
        console.print("\n")
        monthly_table = Table(title="Monthly Summary")
        monthly_table.add_column("Month", style="cyan")
        monthly_table.add_column("Trades", style="white", justify="center")
        monthly_table.add_column("Win Rate", style="white", justify="center")
        monthly_table.add_column("P&L (INR)", style="white", justify="right")

        for _, row in monthly.iterrows():
            pnl_val = row["total_pnl"]
            pnl_style = "green" if pnl_val >= 0 else "red"
            monthly_table.add_row(
                str(row["year_month"]),
                str(int(row["num_trades"])),
                f"{row['win_rate']:.1f}%",
                f"[{pnl_style}]{pnl_val:,.2f}[/{pnl_style}]",
            )

        console.print(monthly_table)


@analyze_app.command("metrics")
def metrics() -> None:
    """Show performance metrics from the latest backtest."""
    result = _load_latest_result()

    if result is None:
        console.print("[yellow]No backtest results found.[/yellow]")
        console.print(
            "Run a backtest first with: nse-optbt backtest run"
        )
        raise typer.Exit(code=0)

    from ..analysis.metrics import PerformanceMetrics
    pm = PerformanceMetrics(result=result)

    # Print the text summary
    console.print(pm.summary_text())

    # Also show as a Rich table for terminal formatting
    m = pm.compute_all()
    table = Table(title="Performance Metrics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white", justify="right")

    for key, value in m.items():
        if isinstance(value, float):
            if "pct" in key or "rate" in key or "return" in key or key == "cagr":
                formatted = f"{value:.2f}%"
            elif "ratio" in key or "factor" in key:
                formatted = f"{value:.3f}"
            else:
                formatted = f"{value:,.2f}"
        elif isinstance(value, int):
            formatted = f"{value:,}"
        else:
            formatted = str(value)

        table.add_row(key.replace("_", " ").title(), formatted)

    console.print(table)


@analyze_app.command("chart")
def chart(
    chart_type: str = typer.Argument(
        "equity",
        help="Chart type: equity, payoff, greeks, iv, monthly, daily_pnl",
    ),
    output: Optional[str] = typer.Option(
        None, "--output", "-o",
        help="Output file path (e.g. chart.png). If omitted, saves to default location.",
    ),
) -> None:
    """Generate charts from the latest backtest results.

    Supported chart types: equity, monthly, daily_pnl, payoff, greeks, iv.
    """
    result = _load_latest_result()

    if chart_type in ("equity", "monthly", "daily_pnl") and result is None:
        console.print("[yellow]No backtest results found.[/yellow]")
        raise typer.Exit(code=0)

    # Determine output path
    if output is None:
        output_dir = Path("data") / "charts"
        output_dir.mkdir(parents=True, exist_ok=True)
        output = str(output_dir / f"{chart_type}.png")

    try:
        if chart_type == "equity":
            from ..viz.equity import plot_equity_curve
            fig = plot_equity_curve(result, show=False)
            fig.savefig(output, dpi=150, bbox_inches="tight")
            console.print(f"[green]Equity curve saved to {output}[/green]")

        elif chart_type == "monthly":
            from ..viz.equity import plot_monthly_returns
            fig = plot_monthly_returns(result, show=False)
            fig.savefig(output, dpi=150, bbox_inches="tight")
            console.print(f"[green]Monthly returns heatmap saved to {output}[/green]")

        elif chart_type == "daily_pnl":
            from ..viz.equity import plot_daily_pnl
            fig = plot_daily_pnl(result, show=False)
            fig.savefig(output, dpi=150, bbox_inches="tight")
            console.print(f"[green]Daily P&L chart saved to {output}[/green]")

        elif chart_type == "payoff":
            console.print("[yellow]Payoff chart requires strategy configuration.[/yellow]")
            console.print("Use the Python API: from nse_optbt.viz import plot_payoff_at_expiry")

        elif chart_type == "greeks":
            console.print("[yellow]Greeks chart requires strategy and pricing parameters.[/yellow]")
            console.print("Use the Python API: from nse_optbt.viz import plot_greeks_profile")

        elif chart_type == "iv":
            console.print("[yellow]IV chart requires option chain data.[/yellow]")
            console.print("Use the Python API: from nse_optbt.viz import plot_iv_smile")

        else:
            console.print(f"[red]Unknown chart type: {chart_type}[/red]")
            console.print("Available: equity, monthly, daily_pnl, payoff, greeks, iv")
            raise typer.Exit(code=1)

    except Exception as e:
        console.print(f"[red]Chart generation failed: {e}[/red]")
        logger.exception("Chart generation failed")
        raise typer.Exit(code=1)


@analyze_app.command("report")
def report(
    format: str = typer.Option(
        "text", "--format", "-f",
        help="Report format: text or html",
    ),
    output: Optional[str] = typer.Option(
        None, "--output", "-o",
        help="Output file path. If omitted, prints to console (text) or saves to default location (html).",
    ),
) -> None:
    """Generate a full backtest report."""
    result = _load_latest_result()

    if result is None:
        console.print("[yellow]No backtest results found.[/yellow]")
        raise typer.Exit(code=0)

    from ..analysis.report import ReportGenerator
    gen = ReportGenerator(result)

    if format == "text":
        text = gen.text_report()
        if output:
            Path(output).write_text(text, encoding="utf-8")
            console.print(f"[green]Text report saved to {output}[/green]")
        else:
            console.print(text)

    elif format == "html":
        if output is None:
            output_dir = Path("data") / "reports"
            output_dir.mkdir(parents=True, exist_ok=True)
            output = str(output_dir / "report.html")
        gen.html_report(output)
        console.print(f"[green]HTML report saved to {output}[/green]")

    else:
        console.print(f"[red]Unknown format: {format}. Use 'text' or 'html'.[/red]")
        raise typer.Exit(code=1)
