"""Report generation from backtest results.

Provides :class:`ReportGenerator` for producing text-based and HTML
reports from a :class:`BacktestResult`.
"""

from __future__ import annotations

import html as html_module
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..engine.results import BacktestResult
from .metrics import PerformanceMetrics
from .trade_log import TradeLog


class ReportGenerator:
    """Generate text and HTML reports from backtest results.

    Parameters
    ----------
    result:
        The :class:`BacktestResult` to report on.
    risk_free_rate:
        Annualized risk-free rate for metric calculations.
    """

    def __init__(
        self,
        result: BacktestResult,
        risk_free_rate: float = 0.065,
    ) -> None:
        self._result = result
        self._perf = PerformanceMetrics(result=result, risk_free_rate=risk_free_rate)
        self._trade_log = TradeLog(result=result)

    # ------------------------------------------------------------------
    # Text report
    # ------------------------------------------------------------------

    def text_report(self) -> str:
        """Generate a rich-formatted text report.

        Combines the performance summary, monthly breakdown,
        exit-reason breakdown, and individual trade list.

        Returns
        -------
        str
            The complete text report.
        """
        sections: list[str] = []
        sep = "=" * 70

        # Header
        sections.append(sep)
        sections.append("  NSE OPTIONS BACKTEST REPORT")
        sections.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        sections.append(sep)
        sections.append("")

        # Performance summary
        sections.append(self._perf.summary_text())
        sections.append("")

        # Monthly summary
        sections.append("-" * 55)
        sections.append("  MONTHLY P&L SUMMARY")
        sections.append("-" * 55)
        monthly = self._trade_log.summary_by_month()
        if not monthly.empty:
            sections.append(
                monthly.to_string(index=False, float_format=lambda x: f"{x:,.2f}")
            )
        else:
            sections.append("  No trades to summarize.")
        sections.append("")

        # Exit reason summary
        sections.append("-" * 55)
        sections.append("  EXIT REASON SUMMARY")
        sections.append("-" * 55)
        exit_summary = self._trade_log.summary_by_exit_reason()
        if not exit_summary.empty:
            sections.append(
                exit_summary.to_string(index=False, float_format=lambda x: f"{x:,.2f}")
            )
        else:
            sections.append("  No trades to summarize.")
        sections.append("")

        # Trade list (first 50)
        sections.append("-" * 55)
        sections.append("  TRADE LOG (first 50 trades)")
        sections.append("-" * 55)
        trades_df = self._trade_log.to_dataframe()
        if not trades_df.empty:
            display_cols = [
                "trade_id", "entry_date", "exit_date", "exit_reason",
                "pnl_inr", "holding_days", "is_winner",
            ]
            available_cols = [c for c in display_cols if c in trades_df.columns]
            sections.append(
                trades_df[available_cols]
                .head(50)
                .to_string(index=False, float_format=lambda x: f"{x:,.2f}")
            )
        else:
            sections.append("  No trades recorded.")
        sections.append("")

        sections.append(sep)
        sections.append("  END OF REPORT")
        sections.append(sep)

        return "\n".join(sections)

    # ------------------------------------------------------------------
    # HTML report
    # ------------------------------------------------------------------

    def html_report(self, output_path: str) -> None:
        """Generate a self-contained HTML report and write it to disk.

        The report includes performance metrics, monthly summaries,
        and a trade log table, styled with inline CSS.

        Parameters
        ----------
        output_path:
            File path for the output HTML file.
        """
        m = self._perf.compute_all()
        monthly = self._trade_log.summary_by_month()
        trades_df = self._trade_log.to_dataframe()
        exit_summary = self._trade_log.summary_by_exit_reason()

        result = self._result
        title = f"Backtest Report: {result.strategy_name} - {result.symbol}"

        html_parts: list[str] = []

        # Head
        html_parts.append("<!DOCTYPE html>")
        html_parts.append("<html lang='en'>")
        html_parts.append("<head>")
        html_parts.append(f"  <title>{html_module.escape(title)}</title>")
        html_parts.append("  <meta charset='UTF-8'>")
        html_parts.append("  <style>")
        html_parts.append(self._css())
        html_parts.append("  </style>")
        html_parts.append("</head>")
        html_parts.append("<body>")

        # Title section
        html_parts.append(f"<h1>{html_module.escape(title)}</h1>")
        html_parts.append(
            f"<p class='subtitle'>{result.from_date} to {result.to_date} | "
            f"Initial Capital: INR {result.initial_capital:,.0f} | "
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>"
        )

        # Key metrics cards
        html_parts.append("<div class='cards'>")
        cards = [
            ("Total P&L", f"INR {m['total_pnl']:,.2f}", "positive" if m["total_pnl"] >= 0 else "negative"),
            ("CAGR", f"{m['cagr']:.2f}%", "positive" if m["cagr"] >= 0 else "negative"),
            ("Sharpe", f"{m['sharpe_ratio']:.3f}", "positive" if m["sharpe_ratio"] >= 1 else "neutral"),
            ("Max DD", f"{m['max_drawdown_pct']:.2f}%", "negative"),
            ("Win Rate", f"{m['win_rate']:.1f}%", "positive" if m["win_rate"] >= 50 else "neutral"),
            ("Profit Factor", f"{m['profit_factor']:.2f}", "positive" if m["profit_factor"] >= 1.5 else "neutral"),
            ("Trades", f"{m['num_trades']}", "neutral"),
            ("Expectancy", f"INR {m['expectancy']:,.2f}", "positive" if m["expectancy"] >= 0 else "negative"),
        ]
        for label, value, css_class in cards:
            html_parts.append(
                f"  <div class='card {css_class}'>"
                f"<div class='card-label'>{label}</div>"
                f"<div class='card-value'>{value}</div></div>"
            )
        html_parts.append("</div>")

        # Full metrics table
        html_parts.append("<h2>Performance Metrics</h2>")
        html_parts.append("<table class='metrics'>")
        html_parts.append("  <tr><th>Metric</th><th>Value</th></tr>")
        for key, value in m.items():
            formatted = self._format_metric(key, value)
            html_parts.append(
                f"  <tr><td>{key.replace('_', ' ').title()}</td>"
                f"<td>{formatted}</td></tr>"
            )
        html_parts.append("</table>")

        # Monthly summary
        html_parts.append("<h2>Monthly P&L Summary</h2>")
        if not monthly.empty:
            html_parts.append(self._df_to_html_table(monthly))
        else:
            html_parts.append("<p>No trades to summarize.</p>")

        # Exit reason summary
        html_parts.append("<h2>Exit Reason Summary</h2>")
        if not exit_summary.empty:
            html_parts.append(self._df_to_html_table(exit_summary))
        else:
            html_parts.append("<p>No trades to summarize.</p>")

        # Trade log
        html_parts.append("<h2>Trade Log</h2>")
        if not trades_df.empty:
            display_cols = [
                "trade_id", "entry_date", "exit_date", "exit_reason",
                "pnl_inr", "margin_used", "holding_days", "is_winner",
            ]
            available_cols = [c for c in display_cols if c in trades_df.columns]
            html_parts.append(self._df_to_html_table(trades_df[available_cols]))
        else:
            html_parts.append("<p>No trades recorded.</p>")

        # Footer
        html_parts.append(
            "<footer><p>Generated by nse-optbt</p></footer>"
        )
        html_parts.append("</body>")
        html_parts.append("</html>")

        content = "\n".join(html_parts)
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(content, encoding="utf-8")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_metric(key: str, value) -> str:
        """Format a metric value for display."""
        if isinstance(value, float):
            if "pct" in key or "rate" in key or "return" in key or key == "cagr":
                return f"{value:.2f}%"
            elif "ratio" in key or "factor" in key:
                return f"{value:.3f}"
            elif "pnl" in key or "winner" in key or "loser" in key or "expectancy" in key or "margin" in key or "drawdown" == key:
                return f"INR {value:,.2f}"
            else:
                return f"{value:.2f}"
        elif isinstance(value, int):
            return f"{value:,}"
        return str(value)

    @staticmethod
    def _df_to_html_table(df: pd.DataFrame) -> str:
        """Convert a DataFrame to a styled HTML table string."""
        lines: list[str] = []
        lines.append("<table class='data'>")

        # Header
        lines.append("  <tr>")
        for col in df.columns:
            header = str(col).replace("_", " ").title()
            lines.append(f"    <th>{html_module.escape(header)}</th>")
        lines.append("  </tr>")

        # Rows
        for _, row in df.iterrows():
            lines.append("  <tr>")
            for col in df.columns:
                val = row[col]
                if isinstance(val, float):
                    cell = f"{val:,.2f}"
                elif isinstance(val, bool):
                    cell = "Yes" if val else "No"
                else:
                    cell = str(val)
                lines.append(f"    <td>{html_module.escape(cell)}</td>")
            lines.append("  </tr>")

        lines.append("</table>")
        return "\n".join(lines)

    @staticmethod
    def _css() -> str:
        """Return inline CSS for the HTML report."""
        return """
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 1200px; margin: 0 auto; padding: 20px;
            background: #f5f5f5; color: #333;
        }
        h1 { margin-bottom: 5px; color: #1a1a2e; }
        h2 { margin: 30px 0 10px; color: #16213e; border-bottom: 2px solid #0f3460; padding-bottom: 5px; }
        .subtitle { color: #666; margin-bottom: 20px; }
        .cards {
            display: flex; flex-wrap: wrap; gap: 12px; margin: 20px 0;
        }
        .card {
            background: white; border-radius: 8px; padding: 15px 20px;
            min-width: 140px; flex: 1; box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            border-left: 4px solid #999;
        }
        .card.positive { border-left-color: #27ae60; }
        .card.negative { border-left-color: #e74c3c; }
        .card.neutral { border-left-color: #3498db; }
        .card-label { font-size: 12px; color: #888; text-transform: uppercase; }
        .card-value { font-size: 20px; font-weight: bold; margin-top: 5px; }
        table { border-collapse: collapse; width: 100%; margin: 10px 0; background: white; }
        table.metrics { max-width: 500px; }
        th { background: #16213e; color: white; padding: 10px 12px; text-align: left; font-size: 13px; }
        td { padding: 8px 12px; border-bottom: 1px solid #eee; font-size: 13px; }
        tr:hover { background: #f0f7ff; }
        footer { margin-top: 40px; padding: 20px 0; border-top: 1px solid #ddd; color: #999; font-size: 12px; }
        """
