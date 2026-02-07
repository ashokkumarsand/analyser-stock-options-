"""Equity curve and P&L visualizations.

Plots equity curves with drawdown shading, monthly return heatmaps,
and daily P&L bar charts from :class:`BacktestResult` data.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from ..engine.results import BacktestResult


def plot_equity_curve(
    result: BacktestResult,
    ax: plt.Axes | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot the equity curve with a drawdown panel underneath.

    The top panel shows the equity line and the running high-water
    mark.  The bottom panel shades the drawdown from peak.

    Parameters
    ----------
    result:
        The :class:`BacktestResult` containing the daily equity data.
    ax:
        Optional axes.  If provided, only the equity curve is drawn
        (no separate drawdown panel).
    show:
        Whether to call ``plt.show()``.

    Returns
    -------
    plt.Figure
        The matplotlib Figure.
    """
    eq_df = result.to_equity_df()
    if eq_df.empty:
        fig, ax_single = plt.subplots(figsize=(10, 5))
        ax_single.text(0.5, 0.5, "No equity data", ha="center", va="center",
                       fontsize=14, transform=ax_single.transAxes)
        return fig

    eq_df["date"] = pd.to_datetime(eq_df["date"])
    dates = eq_df["date"]
    equity = eq_df["equity"].values

    # Compute drawdown
    running_max = np.maximum.accumulate(equity)
    drawdown = equity - running_max
    dd_pct = np.where(running_max != 0, drawdown / running_max * 100.0, 0.0)

    if ax is not None:
        # Single axes mode -- just equity curve
        ax.plot(dates, equity, linewidth=1.2, color="navy", label="Equity")
        ax.plot(dates, running_max, linewidth=0.8, color="gray", linestyle="--",
                alpha=0.6, label="High Water Mark")
        ax.set_ylabel("Equity (INR)")
        ax.set_title(
            f"Equity Curve: {result.strategy_name} ({result.symbol})",
            fontweight="bold",
        )
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        fig = ax.get_figure()
        fig.autofmt_xdate()
        return fig

    # Two-panel figure
    fig, (ax_eq, ax_dd) = plt.subplots(
        2, 1, figsize=(12, 7), height_ratios=[3, 1], sharex=True,
    )

    # --- Top: Equity ---
    ax_eq.plot(dates, equity, linewidth=1.2, color="navy", label="Equity")
    ax_eq.plot(dates, running_max, linewidth=0.8, color="gray", linestyle="--",
               alpha=0.6, label="High Water Mark")
    ax_eq.fill_between(dates, equity, running_max, color="red", alpha=0.1)
    ax_eq.set_ylabel("Equity (INR)", fontsize=11)
    ax_eq.set_title(
        f"Equity Curve: {result.strategy_name} ({result.symbol})",
        fontsize=13, fontweight="bold",
    )
    ax_eq.legend(loc="upper left", fontsize=8)
    ax_eq.grid(True, alpha=0.3)

    # Initial capital reference
    ax_eq.axhline(
        y=result.initial_capital, color="orange", linewidth=0.7,
        linestyle=":", alpha=0.7, label=f"Initial Capital ({result.initial_capital:,.0f})",
    )

    # --- Bottom: Drawdown ---
    ax_dd.fill_between(dates, dd_pct, 0, color="red", alpha=0.4)
    ax_dd.plot(dates, dd_pct, linewidth=0.8, color="darkred")
    ax_dd.set_ylabel("Drawdown (%)", fontsize=11)
    ax_dd.set_xlabel("Date", fontsize=11)
    ax_dd.grid(True, alpha=0.3)
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_dd.xaxis.set_major_locator(mdates.AutoDateLocator())

    fig.autofmt_xdate()
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def plot_monthly_returns(
    result: BacktestResult,
    ax: plt.Axes | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot a monthly returns heatmap.

    Rows represent years, columns represent months (Jan-Dec), and
    each cell is colored by the P&L for that month.

    Parameters
    ----------
    result:
        The :class:`BacktestResult`.
    ax:
        Optional matplotlib Axes.
    show:
        Whether to call ``plt.show()``.

    Returns
    -------
    plt.Figure
        The matplotlib Figure.
    """
    eq_df = result.to_equity_df()
    if eq_df.empty:
        fig, ax_single = plt.subplots(figsize=(10, 5))
        ax_single.text(0.5, 0.5, "No equity data", ha="center", va="center",
                       fontsize=14, transform=ax_single.transAxes)
        return fig

    eq_df["date"] = pd.to_datetime(eq_df["date"])

    # Compute monthly returns from daily P&L
    eq_df["year"] = eq_df["date"].dt.year
    eq_df["month"] = eq_df["date"].dt.month

    monthly_pnl = eq_df.groupby(["year", "month"])["daily_pnl"].sum().reset_index()
    pivot = monthly_pnl.pivot(index="year", columns="month", values="daily_pnl")

    # Ensure all 12 months are present
    for m in range(1, 13):
        if m not in pivot.columns:
            pivot[m] = np.nan
    pivot = pivot[sorted(pivot.columns)]

    month_labels = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]

    if ax is None:
        fig_height = max(3, len(pivot) * 0.6 + 1)
        fig, ax = plt.subplots(figsize=(12, fig_height))
    else:
        fig = ax.get_figure()

    # Determine symmetric color range
    max_abs = max(abs(pivot.min().min()), abs(pivot.max().max()), 1.0)
    if np.isnan(max_abs):
        max_abs = 1.0

    im = ax.imshow(
        pivot.values,
        cmap="RdYlGn",
        aspect="auto",
        vmin=-max_abs,
        vmax=max_abs,
    )

    # Labels
    ax.set_xticks(range(12))
    ax.set_xticklabels(month_labels, fontsize=9)
    ax.set_yticks(range(len(pivot)))
    ax.set_yticklabels(pivot.index, fontsize=9)

    # Annotate cells with values
    for i in range(len(pivot)):
        for j in range(12):
            val = pivot.iloc[i, j]
            if not np.isnan(val):
                text_color = "white" if abs(val) > max_abs * 0.6 else "black"
                ax.text(
                    j, i, f"{val:,.0f}",
                    ha="center", va="center",
                    fontsize=8, color=text_color,
                )

    ax.set_title(
        f"Monthly P&L Heatmap: {result.strategy_name}",
        fontsize=13, fontweight="bold",
    )
    fig.colorbar(im, ax=ax, label="P&L (INR)", shrink=0.8)
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def plot_daily_pnl(
    result: BacktestResult,
    ax: plt.Axes | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot a daily P&L bar chart.

    Green bars for positive P&L, red bars for negative.

    Parameters
    ----------
    result:
        The :class:`BacktestResult`.
    ax:
        Optional matplotlib Axes.
    show:
        Whether to call ``plt.show()``.

    Returns
    -------
    plt.Figure
        The matplotlib Figure.
    """
    eq_df = result.to_equity_df()
    if eq_df.empty:
        fig, ax_single = plt.subplots(figsize=(10, 5))
        ax_single.text(0.5, 0.5, "No equity data", ha="center", va="center",
                       fontsize=14, transform=ax_single.transAxes)
        return fig

    eq_df["date"] = pd.to_datetime(eq_df["date"])
    dates = eq_df["date"]
    pnl = eq_df["daily_pnl"].values

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 5))
    else:
        fig = ax.get_figure()

    colors = np.where(pnl >= 0, "green", "red")
    ax.bar(dates, pnl, color=colors, alpha=0.7, width=1.0)
    ax.axhline(y=0, color="gray", linewidth=0.8, linestyle="-")

    # Add moving average of daily P&L
    if len(pnl) >= 20:
        window = min(20, len(pnl))
        ma = pd.Series(pnl).rolling(window=window, min_periods=1).mean().values
        ax.plot(dates, ma, color="navy", linewidth=1.2, alpha=0.8,
                label=f"{window}-day MA")
        ax.legend(fontsize=8)

    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Daily P&L (INR)", fontsize=11)
    ax.set_title(
        f"Daily P&L: {result.strategy_name} ({result.symbol})",
        fontsize=13, fontweight="bold",
    )
    ax.grid(True, alpha=0.3, axis="y")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate()
    fig.tight_layout()

    if show:
        plt.show()

    return fig
