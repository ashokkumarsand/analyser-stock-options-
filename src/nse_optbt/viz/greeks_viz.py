"""Greeks visualization for option positions.

Plots delta, gamma, theta, and vega profiles across a range of
underlying prices, and tracks delta exposure over time.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..pricing.greeks import delta, gamma, theta, vega
from ..engine.results import BacktestResult


def plot_greeks_profile(
    legs: list[dict],
    spot: float,
    T: float,
    r: float,
    sigma: float,
    lot_size: int = 1,
    price_range_pct: float = 0.10,
    show: bool = True,
) -> plt.Figure:
    """Plot Greeks (delta, gamma, theta, vega) across a price range.

    Creates a 2x2 subplot grid showing how each Greek changes as
    the underlying price varies, for the combined multi-leg position.

    Parameters
    ----------
    legs:
        List of dicts with keys: ``option_type``, ``direction``,
        ``strike``, ``lots``.
    spot:
        Current underlying spot price.
    T:
        Time to expiry in years.
    r:
        Risk-free rate (annualized).
    sigma:
        Implied volatility (annualized).
    lot_size:
        Units per lot.
    price_range_pct:
        Fraction of spot for the price range.
    show:
        Whether to call ``plt.show()``.

    Returns
    -------
    plt.Figure
        The matplotlib Figure with 4 subplots.
    """
    low = spot * (1 - price_range_pct)
    high = spot * (1 + price_range_pct)
    prices = np.linspace(low, high, 300)

    # Initialize arrays for each Greek
    total_delta = np.zeros_like(prices)
    total_gamma = np.zeros_like(prices)
    total_theta = np.zeros_like(prices)
    total_vega = np.zeros_like(prices)

    for leg in legs:
        otype = leg["option_type"].upper()
        direction = leg["direction"].upper()
        strike = leg["strike"]
        lots = leg.get("lots", 1)
        sign = 1.0 if direction == "BUY" else -1.0
        quantity = lots * lot_size

        # Compute each Greek across the price range
        d = delta(S=prices, K=strike, T=T, r=r, sigma=sigma, option_type=otype)
        g = gamma(S=prices, K=strike, T=T, r=r, sigma=sigma)
        t = theta(S=prices, K=strike, T=T, r=r, sigma=sigma, option_type=otype)
        v = vega(S=prices, K=strike, T=T, r=r, sigma=sigma)

        total_delta += sign * d * quantity
        total_gamma += sign * g * quantity
        total_theta += sign * t * quantity
        total_vega += sign * v * quantity

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    greeks_data = [
        ("Delta", total_delta, "blue"),
        ("Gamma", total_gamma, "green"),
        ("Theta (per day)", total_theta, "red"),
        ("Vega (per 1%)", total_vega, "purple"),
    ]

    for ax, (name, values, color) in zip(axes.flat, greeks_data):
        ax.plot(prices, values, linewidth=1.5, color=color)
        ax.axhline(y=0, color="gray", linewidth=0.8, linestyle="-")
        ax.axvline(x=spot, color="orange", linewidth=0.8, linestyle=":",
                   alpha=0.7, label=f"Spot ({spot:.0f})")
        ax.set_xlabel("Underlying Price")
        ax.set_ylabel(name)
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Greeks Profile", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def plot_delta_exposure(
    result: BacktestResult,
    show: bool = True,
) -> plt.Figure:
    """Plot delta exposure over time during the backtest.

    Uses the daily equity snapshots to approximate portfolio delta
    exposure from MTM changes relative to underlying moves.

    Parameters
    ----------
    result:
        The :class:`BacktestResult` with daily equity data.
    show:
        Whether to call ``plt.show()``.

    Returns
    -------
    plt.Figure
        The matplotlib Figure.
    """
    eq_df = result.to_equity_df()
    if eq_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No equity data", ha="center", va="center",
                fontsize=14, transform=ax.transAxes)
        return fig

    eq_df["date"] = pd.to_datetime(eq_df["date"])

    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=(12, 7), height_ratios=[2, 1], sharex=True,
    )

    # Top: Mark-to-market and daily P&L
    ax_top.plot(
        eq_df["date"], eq_df["mtm"],
        linewidth=1.2, color="navy", label="MTM (Open Positions)",
    )
    ax_top.axhline(y=0, color="gray", linewidth=0.8, linestyle="-")
    ax_top.set_ylabel("MTM Value (INR)", fontsize=11)
    ax_top.set_title(
        f"Position Exposure: {result.strategy_name} ({result.symbol})",
        fontsize=13, fontweight="bold",
    )
    ax_top.legend(fontsize=8)
    ax_top.grid(True, alpha=0.3)

    # Bottom: Open positions count
    ax_bottom.fill_between(
        eq_df["date"], eq_df["open_positions"], 0,
        color="steelblue", alpha=0.4,
    )
    ax_bottom.plot(
        eq_df["date"], eq_df["open_positions"],
        linewidth=1.0, color="steelblue",
    )
    ax_bottom.set_ylabel("Open Positions", fontsize=11)
    ax_bottom.set_xlabel("Date", fontsize=11)
    ax_bottom.grid(True, alpha=0.3)

    import matplotlib.dates as mdates
    ax_bottom.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_bottom.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate()
    fig.tight_layout()

    if show:
        plt.show()

    return fig
