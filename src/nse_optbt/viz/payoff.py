"""Payoff diagram visualizations for multi-leg option strategies.

Plots the net payoff at expiry and before expiry (with time-decay
effects via Black-Scholes pricing).  All functions return the
:class:`matplotlib.figure.Figure` object for further customization
or saving.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ..pricing.black_scholes import bs_price


def plot_payoff_at_expiry(
    legs: list[dict],
    spot: float,
    lot_size: int = 1,
    price_range_pct: float = 0.10,
    ax: plt.Axes | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot the payoff diagram at expiry for a multi-leg option strategy.

    Parameters
    ----------
    legs:
        List of dicts, each with keys:
        - ``option_type``: ``"CE"`` or ``"PE"``
        - ``direction``: ``"BUY"`` or ``"SELL"``
        - ``strike``: float
        - ``premium``: float (per-unit premium paid/received)
        - ``lots``: int (number of lots)
    spot:
        Current spot/underlying price (used to center the price range).
    lot_size:
        Number of units per lot.
    price_range_pct:
        Fraction of spot to extend the price range in each direction.
        Default 0.10 means +/-10% around spot.
    ax:
        Optional matplotlib Axes to plot on.  If None, a new figure
        is created.
    show:
        Whether to call ``plt.show()`` (no-op with Agg backend but
        retained for API consistency).

    Returns
    -------
    plt.Figure
        The matplotlib Figure containing the payoff diagram.
    """
    # Generate price range
    low = spot * (1 - price_range_pct)
    high = spot * (1 + price_range_pct)
    prices = np.linspace(low, high, 500)

    # Compute payoff for each leg
    total_payoff = np.zeros_like(prices)
    leg_payoffs: list[tuple[str, np.ndarray]] = []

    for leg in legs:
        otype = leg["option_type"].upper()
        direction = leg["direction"].upper()
        strike = leg["strike"]
        premium = leg["premium"]
        lots = leg.get("lots", 1)
        sign = 1.0 if direction == "BUY" else -1.0
        quantity = lots * lot_size

        if otype in ("CE", "C", "CALL"):
            intrinsic = np.maximum(prices - strike, 0.0)
        else:
            intrinsic = np.maximum(strike - prices, 0.0)

        payoff = sign * (intrinsic - premium) * quantity
        total_payoff += payoff

        label = f"{'+'  if sign > 0 else '-'}{otype} {strike:.0f}"
        leg_payoffs.append((label, payoff))

    # Create figure
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    else:
        fig = ax.get_figure()

    # Plot individual legs (lighter, dashed)
    for label, payoff in leg_payoffs:
        ax.plot(prices, payoff, linestyle="--", linewidth=0.8, alpha=0.5, label=label)

    # Plot total payoff (bold)
    ax.plot(prices, total_payoff, linewidth=2.0, color="navy", label="Total Payoff")

    # Zero line
    ax.axhline(y=0, color="gray", linewidth=0.8, linestyle="-")

    # Spot price marker
    ax.axvline(x=spot, color="orange", linewidth=0.8, linestyle=":", label=f"Spot ({spot:.0f})")

    # Mark breakeven points (where total_payoff crosses zero)
    sign_changes = np.where(np.diff(np.sign(total_payoff)))[0]
    for idx in sign_changes:
        # Linear interpolation for more precise breakeven
        x1, x2 = prices[idx], prices[idx + 1]
        y1, y2 = total_payoff[idx], total_payoff[idx + 1]
        if y2 - y1 != 0:
            breakeven = x1 - y1 * (x2 - x1) / (y2 - y1)
            ax.axvline(
                x=breakeven, color="red", linewidth=0.7, linestyle="--", alpha=0.7,
            )
            ax.annotate(
                f"BE: {breakeven:.0f}",
                xy=(breakeven, 0),
                xytext=(breakeven, total_payoff.max() * 0.1),
                fontsize=8,
                color="red",
                ha="center",
            )

    # Fill profit/loss regions
    ax.fill_between(prices, total_payoff, 0, where=(total_payoff >= 0),
                     color="green", alpha=0.1)
    ax.fill_between(prices, total_payoff, 0, where=(total_payoff < 0),
                     color="red", alpha=0.1)

    ax.set_xlabel("Underlying Price at Expiry", fontsize=11)
    ax.set_ylabel(f"Payoff (INR, lot_size={lot_size})", fontsize=11)
    ax.set_title("Payoff at Expiry", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def plot_payoff_with_greeks(
    legs: list[dict],
    spot: float,
    T: float,
    r: float,
    sigma: float,
    lot_size: int = 1,
    price_range_pct: float = 0.10,
    time_steps: list[float] | None = None,
    ax: plt.Axes | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot payoff before expiry using Black-Scholes pricing.

    Shows how the payoff profile changes as time passes (time decay).

    Parameters
    ----------
    legs:
        Same format as :func:`plot_payoff_at_expiry`.
    spot:
        Current spot price.
    T:
        Time to expiry in years for the current position.
    r:
        Risk-free rate (annualized).
    sigma:
        Implied volatility (annualized).
    lot_size:
        Number of units per lot.
    price_range_pct:
        Fraction of spot for the price range.
    time_steps:
        List of T values (in years) at which to plot the payoff.
        If None, automatically generates steps from T down to 0.
    ax:
        Optional matplotlib Axes.
    show:
        Whether to call ``plt.show()``.

    Returns
    -------
    plt.Figure
        The matplotlib Figure.
    """
    low = spot * (1 - price_range_pct)
    high = spot * (1 + price_range_pct)
    prices = np.linspace(low, high, 500)

    if time_steps is None:
        if T > 0:
            time_steps = [T, T * 0.66, T * 0.33, T * 0.10, 0.0]
        else:
            time_steps = [0.0]

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    else:
        fig = ax.get_figure()

    # Color gradient from blue (far from expiry) to red (at expiry)
    n_steps = len(time_steps)
    colors = plt.cm.coolwarm(np.linspace(0, 1, n_steps))

    for i, t_val in enumerate(time_steps):
        total_payoff = np.zeros_like(prices)

        for leg in legs:
            otype = leg["option_type"].upper()
            direction = leg["direction"].upper()
            strike = leg["strike"]
            premium = leg["premium"]
            lots = leg.get("lots", 1)
            sign = 1.0 if direction == "BUY" else -1.0
            quantity = lots * lot_size

            if t_val <= 0:
                # At expiry: use intrinsic value
                if otype in ("CE", "C", "CALL"):
                    value = np.maximum(prices - strike, 0.0)
                else:
                    value = np.maximum(strike - prices, 0.0)
            else:
                # Before expiry: use BS pricing
                value = bs_price(
                    S=prices, K=strike, T=t_val, r=r, sigma=sigma,
                    option_type=otype,
                )

            payoff = sign * (value - premium) * quantity
            total_payoff += payoff

        dte_days = max(int(t_val * 365), 0)
        label = f"{dte_days} DTE" if t_val > 0 else "At Expiry"
        ax.plot(prices, total_payoff, linewidth=1.5, color=colors[i], label=label)

    # Zero line and spot marker
    ax.axhline(y=0, color="gray", linewidth=0.8, linestyle="-")
    ax.axvline(x=spot, color="orange", linewidth=0.8, linestyle=":", label=f"Spot ({spot:.0f})")

    ax.set_xlabel("Underlying Price", fontsize=11)
    ax.set_ylabel(f"Payoff (INR, lot_size={lot_size})", fontsize=11)
    ax.set_title("Payoff with Time Decay (BS Model)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if show:
        plt.show()

    return fig
