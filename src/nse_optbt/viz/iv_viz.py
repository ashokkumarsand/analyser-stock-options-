"""Implied Volatility (IV) visualizations.

Plots IV smiles, term structures, 3D IV surfaces, and IV percentile
rank charts from option chain data.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


def plot_iv_smile(
    chain_df: pd.DataFrame,
    expiry_date,
    show: bool = True,
) -> plt.Figure:
    """Plot the IV smile for a given expiry date.

    Shows how implied volatility varies across strike prices for
    both calls and puts.

    Parameters
    ----------
    chain_df:
        DataFrame with columns: ``strike``, ``option_type`` (CE/PE),
        ``iv``, ``expiry_date``, and optionally ``underlying_close``.
    expiry_date:
        The expiry date to filter on.
    show:
        Whether to call ``plt.show()``.

    Returns
    -------
    plt.Figure
        The matplotlib Figure.
    """
    df = chain_df.copy()
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date

    if isinstance(expiry_date, str):
        expiry_date = pd.to_datetime(expiry_date).date()
    elif hasattr(expiry_date, "date"):
        expiry_date = expiry_date.date()

    df = df[df["expiry_date"] == expiry_date].copy()

    # Filter out rows with missing IV
    df = df[df["iv"].notna() & (df["iv"] > 0)]

    if df.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, f"No IV data for expiry {expiry_date}",
                ha="center", va="center", fontsize=14, transform=ax.transAxes)
        return fig

    fig, ax = plt.subplots(figsize=(12, 6))

    # Calls
    calls = df[df["option_type"] == "CE"].sort_values("strike")
    if not calls.empty:
        ax.plot(
            calls["strike"], calls["iv"] * 100,
            marker="o", markersize=4, linewidth=1.2,
            color="blue", label="Call IV", alpha=0.8,
        )

    # Puts
    puts = df[df["option_type"] == "PE"].sort_values("strike")
    if not puts.empty:
        ax.plot(
            puts["strike"], puts["iv"] * 100,
            marker="s", markersize=4, linewidth=1.2,
            color="red", label="Put IV", alpha=0.8,
        )

    # Mark ATM (nearest to underlying close if available)
    if "underlying_close" in df.columns and not df["underlying_close"].isna().all():
        spot = df["underlying_close"].iloc[0]
        ax.axvline(
            x=spot, color="orange", linewidth=0.8, linestyle=":",
            label=f"Spot ({spot:.0f})",
        )

    ax.set_xlabel("Strike Price", fontsize=11)
    ax.set_ylabel("Implied Volatility (%)", fontsize=11)
    ax.set_title(
        f"IV Smile - Expiry: {expiry_date}",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def plot_iv_term_structure(
    chain_df: pd.DataFrame,
    spot: float,
    show: bool = True,
) -> plt.Figure:
    """Plot the IV term structure across expiries for ATM options.

    Selects the strike nearest to spot for each expiry and plots
    IV against days-to-expiry.

    Parameters
    ----------
    chain_df:
        DataFrame with columns: ``date``, ``strike``, ``option_type``,
        ``iv``, ``expiry_date``.
    spot:
        Current spot price used to identify ATM strikes.
    show:
        Whether to call ``plt.show()``.

    Returns
    -------
    plt.Figure
        The matplotlib Figure.
    """
    df = chain_df.copy()
    df["expiry_date"] = pd.to_datetime(df["expiry_date"])
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["iv"].notna() & (df["iv"] > 0)]

    if df.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No IV data available",
                ha="center", va="center", fontsize=14, transform=ax.transAxes)
        return fig

    # Use the latest date in the dataset
    latest_date = df["date"].max()
    df = df[df["date"] == latest_date].copy()

    # Find ATM strike (nearest to spot) for each expiry
    df["dist_from_atm"] = abs(df["strike"] - spot)

    atm_records: list[dict] = []
    for expiry, group in df.groupby("expiry_date"):
        dte = (expiry - latest_date).days
        if dte <= 0:
            continue

        for otype in ["CE", "PE"]:
            otype_group = group[group["option_type"] == otype]
            if otype_group.empty:
                continue
            nearest = otype_group.loc[otype_group["dist_from_atm"].idxmin()]
            atm_records.append({
                "expiry_date": expiry,
                "dte": dte,
                "option_type": otype,
                "iv": nearest["iv"],
                "strike": nearest["strike"],
            })

    atm_df = pd.DataFrame(atm_records)

    if atm_df.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No ATM IV data found",
                ha="center", va="center", fontsize=14, transform=ax.transAxes)
        return fig

    fig, ax = plt.subplots(figsize=(10, 6))

    for otype, color, marker in [("CE", "blue", "o"), ("PE", "red", "s")]:
        subset = atm_df[atm_df["option_type"] == otype].sort_values("dte")
        if not subset.empty:
            ax.plot(
                subset["dte"], subset["iv"] * 100,
                marker=marker, markersize=6, linewidth=1.5,
                color=color, label=f"{otype} ATM IV", alpha=0.8,
            )

    ax.set_xlabel("Days to Expiry (DTE)", fontsize=11)
    ax.set_ylabel("Implied Volatility (%)", fontsize=11)
    ax.set_title(
        f"IV Term Structure (ATM, as of {latest_date.date()})",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def plot_iv_surface(
    chain_df: pd.DataFrame,
    show: bool = True,
) -> plt.Figure:
    """Plot a 3D IV surface (strike x DTE x IV).

    Parameters
    ----------
    chain_df:
        DataFrame with columns: ``date``, ``strike``, ``option_type``,
        ``iv``, ``expiry_date``.
    show:
        Whether to call ``plt.show()``.

    Returns
    -------
    plt.Figure
        The matplotlib Figure with a 3D surface plot.
    """
    df = chain_df.copy()
    df["expiry_date"] = pd.to_datetime(df["expiry_date"])
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["iv"].notna() & (df["iv"] > 0)]

    if df.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No IV data for surface",
                ha="center", va="center", fontsize=14, transform=ax.transAxes)
        return fig

    # Use calls only for cleaner surface
    df = df[df["option_type"] == "CE"]
    latest_date = df["date"].max()
    df = df[df["date"] == latest_date].copy()

    df["dte"] = (df["expiry_date"] - latest_date).dt.days
    df = df[df["dte"] > 0]

    if df.empty or df["dte"].nunique() < 2 or df["strike"].nunique() < 2:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "Insufficient data for 3D surface",
                ha="center", va="center", fontsize=14, transform=ax.transAxes)
        return fig

    # Create pivot table
    pivot = df.pivot_table(values="iv", index="strike", columns="dte", aggfunc="mean")
    pivot = pivot.dropna(how="all", axis=0).dropna(how="all", axis=1)

    # Interpolate missing values within the grid
    pivot = pivot.interpolate(method="linear", axis=0).interpolate(method="linear", axis=1)
    pivot = pivot.dropna()

    if pivot.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "Insufficient data for 3D surface after cleanup",
                ha="center", va="center", fontsize=14, transform=ax.transAxes)
        return fig

    strikes = pivot.index.values
    dtes = pivot.columns.values
    X, Y = np.meshgrid(dtes, strikes)
    Z = pivot.values * 100  # Convert to percentage

    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        X, Y, Z,
        cmap="viridis",
        alpha=0.8,
        edgecolor="none",
    )

    ax.set_xlabel("Days to Expiry", fontsize=10, labelpad=10)
    ax.set_ylabel("Strike Price", fontsize=10, labelpad=10)
    ax.set_zlabel("IV (%)", fontsize=10, labelpad=10)
    ax.set_title(
        f"IV Surface (Calls, as of {latest_date.date()})",
        fontsize=13, fontweight="bold",
    )
    fig.colorbar(surf, shrink=0.5, aspect=10, label="IV (%)")
    ax.view_init(elev=25, azim=135)
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def plot_iv_percentile(
    iv_series: pd.Series,
    window: int = 252,
    show: bool = True,
) -> plt.Figure:
    """Plot IV with percentile rank bands.

    Computes the rolling percentile rank of IV over a lookback window
    and overlays bands for the 25th, 50th, and 75th percentiles.

    Parameters
    ----------
    iv_series:
        A pandas Series with datetime index and IV values.
    window:
        Rolling window size (in trading days) for percentile
        calculation.  Default is 252 (one year).
    show:
        Whether to call ``plt.show()``.

    Returns
    -------
    plt.Figure
        The matplotlib Figure.
    """
    if iv_series.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No IV data", ha="center", va="center",
                fontsize=14, transform=ax.transAxes)
        return fig

    iv = iv_series.copy()
    iv.index = pd.to_datetime(iv.index)
    iv = iv.sort_index()

    # Convert to percentage if values seem to be in decimal form
    if iv.max() < 1.0:
        iv = iv * 100

    # Compute rolling percentile rank
    def percentile_rank(x):
        if len(x) < 2:
            return 50.0
        current = x.iloc[-1]
        return (x < current).sum() / (len(x) - 1) * 100.0

    iv_prank = iv.rolling(window=window, min_periods=max(20, window // 10)).apply(
        percentile_rank, raw=False,
    )

    # Rolling bands
    iv_p25 = iv.rolling(window=window, min_periods=20).quantile(0.25)
    iv_p50 = iv.rolling(window=window, min_periods=20).quantile(0.50)
    iv_p75 = iv.rolling(window=window, min_periods=20).quantile(0.75)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), height_ratios=[2, 1], sharex=True)

    # Top: IV with percentile bands
    ax1.plot(iv.index, iv, linewidth=1.2, color="navy", label="IV", alpha=0.9)
    ax1.plot(iv_p25.index, iv_p25, linewidth=0.8, color="green", linestyle="--",
             alpha=0.6, label="25th Percentile")
    ax1.plot(iv_p50.index, iv_p50, linewidth=0.8, color="orange", linestyle="--",
             alpha=0.6, label="50th Percentile")
    ax1.plot(iv_p75.index, iv_p75, linewidth=0.8, color="red", linestyle="--",
             alpha=0.6, label="75th Percentile")

    ax1.fill_between(iv_p25.index, iv_p25, iv_p75, color="gray", alpha=0.1,
                      label="25-75 Percentile Band")

    ax1.set_ylabel("Implied Volatility (%)", fontsize=11)
    ax1.set_title(
        f"IV with Percentile Bands ({window}-day lookback)",
        fontsize=13, fontweight="bold",
    )
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Bottom: IV Percentile Rank
    iv_prank_clean = iv_prank.dropna()
    if not iv_prank_clean.empty:
        # Color based on percentile rank
        ax2.fill_between(
            iv_prank_clean.index, iv_prank_clean, 50,
            where=(iv_prank_clean >= 50), color="red", alpha=0.3,
        )
        ax2.fill_between(
            iv_prank_clean.index, iv_prank_clean, 50,
            where=(iv_prank_clean < 50), color="green", alpha=0.3,
        )
        ax2.plot(iv_prank_clean.index, iv_prank_clean, linewidth=1.0, color="navy")

    ax2.axhline(y=50, color="gray", linewidth=0.8, linestyle="-")
    ax2.axhline(y=25, color="green", linewidth=0.6, linestyle=":", alpha=0.5)
    ax2.axhline(y=75, color="red", linewidth=0.6, linestyle=":", alpha=0.5)
    ax2.set_ylabel("IV Percentile Rank", fontsize=11)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.xaxis.set_major_locator(mdates.AutoDateLocator())

    fig.autofmt_xdate()
    fig.tight_layout()

    if show:
        plt.show()

    return fig
