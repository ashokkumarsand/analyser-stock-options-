"""Open Interest (OI) analysis visualizations.

Plots OI distribution across strikes, OI changes between dates,
and Put-Call Ratio (PCR) trends over time.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


def plot_oi_buildup(
    chain_df: pd.DataFrame,
    expiry_date,
    show: bool = True,
) -> plt.Figure:
    """Plot Open Interest across strikes for puts and calls.

    Displays a grouped bar chart with Call OI on the left (positive axis)
    and Put OI on the right (shown as negative for mirror effect),
    similar to an option chain OI visualization.

    Parameters
    ----------
    chain_df:
        DataFrame with columns: ``strike``, ``option_type`` (CE/PE),
        ``oi``, ``expiry_date``.
    expiry_date:
        The specific expiry date to filter on.  Can be a string or
        ``datetime.date``.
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

    df = df[df["expiry_date"] == expiry_date]

    if df.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, f"No data for expiry {expiry_date}",
                ha="center", va="center", fontsize=14, transform=ax.transAxes)
        return fig

    # Pivot: one row per strike, columns for CE and PE OI
    calls = df[df["option_type"] == "CE"][["strike", "oi"]].set_index("strike")
    puts = df[df["option_type"] == "PE"][["strike", "oi"]].set_index("strike")

    calls = calls.rename(columns={"oi": "call_oi"})
    puts = puts.rename(columns={"oi": "put_oi"})

    combined = calls.join(puts, how="outer").fillna(0).sort_index()

    fig, ax = plt.subplots(figsize=(14, 7))

    strikes = combined.index.values
    bar_width = (strikes[-1] - strikes[0]) / len(strikes) * 0.35 if len(strikes) > 1 else 10

    ax.bar(
        strikes - bar_width / 2, combined["call_oi"], width=bar_width,
        color="green", alpha=0.7, label="Call OI",
    )
    ax.bar(
        strikes + bar_width / 2, combined["put_oi"], width=bar_width,
        color="red", alpha=0.7, label="Put OI",
    )

    # Mark the strike with max call OI and max put OI
    max_call_strike = combined["call_oi"].idxmax()
    max_put_strike = combined["put_oi"].idxmax()
    ax.axvline(x=max_call_strike, color="darkgreen", linewidth=1.0, linestyle="--",
               alpha=0.7, label=f"Max Call OI ({max_call_strike:.0f})")
    ax.axvline(x=max_put_strike, color="darkred", linewidth=1.0, linestyle="--",
               alpha=0.7, label=f"Max Put OI ({max_put_strike:.0f})")

    ax.set_xlabel("Strike Price", fontsize=11)
    ax.set_ylabel("Open Interest", fontsize=11)
    ax.set_title(
        f"OI Buildup - Expiry: {expiry_date}",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def plot_oi_change(
    chain_df: pd.DataFrame,
    date1,
    date2,
    expiry_date=None,
    show: bool = True,
) -> plt.Figure:
    """Plot change in Open Interest between two dates.

    Parameters
    ----------
    chain_df:
        DataFrame with columns: ``date``, ``strike``, ``option_type``,
        ``oi``, ``expiry_date``.
    date1, date2:
        The two dates to compare.  OI change = date2 OI - date1 OI.
    expiry_date:
        Optional expiry date filter.  If None, uses the nearest expiry
        common to both dates.
    show:
        Whether to call ``plt.show()``.

    Returns
    -------
    plt.Figure
        The matplotlib Figure.
    """
    df = chain_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date

    for col_name, val in [("date1", date1), ("date2", date2)]:
        if isinstance(val, str):
            locals()[col_name] = pd.to_datetime(val).date()
    date1 = pd.to_datetime(date1).date() if isinstance(date1, str) else date1
    date2 = pd.to_datetime(date2).date() if isinstance(date2, str) else date2
    if hasattr(date1, "date"):
        date1 = date1.date()
    if hasattr(date2, "date"):
        date2 = date2.date()

    df1 = df[df["date"] == date1]
    df2 = df[df["date"] == date2]

    if expiry_date is not None:
        if isinstance(expiry_date, str):
            expiry_date = pd.to_datetime(expiry_date).date()
        elif hasattr(expiry_date, "date"):
            expiry_date = expiry_date.date()
        df1 = df1[df1["expiry_date"] == expiry_date]
        df2 = df2[df2["expiry_date"] == expiry_date]
    else:
        # Use nearest common expiry
        common_expiries = set(df1["expiry_date"]) & set(df2["expiry_date"])
        if common_expiries:
            expiry_date = min(e for e in common_expiries if e >= date2)
            df1 = df1[df1["expiry_date"] == expiry_date]
            df2 = df2[df2["expiry_date"] == expiry_date]

    if df1.empty or df2.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "Insufficient data for OI change",
                ha="center", va="center", fontsize=14, transform=ax.transAxes)
        return fig

    # Merge on strike and option_type
    merged = pd.merge(
        df1[["strike", "option_type", "oi"]],
        df2[["strike", "option_type", "oi"]],
        on=["strike", "option_type"],
        suffixes=("_d1", "_d2"),
    )
    merged["oi_change"] = merged["oi_d2"] - merged["oi_d1"]

    calls = merged[merged["option_type"] == "CE"].set_index("strike")
    puts = merged[merged["option_type"] == "PE"].set_index("strike")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Call OI change
    if not calls.empty:
        colors_call = np.where(calls["oi_change"] >= 0, "green", "lightcoral")
        ax1.bar(calls.index, calls["oi_change"], color=colors_call, alpha=0.7)
        ax1.axhline(y=0, color="gray", linewidth=0.8)
    ax1.set_title("Call OI Change", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Strike Price")
    ax1.set_ylabel("OI Change")
    ax1.grid(True, alpha=0.3, axis="y")

    # Put OI change
    if not puts.empty:
        colors_put = np.where(puts["oi_change"] >= 0, "red", "lightgreen")
        ax2.bar(puts.index, puts["oi_change"], color=colors_put, alpha=0.7)
        ax2.axhline(y=0, color="gray", linewidth=0.8)
    ax2.set_title("Put OI Change", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Strike Price")
    ax2.set_ylabel("OI Change")
    ax2.grid(True, alpha=0.3, axis="y")

    fig.suptitle(
        f"OI Change: {date1} to {date2}"
        + (f" (Expiry: {expiry_date})" if expiry_date else ""),
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def plot_pcr_trend(
    data_df: pd.DataFrame,
    show: bool = True,
) -> plt.Figure:
    """Plot the Put-Call Ratio (PCR) trend over time.

    PCR is computed as total put OI / total call OI for each date.

    Parameters
    ----------
    data_df:
        DataFrame with columns: ``date``, ``option_type`` (CE/PE),
        ``oi``.
    show:
        Whether to call ``plt.show()``.

    Returns
    -------
    plt.Figure
        The matplotlib Figure.
    """
    df = data_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Aggregate OI by date and option_type
    agg = df.groupby(["date", "option_type"])["oi"].sum().reset_index()
    calls_oi = agg[agg["option_type"] == "CE"].set_index("date")["oi"]
    puts_oi = agg[agg["option_type"] == "PE"].set_index("date")["oi"]

    pcr_df = pd.DataFrame({"call_oi": calls_oi, "put_oi": puts_oi}).dropna()
    pcr_df["pcr"] = pcr_df["put_oi"] / pcr_df["call_oi"].replace(0, np.nan)
    pcr_df = pcr_df.dropna()

    if pcr_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No PCR data available",
                ha="center", va="center", fontsize=14, transform=ax.transAxes)
        return fig

    fig, ax = plt.subplots(figsize=(12, 5))

    dates = pcr_df.index
    pcr_values = pcr_df["pcr"].values

    ax.plot(dates, pcr_values, linewidth=1.2, color="navy", label="PCR (OI)")

    # Moving average
    if len(pcr_values) >= 5:
        window = min(5, len(pcr_values))
        ma = pd.Series(pcr_values, index=dates).rolling(window=window, min_periods=1).mean()
        ax.plot(dates, ma, linewidth=1.0, color="orange", linestyle="--",
                label=f"{window}-day MA")

    # Key levels
    ax.axhline(y=1.0, color="gray", linewidth=0.8, linestyle=":", alpha=0.7,
               label="PCR = 1.0")
    ax.axhline(y=0.7, color="green", linewidth=0.6, linestyle=":", alpha=0.5,
               label="PCR = 0.7 (Bullish)")
    ax.axhline(y=1.3, color="red", linewidth=0.6, linestyle=":", alpha=0.5,
               label="PCR = 1.3 (Bearish)")

    # Shade regions
    ax.fill_between(dates, pcr_values, 1.0,
                     where=(pcr_values >= 1.0), color="red", alpha=0.05)
    ax.fill_between(dates, pcr_values, 1.0,
                     where=(pcr_values < 1.0), color="green", alpha=0.05)

    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Put-Call Ratio (OI)", fontsize=11)
    ax.set_title("Put-Call Ratio Trend", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate()
    fig.tight_layout()

    if show:
        plt.show()

    return fig
