"""Risk-free rate and dividend yield management for NSE options pricing.

This module provides simple lookup-based access to:
- Risk-free interest rates (based on approximate RBI repo rates by year)
- Dividend yields for major NSE indices

In India, the relevant risk-free rate for derivatives pricing is typically
the MIBOR (Mumbai Interbank Offered Rate) or the RBI repo rate.  For
backtesting purposes, an approximate annual rate is sufficient since the
impact of small rate changes on short-dated options is minimal (rho is
typically the smallest Greek for index options).

Dividend yields are approximate annualized values for major NSE indices.
These can be refined with actual dividend data if available.

Usage
-----
>>> from nse_optbt.pricing.risk_free_rate import get_risk_free_rate, get_dividend_yield
>>> get_risk_free_rate()                        # -> 0.065 (default)
>>> get_risk_free_rate(date(2022, 6, 15))       # -> 0.050
>>> get_dividend_yield('NIFTY')                 # -> 0.012
>>> get_dividend_yield('BANKNIFTY')             # -> 0.008
"""

from __future__ import annotations

import datetime
from typing import Union


# ---------------------------------------------------------------------------
# Static lookup: approximate RBI repo rate by year
# ---------------------------------------------------------------------------
# Sources: RBI monetary policy announcements.
# These are approximate mid-year effective rates for backtesting purposes.

_REPO_RATE_BY_YEAR: dict[int, float] = {
    2015: 0.0675,
    2016: 0.0625,
    2017: 0.0600,
    2018: 0.0650,
    2019: 0.0515,
    2020: 0.0400,
    2021: 0.0400,
    2022: 0.0500,
    2023: 0.0650,
    2024: 0.0650,
    2025: 0.0650,
    2026: 0.0650,
}

# Default risk-free rate (matches config/default.toml -> pricing.risk_free_rate)
_DEFAULT_RISK_FREE_RATE: float = 0.065


# ---------------------------------------------------------------------------
# Static lookup: approximate dividend yields for NSE indices
# ---------------------------------------------------------------------------
# These are approximate annualized trailing dividend yields.
# NIFTY 50 typically yields ~1.2%, BANKNIFTY ~0.8%.
# Individual stock options would need per-stock dividend data.

_DIVIDEND_YIELD: dict[str, float] = {
    "NIFTY": 0.012,
    "NIFTY50": 0.012,
    "NIFTY 50": 0.012,
    "BANKNIFTY": 0.008,
    "BANK NIFTY": 0.008,
    "FINNIFTY": 0.010,
    "NIFTY FIN SERVICE": 0.010,
    "MIDCPNIFTY": 0.010,
    "NIFTY MIDCAP SELECT": 0.010,
    "SENSEX": 0.012,
}

_DEFAULT_DIVIDEND_YIELD: float = 0.012  # matches config/default.toml


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_risk_free_rate(
    date: Union[datetime.date, datetime.datetime, str, None] = None,
) -> float:
    """Return the approximate risk-free rate for a given date.

    Uses a static lookup table of approximate RBI repo rates by year.
    The rate is expressed as a decimal (e.g. 0.065 for 6.5%).

    Parameters
    ----------
    date : date, datetime, str (YYYY-MM-DD), or None
        The date for which to look up the rate.
        - If ``None``, returns the default rate (0.065).
        - If a string, parsed as ``YYYY-MM-DD``.
        - Looks up the year from the date in the static table.
        - If the year is not in the table, returns the nearest available
          year's rate, or the default.

    Returns
    -------
    float
        Risk-free interest rate (annualized, continuous compounding).

    Examples
    --------
    >>> get_risk_free_rate()
    0.065
    >>> get_risk_free_rate(datetime.date(2022, 3, 15))
    0.05
    >>> get_risk_free_rate("2020-06-01")
    0.04
    """
    if date is None:
        return _DEFAULT_RISK_FREE_RATE

    # Parse string dates
    if isinstance(date, str):
        date = datetime.datetime.strptime(date, "%Y-%m-%d").date()
    elif isinstance(date, datetime.datetime):
        date = date.date()

    year = date.year

    # Direct lookup
    if year in _REPO_RATE_BY_YEAR:
        return _REPO_RATE_BY_YEAR[year]

    # Find nearest year
    available_years = sorted(_REPO_RATE_BY_YEAR.keys())
    if year < available_years[0]:
        return _REPO_RATE_BY_YEAR[available_years[0]]
    elif year > available_years[-1]:
        return _REPO_RATE_BY_YEAR[available_years[-1]]

    # Should not reach here given the checks above, but just in case
    return _DEFAULT_RISK_FREE_RATE


def get_dividend_yield(
    symbol: str = "NIFTY",
    date: Union[datetime.date, datetime.datetime, str, None] = None,
) -> float:
    """Return the approximate dividend yield for a given symbol.

    Uses a static lookup of approximate annualized trailing dividend yields
    for major NSE indices.  The ``date`` parameter is accepted for API
    consistency but is currently unused (yields are assumed constant).

    Parameters
    ----------
    symbol : str, default ``'NIFTY'``
        The index or stock symbol.  Looked up case-insensitively.
    date : date, datetime, str, or None
        Currently unused; reserved for future time-varying yield lookup.

    Returns
    -------
    float
        Approximate annualized dividend yield as a decimal
        (e.g. 0.012 for 1.2%).

    Examples
    --------
    >>> get_dividend_yield("NIFTY")
    0.012
    >>> get_dividend_yield("BANKNIFTY")
    0.008
    >>> get_dividend_yield("UNKNOWN")
    0.012
    """
    normalized = symbol.upper().strip()

    return _DIVIDEND_YIELD.get(normalized, _DEFAULT_DIVIDEND_YIELD)
