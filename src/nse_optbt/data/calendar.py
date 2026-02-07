"""NSE trading calendar and expiry-date computation.

Provides utilities for determining whether a date is a valid NSE trading
day, iterating over trading days, and computing weekly/monthly option
expiry dates.

NSE holidays for 2020--2026 are hard-coded as a ``frozenset`` of
``datetime.date`` objects.  The list covers major national holidays and
exchange-declared closures.
"""

from __future__ import annotations

import calendar as _cal
from datetime import date, timedelta
from typing import Optional


# ---------------------------------------------------------------------------
# NSE holidays 2020-2026
# ---------------------------------------------------------------------------
# Sources: NSE circulars, publicly available holiday lists.
# Each year covers Republic Day, Holi, Good Friday, Dr. Ambedkar Jayanti,
# Eid, Independence Day, Gandhi Jayanti, Dussehra, Diwali (Laxmi Puja +
# Diwali Balipratipada), Gurunanak Jayanti, Christmas, plus other
# exchange-declared holidays.  Dates are best-effort and may not cover
# every ad-hoc closure.

NSE_HOLIDAYS: frozenset[date] = frozenset([
    # ---- 2020 ----
    date(2020, 2, 21),   # Maha Shivaratri
    date(2020, 3, 10),   # Holi
    date(2020, 4, 2),    # Ram Navami
    date(2020, 4, 6),    # Mahavir Jayanti
    date(2020, 4, 10),   # Good Friday
    date(2020, 4, 14),   # Dr. Ambedkar Jayanti
    date(2020, 5, 1),    # May Day
    date(2020, 5, 25),   # Eid-ul-Fitr
    date(2020, 8, 1),    # Bakrid (Eid-ul-Adha)  -- Saturday, but listed
    date(2020, 8, 15),   # Independence Day
    date(2020, 10, 2),   # Gandhi Jayanti
    date(2020, 10, 29),  # Diwali - Laxmi Puja
    date(2020, 11, 16),  # Gurunanak Jayanti
    date(2020, 11, 30),  # Guru Nanak Jayanti (observed)
    date(2020, 12, 25),  # Christmas

    # ---- 2021 ----
    date(2021, 1, 26),   # Republic Day
    date(2021, 3, 11),   # Maha Shivaratri
    date(2021, 3, 29),   # Holi
    date(2021, 4, 2),    # Good Friday
    date(2021, 4, 14),   # Dr. Ambedkar Jayanti
    date(2021, 4, 21),   # Ram Navami
    date(2021, 4, 25),   # Mahavir Jayanti  -- Sunday
    date(2021, 5, 13),   # Eid-ul-Fitr
    date(2021, 7, 21),   # Bakrid (Eid-ul-Adha)
    date(2021, 8, 19),   # Muharram
    date(2021, 10, 15),  # Dussehra
    date(2021, 11, 4),   # Diwali - Laxmi Puja
    date(2021, 11, 5),   # Diwali - Balipratipada
    date(2021, 11, 19),  # Gurunanak Jayanti

    # ---- 2022 ----
    date(2022, 1, 26),   # Republic Day
    date(2022, 3, 1),    # Maha Shivaratri
    date(2022, 3, 18),   # Holi
    date(2022, 4, 14),   # Dr. Ambedkar Jayanti / Ram Navami
    date(2022, 4, 15),   # Good Friday
    date(2022, 5, 3),    # Eid-ul-Fitr
    date(2022, 8, 9),    # Muharram
    date(2022, 8, 15),   # Independence Day
    date(2022, 8, 31),   # Ganesh Chaturthi
    date(2022, 10, 5),   # Dussehra
    date(2022, 10, 24),  # Diwali - Laxmi Puja
    date(2022, 10, 26),  # Diwali - Balipratipada
    date(2022, 11, 8),   # Gurunanak Jayanti

    # ---- 2023 ----
    date(2023, 1, 26),   # Republic Day
    date(2023, 3, 7),    # Holi
    date(2023, 3, 30),   # Ram Navami
    date(2023, 4, 4),    # Mahavir Jayanti
    date(2023, 4, 7),    # Good Friday
    date(2023, 4, 14),   # Dr. Ambedkar Jayanti
    date(2023, 4, 22),   # Eid-ul-Fitr  -- Saturday
    date(2023, 5, 1),    # May Day
    date(2023, 6, 29),   # Bakrid (Eid-ul-Adha)
    date(2023, 8, 15),   # Independence Day
    date(2023, 9, 19),   # Ganesh Chaturthi (half day, treated as holiday for simplicity)
    date(2023, 9, 28),   # Milad-un-Nabi
    date(2023, 10, 2),   # Gandhi Jayanti
    date(2023, 10, 24),  # Dussehra
    date(2023, 11, 14),  # Diwali - Laxmi Puja
    date(2023, 11, 27),  # Gurunanak Jayanti
    date(2023, 12, 25),  # Christmas

    # ---- 2024 ----
    date(2024, 1, 26),   # Republic Day
    date(2024, 3, 8),    # Maha Shivaratri
    date(2024, 3, 25),   # Holi
    date(2024, 3, 29),   # Good Friday
    date(2024, 4, 11),   # Eid-ul-Fitr
    date(2024, 4, 14),   # Dr. Ambedkar Jayanti
    date(2024, 4, 17),   # Ram Navami
    date(2024, 4, 21),   # Mahavir Jayanti  -- Sunday
    date(2024, 5, 23),   # Buddha Purnima
    date(2024, 6, 17),   # Eid-ul-Adha (Bakrid)
    date(2024, 7, 17),   # Muharram
    date(2024, 8, 15),   # Independence Day
    date(2024, 9, 16),   # Milad-un-Nabi
    date(2024, 10, 2),   # Gandhi Jayanti
    date(2024, 10, 12),  # Dussehra  -- Saturday
    date(2024, 11, 1),   # Diwali - Laxmi Puja
    date(2024, 11, 15),  # Gurunanak Jayanti
    date(2024, 12, 25),  # Christmas

    # ---- 2025 ----
    date(2025, 2, 26),   # Maha Shivaratri
    date(2025, 3, 14),   # Holi
    date(2025, 3, 31),   # Eid-ul-Fitr
    date(2025, 4, 10),   # Mahavir Jayanti / Ram Navami
    date(2025, 4, 14),   # Dr. Ambedkar Jayanti
    date(2025, 4, 18),   # Good Friday
    date(2025, 5, 1),    # May Day
    date(2025, 8, 15),   # Independence Day
    date(2025, 8, 27),   # Ganesh Chaturthi
    date(2025, 10, 2),   # Gandhi Jayanti / Dussehra
    date(2025, 10, 21),  # Diwali - Laxmi Puja
    date(2025, 10, 22),  # Diwali - Balipratipada
    date(2025, 11, 5),   # Gurunanak Jayanti
    date(2025, 12, 25),  # Christmas

    # ---- 2026 ----
    date(2026, 1, 26),   # Republic Day
    date(2026, 2, 17),   # Maha Shivaratri
    date(2026, 3, 4),    # Holi
    date(2026, 3, 20),   # Eid-ul-Fitr
    date(2026, 3, 30),   # Ram Navami
    date(2026, 4, 3),    # Good Friday
    date(2026, 4, 14),   # Dr. Ambedkar Jayanti
    date(2026, 5, 1),    # May Day
    date(2026, 5, 27),   # Eid-ul-Adha (Bakrid)
    date(2026, 8, 15),   # Independence Day
    date(2026, 10, 2),   # Gandhi Jayanti
    date(2026, 10, 10),  # Dussehra
    date(2026, 11, 9),   # Diwali - Laxmi Puja
    date(2026, 11, 24),  # Gurunanak Jayanti
    date(2026, 12, 25),  # Christmas
])


# ---------------------------------------------------------------------------
# Trading-day utilities
# ---------------------------------------------------------------------------

def is_trading_day(d: date) -> bool:
    """Return ``True`` if *d* is an NSE trading day.

    A day is a trading day if it is **not** a Saturday, Sunday, or a
    date in :data:`NSE_HOLIDAYS`.

    Parameters
    ----------
    d:
        The date to check.

    Returns
    -------
    bool
    """
    if d.weekday() >= 5:  # Saturday=5, Sunday=6
        return False
    return d not in NSE_HOLIDAYS


def trading_days(from_date: date, to_date: date) -> list[date]:
    """Return an ordered list of NSE trading days in ``[from_date, to_date]``.

    Parameters
    ----------
    from_date:
        Start date (inclusive).
    to_date:
        End date (inclusive).

    Returns
    -------
    list[date]
    """
    result: list[date] = []
    current = from_date
    while current <= to_date:
        if is_trading_day(current):
            result.append(current)
        current += timedelta(days=1)
    return result


def next_trading_day(d: date) -> date:
    """Return the next NSE trading day strictly after *d*.

    Parameters
    ----------
    d:
        Reference date.

    Returns
    -------
    date
    """
    candidate = d + timedelta(days=1)
    while not is_trading_day(candidate):
        candidate += timedelta(days=1)
    return candidate


def prev_trading_day(d: date) -> date:
    """Return the previous NSE trading day strictly before *d*.

    Parameters
    ----------
    d:
        Reference date.

    Returns
    -------
    date
    """
    candidate = d - timedelta(days=1)
    while not is_trading_day(candidate):
        candidate -= timedelta(days=1)
    return candidate


# ---------------------------------------------------------------------------
# Expiry computation
# ---------------------------------------------------------------------------

def _last_thursday(year: int, month: int) -> date:
    """Return the last Thursday of the given *month* and *year*."""
    # calendar.monthrange returns (weekday_of_first_day, num_days)
    _, num_days = _cal.monthrange(year, month)
    last_day = date(year, month, num_days)
    # Thursday = weekday 3
    offset = (last_day.weekday() - 3) % 7
    return last_day - timedelta(days=offset)


def get_monthly_expiry(year: int, month: int) -> date:
    """Return the monthly option expiry date for the given *year*/*month*.

    The monthly expiry is the **last Thursday** of the month.  If that
    Thursday falls on an NSE holiday the expiry is moved to the previous
    trading day.

    Parameters
    ----------
    year:
        Calendar year.
    month:
        Calendar month (1-12).

    Returns
    -------
    date
    """
    expiry = _last_thursday(year, month)
    while not is_trading_day(expiry):
        expiry -= timedelta(days=1)
    return expiry


def _thursday_of_week(d: date) -> date:
    """Return the Thursday of the ISO week containing *d*."""
    # Monday=0 ... Thursday=3
    days_ahead = 3 - d.weekday()
    return d + timedelta(days=days_ahead)


def get_weekly_expiry(d: date) -> date:
    """Return the weekly option expiry date for the week containing *d*.

    The weekly expiry is the **Thursday** of that week.  If Thursday is
    an NSE holiday the expiry is moved to the previous trading day.

    Parameters
    ----------
    d:
        Any date within the target week.

    Returns
    -------
    date
    """
    expiry = _thursday_of_week(d)
    while not is_trading_day(expiry):
        expiry -= timedelta(days=1)
    return expiry


def get_expiry_dates(
    symbol: str,
    from_date: date,
    to_date: date,
    weekly: bool = True,
) -> list[date]:
    """Return all option expiry dates for *symbol* in the given range.

    Parameters
    ----------
    symbol:
        Trading symbol (currently unused but kept for API consistency with
        the metadata store which may filter by symbol).
    from_date:
        Start of range (inclusive).
    to_date:
        End of range (inclusive).
    weekly:
        If *True* include weekly expiries; otherwise only monthly.

    Returns
    -------
    list[date]
        Sorted list of unique expiry dates.
    """
    expiries: set[date] = set()

    # Always include monthly expiries
    current_year = from_date.year
    current_month = from_date.month
    while date(current_year, current_month, 1) <= to_date:
        exp = get_monthly_expiry(current_year, current_month)
        if from_date <= exp <= to_date:
            expiries.add(exp)
        # Advance month
        if current_month == 12:
            current_year += 1
            current_month = 1
        else:
            current_month += 1

    # Weekly expiries
    if weekly:
        current = from_date
        while current <= to_date:
            exp = get_weekly_expiry(current)
            if from_date <= exp <= to_date:
                expiries.add(exp)
            # Jump to next week (Monday)
            current += timedelta(days=(7 - current.weekday()))

    return sorted(expiries)


# ---------------------------------------------------------------------------
# Days-to-expiry helpers
# ---------------------------------------------------------------------------

def dte(from_date: date, expiry_date: date) -> int:
    """Return **calendar** days to expiry.

    Parameters
    ----------
    from_date:
        Current / reference date.
    expiry_date:
        Expiry date.

    Returns
    -------
    int
        Number of calendar days.  Negative if *expiry_date* is in the past.
    """
    return (expiry_date - from_date).days


def trading_dte(from_date: date, expiry_date: date) -> int:
    """Return the number of **trading days** to expiry.

    Counts only NSE trading days in the half-open interval
    ``(from_date, expiry_date]``.

    Parameters
    ----------
    from_date:
        Current / reference date (excluded from count).
    expiry_date:
        Expiry date (included in count if it is a trading day).

    Returns
    -------
    int
        Non-negative count of trading days.  Returns ``0`` if
        ``expiry_date <= from_date``.
    """
    if expiry_date <= from_date:
        return 0
    count = 0
    current = from_date + timedelta(days=1)
    while current <= expiry_date:
        if is_trading_day(current):
            count += 1
        current += timedelta(days=1)
    return count
