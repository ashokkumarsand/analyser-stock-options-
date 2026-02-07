"""Tests for NSE trading calendar and expiry-date computation."""
from __future__ import annotations

import pytest
from datetime import date, timedelta

from nse_optbt.data.calendar import (
    is_trading_day,
    trading_days,
    get_monthly_expiry,
    get_weekly_expiry,
    dte,
    trading_dte,
    next_trading_day,
    prev_trading_day,
    NSE_HOLIDAYS,
)


class TestIsTradingDay:
    """Test is_trading_day utility."""

    def test_weekday_non_holiday_is_trading_day(self):
        """A regular weekday that is not a holiday should be a trading day."""
        # Monday, 2024-01-15 is not a holiday
        assert is_trading_day(date(2024, 1, 15)) is True

    def test_saturday_is_not_trading_day(self):
        """Saturdays should not be trading days."""
        # 2024-01-20 is a Saturday
        assert is_trading_day(date(2024, 1, 20)) is False

    def test_sunday_is_not_trading_day(self):
        """Sundays should not be trading days."""
        # 2024-01-21 is a Sunday
        assert is_trading_day(date(2024, 1, 21)) is False

    def test_republic_day_2024_is_not_trading_day(self):
        """Republic Day (Jan 26, 2024) is an NSE holiday."""
        assert is_trading_day(date(2024, 1, 26)) is False

    def test_holi_2024_is_not_trading_day(self):
        """Holi (Mar 25, 2024) is an NSE holiday."""
        assert is_trading_day(date(2024, 3, 25)) is False

    def test_independence_day_2024_is_not_trading_day(self):
        """Independence Day (Aug 15, 2024) is an NSE holiday."""
        assert is_trading_day(date(2024, 8, 15)) is False

    def test_christmas_2024_is_not_trading_day(self):
        """Christmas (Dec 25, 2024) is an NSE holiday."""
        assert is_trading_day(date(2024, 12, 25)) is False


class TestTradingDays:
    """Test trading_days returns correct count."""

    def test_single_trading_day(self):
        """A single date range that is a trading day should return 1 day."""
        days = trading_days(date(2024, 1, 15), date(2024, 1, 15))
        assert len(days) == 1
        assert days[0] == date(2024, 1, 15)

    def test_week_with_holiday(self):
        """A week containing Republic Day (Jan 26) should have fewer trading days."""
        # Jan 22 (Mon) to Jan 26 (Fri) = 5 calendar days
        # Jan 26 is Republic Day (holiday), so only 4 trading days
        days = trading_days(date(2024, 1, 22), date(2024, 1, 26))
        assert len(days) == 4
        assert date(2024, 1, 26) not in days

    def test_full_week_no_holidays(self):
        """A full Monday-to-Friday week with no holidays should return 5 trading days."""
        # Jan 15 (Mon) to Jan 19 (Fri) - no holidays in this range
        days = trading_days(date(2024, 1, 15), date(2024, 1, 19))
        assert len(days) == 5

    def test_weekend_only_returns_empty(self):
        """A Sat-Sun range should return no trading days."""
        days = trading_days(date(2024, 1, 20), date(2024, 1, 21))
        assert len(days) == 0

    def test_reversed_range_returns_empty(self):
        """from_date > to_date should return an empty list."""
        days = trading_days(date(2024, 1, 19), date(2024, 1, 15))
        assert len(days) == 0


class TestGetMonthlyExpiry:
    """Test get_monthly_expiry returns the last Thursday (or preceding trading day)."""

    def test_january_2024(self):
        """January 2024 monthly expiry: last Thursday is Jan 25."""
        expiry = get_monthly_expiry(2024, 1)
        assert expiry == date(2024, 1, 25)
        assert expiry.weekday() == 3  # Thursday

    def test_february_2024(self):
        """February 2024 monthly expiry: last Thursday is Feb 29."""
        expiry = get_monthly_expiry(2024, 2)
        assert expiry == date(2024, 2, 29)
        assert expiry.weekday() == 3  # Thursday

    def test_expiry_on_holiday_moves_to_previous_trading_day(self):
        """If last Thursday is a holiday, expiry should shift to the preceding day."""
        # The function should return a date that is a trading day
        for year in range(2020, 2027):
            for month in range(1, 13):
                expiry = get_monthly_expiry(year, month)
                assert is_trading_day(expiry), (
                    f"Monthly expiry {expiry} for {year}-{month:02d} "
                    f"is not a trading day"
                )


class TestDTE:
    """Test DTE calculation."""

    def test_dte_positive(self):
        """DTE from Jan 15 to Jan 25 should be 10 calendar days."""
        result = dte(date(2024, 1, 15), date(2024, 1, 25))
        assert result == 10

    def test_dte_zero_on_expiry(self):
        """DTE on expiry date itself should be 0."""
        result = dte(date(2024, 1, 25), date(2024, 1, 25))
        assert result == 0

    def test_dte_negative_after_expiry(self):
        """DTE after expiry should be negative."""
        result = dte(date(2024, 1, 26), date(2024, 1, 25))
        assert result == -1


class TestTradingDTE:
    """Test trading DTE calculation."""

    def test_trading_dte_excludes_holidays_and_weekends(self):
        """Trading DTE should count only actual trading days."""
        # From Jan 15 to Jan 25: Mon-Fri week + Mon-Thu = should exclude weekends
        result = trading_dte(date(2024, 1, 15), date(2024, 1, 25))
        # Jan 16-19 (4 days) + Jan 20-21 (weekend, skip) + Jan 22-25 (4 days) = 8
        assert result == 8

    def test_trading_dte_zero_when_expired(self):
        """Trading DTE should be 0 when expiry_date <= from_date."""
        result = trading_dte(date(2024, 1, 25), date(2024, 1, 25))
        assert result == 0

    def test_trading_dte_same_day_is_zero(self):
        """Trading DTE from date to itself should be 0."""
        result = trading_dte(date(2024, 1, 15), date(2024, 1, 15))
        assert result == 0


class TestNextAndPrevTradingDay:
    """Test next/prev trading day helpers."""

    def test_next_trading_day_from_friday(self):
        """Next trading day after Friday should be Monday (no holiday)."""
        # Jan 19, 2024 is a Friday
        result = next_trading_day(date(2024, 1, 19))
        assert result == date(2024, 1, 22)  # Monday

    def test_prev_trading_day_from_monday(self):
        """Previous trading day before Monday should be Friday (no holiday)."""
        # Jan 22, 2024 is a Monday
        result = prev_trading_day(date(2024, 1, 22))
        assert result == date(2024, 1, 19)  # Friday

    def test_next_trading_day_skips_holiday(self):
        """next_trading_day should skip over NSE holidays."""
        # Jan 25, 2024 is Thursday; Jan 26 is Republic Day (holiday)
        result = next_trading_day(date(2024, 1, 25))
        assert result == date(2024, 1, 29)  # Monday (Jan 26 Fri holiday, 27-28 weekend)
