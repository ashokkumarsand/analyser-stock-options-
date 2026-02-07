"""Tests for data validation, cleaning, and deduplication."""
from __future__ import annotations

import pytest
import pandas as pd
import numpy as np
from datetime import date

from nse_optbt.data.cleaning import (
    validate_option_data,
    deduplicate,
    REQUIRED_COLUMNS,
    DEDUP_KEY,
)


def _make_valid_row(**overrides) -> dict:
    """Create a single valid option-quote row with sensible defaults."""
    base = {
        "date": date(2024, 1, 15),
        "symbol": "NIFTY",
        "expiry_date": date(2024, 1, 25),
        "strike": 21800.0,
        "option_type": "CE",
        "open": 150.0,
        "high": 160.0,
        "low": 140.0,
        "close": 155.0,
        "settle_price": 155.0,
        "volume": 50000,
        "oi": 200000,
        "contracts": 5000,
        "underlying_close": 21800.0,
    }
    base.update(overrides)
    return base


class TestValidateOptionData:
    """Test validate_option_data catches various data quality issues."""

    def test_valid_data_passes(self):
        """Clean data should pass validation with no warnings."""
        df = pd.DataFrame([_make_valid_row()])
        clean_df, warnings = validate_option_data(df)
        assert len(clean_df) == 1
        assert len(warnings) == 0

    def test_missing_columns_raises_value_error(self):
        """Missing required columns should raise ValueError."""
        df = pd.DataFrame([{"date": date(2024, 1, 15), "symbol": "NIFTY"}])
        with pytest.raises(ValueError, match="Missing required columns"):
            validate_option_data(df)

    def test_null_critical_fields_dropped(self):
        """Rows with null strike, expiry_date, or option_type should be dropped."""
        rows = [
            _make_valid_row(),
            _make_valid_row(strike=None, option_type="PE", expiry_date=date(2024, 1, 25)),
        ]
        df = pd.DataFrame(rows)
        # Force the strike column to allow NaN by making it float
        df["strike"] = df["strike"].astype(float)
        clean_df, warnings = validate_option_data(df)
        assert len(clean_df) == 1
        assert any("null" in w.lower() for w in warnings)

    def test_invalid_option_type_dropped(self):
        """Rows with option_type not in {CE, PE} should be dropped."""
        rows = [
            _make_valid_row(option_type="CE"),
            _make_valid_row(option_type="XX", strike=21850.0),
        ]
        df = pd.DataFrame(rows)
        clean_df, warnings = validate_option_data(df)
        assert len(clean_df) == 1
        assert any("invalid option_type" in w.lower() for w in warnings)

    def test_negative_strike_dropped(self):
        """Rows with strike <= 0 should be dropped."""
        rows = [
            _make_valid_row(strike=21800.0),
            _make_valid_row(strike=-100.0, option_type="PE"),
        ]
        df = pd.DataFrame(rows)
        clean_df, warnings = validate_option_data(df)
        assert len(clean_df) == 1
        assert any("strike" in w.lower() for w in warnings)

    def test_zero_strike_dropped(self):
        """Rows with strike == 0 should be dropped."""
        rows = [
            _make_valid_row(strike=21800.0),
            _make_valid_row(strike=0.0, option_type="PE"),
        ]
        df = pd.DataFrame(rows)
        clean_df, warnings = validate_option_data(df)
        assert len(clean_df) == 1

    def test_negative_prices_dropped(self):
        """Rows with any negative price column should be dropped."""
        rows = [
            _make_valid_row(close=155.0),
            _make_valid_row(close=-10.0, strike=21850.0),
        ]
        df = pd.DataFrame(rows)
        clean_df, warnings = validate_option_data(df)
        assert len(clean_df) == 1
        assert any("negative" in w.lower() for w in warnings)

    def test_exact_duplicates_removed(self):
        """Fully duplicated rows should be removed."""
        row = _make_valid_row()
        df = pd.DataFrame([row, row.copy()])
        clean_df, warnings = validate_option_data(df)
        assert len(clean_df) == 1
        assert any("duplicate" in w.lower() for w in warnings)


class TestDeduplicate:
    """Test deduplicate removes duplicates keeping latest."""

    def test_dedup_keeps_last(self):
        """When two rows share the same natural key, keep the last one."""
        row1 = _make_valid_row(close=100.0)
        row2 = _make_valid_row(close=200.0)
        df = pd.DataFrame([row1, row2])
        result = deduplicate(df)
        assert len(result) == 1
        assert result.iloc[0]["close"] == 200.0

    def test_dedup_different_keys_kept(self):
        """Rows with different natural keys should all be kept."""
        row1 = _make_valid_row(strike=21800.0, option_type="CE")
        row2 = _make_valid_row(strike=21800.0, option_type="PE")
        row3 = _make_valid_row(strike=21900.0, option_type="CE")
        df = pd.DataFrame([row1, row2, row3])
        result = deduplicate(df)
        assert len(result) == 3

    def test_dedup_no_duplicates_unchanged(self):
        """A DataFrame with no duplicates should be returned unchanged."""
        rows = [
            _make_valid_row(strike=21800.0),
            _make_valid_row(strike=21900.0),
        ]
        df = pd.DataFrame(rows)
        result = deduplicate(df)
        assert len(result) == 2


class TestCleanDataPassesValidation:
    """Integration test: clean data from conftest fixtures should pass validation."""

    def test_sample_chain_passes_validation(self, sample_option_chain):
        """The sample_option_chain fixture should pass validate_option_data cleanly."""
        clean_df, warnings = validate_option_data(sample_option_chain)
        assert len(clean_df) == len(sample_option_chain)
        # No rows should be dropped from well-formed fixture data
        assert len(warnings) == 0

    def test_multi_day_chain_passes_validation(self, sample_multi_day_chain):
        """The sample_multi_day_chain fixture should pass validate_option_data."""
        clean_df, warnings = validate_option_data(sample_multi_day_chain)
        assert len(clean_df) == len(sample_multi_day_chain)
        assert len(warnings) == 0
