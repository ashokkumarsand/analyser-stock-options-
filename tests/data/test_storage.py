"""Tests for Parquet storage layer."""
from __future__ import annotations

import pytest
import pandas as pd
import numpy as np
from datetime import date

from nse_optbt.data.storage import ParquetStore


class TestParquetStoreWriteAndRead:
    """Test write_options and read_options round-trip."""

    def test_write_and_read_roundtrip(self, tmp_data_dir, sample_option_chain):
        """Data written via write_options should be recoverable via read_options."""
        store = ParquetStore(base_dir=tmp_data_dir / "parquet")
        store.write_options(sample_option_chain, "NIFTY")

        result = store.read_options(
            symbol="NIFTY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 12, 31),
        )
        assert not result.empty
        assert len(result) == len(sample_option_chain)
        assert set(result["option_type"].unique()) == {"CE", "PE"}
        assert (result["symbol"] == "NIFTY").all()

    def test_write_empty_df_does_not_create_files(self, tmp_data_dir):
        """Writing an empty DataFrame should not create any files."""
        store = ParquetStore(base_dir=tmp_data_dir / "parquet")
        empty_df = pd.DataFrame()
        store.write_options(empty_df, "NIFTY")

        # The symbol directory should not exist (no data written)
        nifty_dir = tmp_data_dir / "parquet" / "options" / "NIFTY"
        assert not nifty_dir.exists()

    def test_write_upsert_replaces_duplicates(self, tmp_data_dir, sample_option_chain):
        """Writing the same data twice should upsert (not double the rows)."""
        store = ParquetStore(base_dir=tmp_data_dir / "parquet")
        store.write_options(sample_option_chain, "NIFTY")
        store.write_options(sample_option_chain, "NIFTY")

        result = store.read_options(
            symbol="NIFTY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 12, 31),
        )
        assert len(result) == len(sample_option_chain)


class TestParquetStoreDateFiltering:
    """Test date-range filtering on reads."""

    def test_date_filter_restricts_results(self, tmp_data_dir, sample_multi_day_chain):
        """read_options with a narrow date range should return only matching rows."""
        store = ParquetStore(base_dir=tmp_data_dir / "parquet")
        store.write_options(sample_multi_day_chain, "NIFTY")

        result = store.read_options(
            symbol="NIFTY",
            from_date=date(2024, 1, 15),
            to_date=date(2024, 1, 16),
        )
        dates_returned = pd.to_datetime(result["date"]).dt.date.unique()
        assert all(d >= date(2024, 1, 15) and d <= date(2024, 1, 16) for d in dates_returned)

    def test_expiry_filter(self, tmp_data_dir, sample_option_chain):
        """read_options with an expiry filter should restrict expiry dates."""
        store = ParquetStore(base_dir=tmp_data_dir / "parquet")
        store.write_options(sample_option_chain, "NIFTY")

        target_expiry = date(2024, 1, 25)
        result = store.read_options(
            symbol="NIFTY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 12, 31),
            expiry=target_expiry,
        )
        expiry_dates = pd.to_datetime(result["expiry_date"]).dt.date.unique()
        assert len(expiry_dates) == 1
        assert expiry_dates[0] == target_expiry

    def test_option_type_filter(self, tmp_data_dir, sample_option_chain):
        """read_options with option_type filter should return only that type."""
        store = ParquetStore(base_dir=tmp_data_dir / "parquet")
        store.write_options(sample_option_chain, "NIFTY")

        result = store.read_options(
            symbol="NIFTY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 12, 31),
            option_type="CE",
        )
        assert (result["option_type"] == "CE").all()


class TestParquetStoreOptionChain:
    """Test get_option_chain for a single date."""

    def test_get_option_chain_single_date(self, tmp_data_dir, sample_multi_day_chain):
        """get_option_chain should return all strikes and expiries for one date."""
        store = ParquetStore(base_dir=tmp_data_dir / "parquet")
        store.write_options(sample_multi_day_chain, "NIFTY")

        chain = store.get_option_chain("NIFTY", date(2024, 1, 15))
        assert not chain.empty
        dates_in_chain = pd.to_datetime(chain["date"]).dt.date.unique()
        assert len(dates_in_chain) == 1
        assert dates_in_chain[0] == date(2024, 1, 15)

    def test_get_option_chain_nonexistent_date_returns_empty(self, tmp_data_dir, sample_multi_day_chain):
        """get_option_chain for a date with no data should return an empty frame."""
        store = ParquetStore(base_dir=tmp_data_dir / "parquet")
        store.write_options(sample_multi_day_chain, "NIFTY")

        chain = store.get_option_chain("NIFTY", date(2025, 1, 1))
        assert chain.empty


class TestParquetStoreAvailableRange:
    """Test get_available_range."""

    def test_available_range(self, tmp_data_dir, sample_multi_day_chain):
        """get_available_range should return the min and max dates."""
        store = ParquetStore(base_dir=tmp_data_dir / "parquet")
        store.write_options(sample_multi_day_chain, "NIFTY")

        rng = store.get_available_range("NIFTY")
        assert rng is not None
        min_date, max_date = rng
        assert min_date == date(2024, 1, 15)
        assert max_date == date(2024, 1, 19)

    def test_available_range_no_data(self, tmp_data_dir):
        """get_available_range with no data should return None."""
        store = ParquetStore(base_dir=tmp_data_dir / "parquet")
        rng = store.get_available_range("BANKNIFTY")
        assert rng is None


class TestParquetStoreDataStatus:
    """Test data_status summary."""

    def test_data_status(self, tmp_data_dir, sample_multi_day_chain):
        """data_status should return meaningful statistics."""
        store = ParquetStore(base_dir=tmp_data_dir / "parquet")
        store.write_options(sample_multi_day_chain, "NIFTY")

        status = store.data_status("NIFTY")
        assert status["symbol"] == "NIFTY"
        assert status["options_rows"] == len(sample_multi_day_chain)
        assert status["num_trading_days"] == 5
        assert status["options_date_range"] is not None
        assert status["options_date_range"][0] == date(2024, 1, 15)
        assert status["options_date_range"][1] == date(2024, 1, 19)

    def test_data_status_no_data(self, tmp_data_dir):
        """data_status with no data should return zeros."""
        store = ParquetStore(base_dir=tmp_data_dir / "parquet")
        status = store.data_status("BANKNIFTY")
        assert status["options_rows"] == 0
        assert status["options_date_range"] is None
        assert status["underlying_rows"] == 0
