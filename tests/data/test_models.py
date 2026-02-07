"""Tests for data models."""
from datetime import date
from nse_optbt.data.models import OptionQuote, LotSizeEntry, ExpiryInfo, EnrichedOptionQuote

class TestOptionQuote:
    def test_create_quote(self):
        q = OptionQuote(
            date=date(2024, 1, 15), symbol="NIFTY", expiry_date=date(2024, 1, 25),
            strike=21800.0, option_type="CE", open=150.0, high=160.0, low=140.0,
            close=155.0, settle_price=155.0, volume=50000, oi=200000,
            contracts=5000, underlying_close=21800.0
        )
        assert q.symbol == "NIFTY"
        assert q.option_type == "CE"

    def test_quote_validation_invalid_option_type(self):
        """Option type must be CE or PE."""
        import pytest
        with pytest.raises(Exception):
            OptionQuote(
                date=date(2024, 1, 15), symbol="NIFTY", expiry_date=date(2024, 1, 25),
                strike=21800.0, option_type="XX", open=150.0, high=160.0, low=140.0,
                close=155.0, settle_price=155.0, volume=50000, oi=200000,
                contracts=5000, underlying_close=21800.0
            )

class TestLotSizeEntry:
    def test_create(self):
        e = LotSizeEntry(effective_date=date(2024, 1, 1), lot_size=50)
        assert e.lot_size == 50

class TestEnrichedOptionQuote:
    def test_enriched_has_greeks(self):
        q = EnrichedOptionQuote(
            date=date(2024, 1, 15), symbol="NIFTY", expiry_date=date(2024, 1, 25),
            strike=21800.0, option_type="CE", open=150.0, high=160.0, low=140.0,
            close=155.0, settle_price=155.0, volume=50000, oi=200000,
            contracts=5000, underlying_close=21800.0,
            iv=0.15, delta=0.5, gamma=0.001, theta=-5.0, vega=10.0, rho=2.0
        )
        assert q.iv == 0.15
        assert q.delta == 0.5
