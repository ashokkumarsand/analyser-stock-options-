"""Tests for Black-Scholes pricing functions."""
from __future__ import annotations

import pytest
import numpy as np

from nse_optbt.pricing.black_scholes import bs_call, bs_put, bs_price


class TestBSCallKnownValues:
    """Test BS call pricing against known analytical values."""

    def test_atm_call_textbook_value(self):
        """ATM call: S=100, K=100, T=1, r=0.05, sigma=0.2 -> ~10.45."""
        price = float(bs_call(S=100, K=100, T=1.0, r=0.05, sigma=0.2))
        # The known BS price for these parameters is approximately 10.4506
        assert abs(price - 10.4506) < 0.01

    def test_deep_itm_call_approximately_s_minus_k_discounted(self):
        """Deep ITM call should be approximately S - K*exp(-rT)."""
        S, K, T, r, sigma = 200, 100, 1.0, 0.05, 0.2
        price = float(bs_call(S=S, K=K, T=T, r=r, sigma=sigma))
        lower_bound = S - K * np.exp(-r * T)
        assert price >= lower_bound - 0.01
        # Should be very close to intrinsic for deep ITM
        assert abs(price - lower_bound) < 2.0

    def test_otm_call_positive_for_positive_T(self):
        """OTM call should have value > 0 when T > 0."""
        price = float(bs_call(S=100, K=120, T=0.5, r=0.05, sigma=0.2))
        assert price > 0

    def test_otm_call_increases_with_volatility(self):
        """Higher vol should produce higher OTM call price."""
        price_low_vol = float(bs_call(S=100, K=110, T=0.5, r=0.05, sigma=0.15))
        price_high_vol = float(bs_call(S=100, K=110, T=0.5, r=0.05, sigma=0.30))
        assert price_high_vol > price_low_vol


class TestBSPutKnownValues:
    """Test BS put pricing against known values."""

    def test_atm_put_textbook_value(self):
        """ATM put: S=100, K=100, T=1, r=0.05, sigma=0.2 -> ~5.57."""
        price = float(bs_put(S=100, K=100, T=1.0, r=0.05, sigma=0.2))
        # Known value: ~5.5735
        assert abs(price - 5.5735) < 0.01

    def test_deep_itm_put(self):
        """Deep ITM put (S << K) should be approximately K*exp(-rT) - S."""
        S, K, T, r, sigma = 50, 100, 1.0, 0.05, 0.2
        price = float(bs_put(S=S, K=K, T=T, r=r, sigma=sigma))
        lower_bound = K * np.exp(-r * T) - S
        assert price >= lower_bound - 0.01


class TestPutCallParity:
    """Test that put-call parity holds: C - P = S*exp(-qT) - K*exp(-rT)."""

    def test_parity_no_dividend(self):
        """Put-call parity: C - P = S - K*exp(-rT) when q=0."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        C = float(bs_call(S=S, K=K, T=T, r=r, sigma=sigma, q=0))
        P = float(bs_put(S=S, K=K, T=T, r=r, sigma=sigma, q=0))
        expected = S - K * np.exp(-r * T)
        assert abs((C - P) - expected) < 1e-10

    def test_parity_with_dividend(self):
        """Put-call parity with dividend yield: C - P = S*exp(-qT) - K*exp(-rT)."""
        S, K, T, r, sigma, q = 100, 105, 0.5, 0.06, 0.25, 0.02
        C = float(bs_call(S=S, K=K, T=T, r=r, sigma=sigma, q=q))
        P = float(bs_put(S=S, K=K, T=T, r=r, sigma=sigma, q=q))
        expected = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert abs((C - P) - expected) < 1e-10

    def test_parity_otm_options(self):
        """Put-call parity should hold for OTM options too."""
        S, K, T, r, sigma = 21800, 22000, 30/365, 0.065, 0.15
        C = float(bs_call(S=S, K=K, T=T, r=r, sigma=sigma))
        P = float(bs_put(S=S, K=K, T=T, r=r, sigma=sigma))
        expected = S - K * np.exp(-r * T)
        assert abs((C - P) - expected) < 1e-6


class TestBSAtExpiry:
    """Test that at expiry (T=0), options return intrinsic value."""

    def test_itm_call_at_expiry(self):
        """ITM call at expiry returns S - K."""
        price = float(bs_call(S=110, K=100, T=0, r=0.05, sigma=0.2))
        assert abs(price - 10.0) < 1e-10

    def test_otm_call_at_expiry(self):
        """OTM call at expiry returns 0."""
        price = float(bs_call(S=90, K=100, T=0, r=0.05, sigma=0.2))
        assert abs(price) < 1e-10

    def test_itm_put_at_expiry(self):
        """ITM put at expiry returns K - S."""
        price = float(bs_put(S=90, K=100, T=0, r=0.05, sigma=0.2))
        assert abs(price - 10.0) < 1e-10

    def test_otm_put_at_expiry(self):
        """OTM put at expiry returns 0."""
        price = float(bs_put(S=110, K=100, T=0, r=0.05, sigma=0.2))
        assert abs(price) < 1e-10


class TestBSVectorized:
    """Test that array inputs produce array outputs."""

    def test_array_spot_prices(self):
        """bs_call with array of spot prices should return an array."""
        spots = np.array([90, 100, 110, 120])
        prices = bs_call(S=spots, K=100, T=0.5, r=0.05, sigma=0.2)
        assert isinstance(prices, np.ndarray)
        assert prices.shape == spots.shape
        # Prices should increase as spot increases (for calls)
        assert all(prices[i] <= prices[i+1] for i in range(len(prices)-1))

    def test_array_strikes(self):
        """bs_call with array of strikes should return an array."""
        strikes = np.array([90, 100, 110, 120])
        prices = bs_call(S=100, K=strikes, T=0.5, r=0.05, sigma=0.2)
        assert isinstance(prices, np.ndarray)
        assert prices.shape == strikes.shape
        # Prices should decrease as strike increases (for calls)
        assert all(prices[i] >= prices[i+1] for i in range(len(prices)-1))

    def test_array_volatilities(self):
        """bs_call with array of volatilities should return an array."""
        vols = np.array([0.10, 0.20, 0.30, 0.50])
        prices = bs_call(S=100, K=100, T=1.0, r=0.05, sigma=vols)
        assert isinstance(prices, np.ndarray)
        assert prices.shape == vols.shape
        # ATM prices should increase with volatility
        assert all(prices[i] <= prices[i+1] for i in range(len(prices)-1))


class TestBSPriceDispatch:
    """Test bs_price dispatches correctly to bs_call and bs_put."""

    def test_dispatch_call(self):
        """bs_price with option_type='CE' should match bs_call."""
        c1 = float(bs_price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, option_type="CE"))
        c2 = float(bs_call(S=100, K=100, T=1.0, r=0.05, sigma=0.2))
        assert abs(c1 - c2) < 1e-12

    def test_dispatch_put(self):
        """bs_price with option_type='PE' should match bs_put."""
        p1 = float(bs_price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, option_type="PE"))
        p2 = float(bs_put(S=100, K=100, T=1.0, r=0.05, sigma=0.2))
        assert abs(p1 - p2) < 1e-12

    def test_dispatch_invalid_raises(self):
        """bs_price with an invalid option_type should raise ValueError."""
        with pytest.raises(ValueError):
            bs_price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, option_type="XX")
