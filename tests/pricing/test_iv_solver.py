"""Tests for implied volatility solver."""
from __future__ import annotations

import pytest
import numpy as np

from nse_optbt.pricing.iv_solver import implied_volatility, iv_vectorized
from nse_optbt.pricing.black_scholes import bs_call, bs_put, bs_price


class TestIVRoundTrip:
    """Test that computing a price from known vol, then recovering vol, gives back the original."""

    def test_atm_call_roundtrip(self):
        """ATM call: known vol -> price -> recover vol (within 1e-4)."""
        S, K, T, r, q = 100.0, 100.0, 1.0, 0.05, 0.0
        known_vol = 0.20
        price = float(bs_call(S=S, K=K, T=T, r=r, sigma=known_vol, q=q))
        recovered_vol = implied_volatility(
            price=price, S=S, K=K, T=T, r=r, q=q, option_type="CE"
        )
        assert abs(recovered_vol - known_vol) < 1e-4

    def test_atm_put_roundtrip(self):
        """ATM put: known vol -> price -> recover vol."""
        S, K, T, r, q = 100.0, 100.0, 0.5, 0.05, 0.0
        known_vol = 0.25
        price = float(bs_put(S=S, K=K, T=T, r=r, sigma=known_vol, q=q))
        recovered_vol = implied_volatility(
            price=price, S=S, K=K, T=T, r=r, q=q, option_type="PE"
        )
        assert abs(recovered_vol - known_vol) < 1e-4

    def test_otm_call_roundtrip(self):
        """OTM call round-trip."""
        S, K, T, r, q = 21800.0, 22000.0, 30/365, 0.065, 0.012
        known_vol = 0.15
        price = float(bs_call(S=S, K=K, T=T, r=r, sigma=known_vol, q=q))
        recovered_vol = implied_volatility(
            price=price, S=S, K=K, T=T, r=r, q=q, option_type="CE"
        )
        assert abs(recovered_vol - known_vol) < 1e-4

    def test_itm_put_roundtrip(self):
        """ITM put round-trip."""
        S, K, T, r, q = 21800.0, 22200.0, 45/365, 0.065, 0.012
        known_vol = 0.18
        price = float(bs_put(S=S, K=K, T=T, r=r, sigma=known_vol, q=q))
        recovered_vol = implied_volatility(
            price=price, S=S, K=K, T=T, r=r, q=q, option_type="PE"
        )
        assert abs(recovered_vol - known_vol) < 1e-3

    def test_high_vol_roundtrip(self):
        """High volatility (0.8) round-trip should still converge."""
        S, K, T, r, q = 100.0, 100.0, 0.25, 0.05, 0.0
        known_vol = 0.80
        price = float(bs_call(S=S, K=K, T=T, r=r, sigma=known_vol, q=q))
        recovered_vol = implied_volatility(
            price=price, S=S, K=K, T=T, r=r, q=q, option_type="CE"
        )
        assert abs(recovered_vol - known_vol) < 1e-3


class TestIVEdgeCases:
    """Test IV solver edge cases."""

    def test_price_below_intrinsic_returns_nan(self):
        """Price below (European) intrinsic should return NaN."""
        # For a call, intrinsic = max(S*exp(-qT) - K*exp(-rT), 0)
        # S=110, K=100, T=1, r=0.05 -> intrinsic ~ 110 - 100*exp(-0.05) ~ 14.88
        # A price of 5 is below intrinsic
        result = implied_volatility(
            price=5.0, S=110.0, K=100.0, T=1.0, r=0.05, q=0.0, option_type="CE"
        )
        assert np.isnan(result)

    def test_zero_time_returns_nan(self):
        """T=0 should return NaN (no time value, IV undefined)."""
        result = implied_volatility(
            price=10.0, S=110.0, K=100.0, T=0.0, r=0.05, q=0.0, option_type="CE"
        )
        assert np.isnan(result)

    def test_negative_price_returns_nan(self):
        """Negative option price should return NaN."""
        result = implied_volatility(
            price=-5.0, S=100.0, K=100.0, T=0.5, r=0.05, q=0.0, option_type="CE"
        )
        assert np.isnan(result)

    def test_zero_price_returns_nan(self):
        """Zero price should return NaN."""
        result = implied_volatility(
            price=0.0, S=100.0, K=100.0, T=0.5, r=0.05, q=0.0, option_type="CE"
        )
        assert np.isnan(result)

    def test_nan_price_returns_nan(self):
        """NaN price should return NaN."""
        result = implied_volatility(
            price=np.nan, S=100.0, K=100.0, T=0.5, r=0.05, q=0.0, option_type="CE"
        )
        assert np.isnan(result)


class TestIVVectorized:
    """Test vectorized IV solver works on arrays."""

    def test_array_of_prices(self):
        """iv_vectorized should return an array of IVs for an array of prices."""
        S, K, T, r, q = 100.0, 100.0, 0.5, 0.05, 0.0
        known_vols = np.array([0.10, 0.15, 0.20, 0.25, 0.30])
        prices = np.array([
            float(bs_call(S=S, K=K, T=T, r=r, sigma=v, q=q))
            for v in known_vols
        ])
        recovered = iv_vectorized(
            prices=prices, S=S, K=K, T=T, r=r, q=q, option_type="CE"
        )
        assert isinstance(recovered, np.ndarray)
        assert recovered.shape == known_vols.shape
        np.testing.assert_allclose(recovered, known_vols, atol=1e-3)

    def test_array_with_mixed_valid_invalid(self):
        """iv_vectorized should handle a mix of valid and invalid prices."""
        S, K, T, r, q = 100.0, 100.0, 0.5, 0.05, 0.0
        valid_price = float(bs_call(S=S, K=K, T=T, r=r, sigma=0.2, q=q))
        prices = np.array([valid_price, -5.0, 0.0, valid_price])
        recovered = iv_vectorized(
            prices=prices, S=S, K=K, T=T, r=r, q=q, option_type="CE"
        )
        assert not np.isnan(recovered[0])
        assert np.isnan(recovered[1])
        assert np.isnan(recovered[2])
        assert not np.isnan(recovered[3])

    def test_vectorized_matches_scalar(self):
        """Vectorized result should match individual scalar calls."""
        S, K, T, r, q = 21800.0, 21800.0, 30/365, 0.065, 0.012
        known_vol = 0.15
        price = float(bs_call(S=S, K=K, T=T, r=r, sigma=known_vol, q=q))

        scalar_result = implied_volatility(
            price=price, S=S, K=K, T=T, r=r, q=q, option_type="CE"
        )
        vec_result = iv_vectorized(
            prices=np.array([price]), S=S, K=K, T=T, r=r, q=q, option_type="CE"
        )
        assert abs(float(vec_result[0]) - float(scalar_result)) < 1e-6
