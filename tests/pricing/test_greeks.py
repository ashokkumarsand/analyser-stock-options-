"""Tests for Greeks computation."""
from __future__ import annotations

import pytest
import numpy as np

from nse_optbt.pricing.greeks import (
    delta,
    gamma,
    theta,
    vega,
    rho,
    compute_all_greeks,
)


# Standard parameters used across many tests
S = 100.0
K = 100.0
T = 0.5
r = 0.05
sigma = 0.20
q = 0.0


class TestDelta:
    """Test delta values."""

    def test_atm_call_delta_near_half(self):
        """ATM call delta should be approximately 0.5 (slightly above due to drift)."""
        d = float(delta(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="CE"))
        assert 0.45 < d < 0.65

    def test_atm_put_delta_near_minus_half(self):
        """ATM put delta should be approximately -0.5."""
        d = float(delta(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="PE"))
        assert -0.65 < d < -0.35

    def test_deep_itm_call_delta_near_one(self):
        """Deep ITM call (S >> K) delta should be close to 1."""
        d = float(delta(S=200, K=100, T=T, r=r, sigma=sigma, q=q, option_type="CE"))
        assert d > 0.95

    def test_deep_otm_call_delta_near_zero(self):
        """Deep OTM call (S << K) delta should be close to 0."""
        d = float(delta(S=50, K=100, T=T, r=r, sigma=sigma, q=q, option_type="CE"))
        assert d < 0.05

    def test_deep_itm_put_delta_near_minus_one(self):
        """Deep ITM put (K >> S) delta should be close to -1."""
        d = float(delta(S=50, K=100, T=T, r=r, sigma=sigma, q=q, option_type="PE"))
        assert d < -0.95

    def test_deep_otm_put_delta_near_zero(self):
        """Deep OTM put (S >> K) delta should be close to 0."""
        d = float(delta(S=200, K=100, T=T, r=r, sigma=sigma, q=q, option_type="PE"))
        assert d > -0.05

    def test_put_call_delta_parity(self):
        """Put-call parity for delta: put_delta = call_delta - exp(-qT)."""
        call_d = float(delta(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="CE"))
        put_d = float(delta(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="PE"))
        expected_diff = np.exp(-q * T)
        assert abs(put_d - (call_d - expected_diff)) < 1e-10

    def test_put_call_delta_parity_with_dividend(self):
        """Put-call parity for delta with dividend: put_delta = call_delta - exp(-qT)."""
        q_div = 0.02
        call_d = float(delta(S=S, K=K, T=T, r=r, sigma=sigma, q=q_div, option_type="CE"))
        put_d = float(delta(S=S, K=K, T=T, r=r, sigma=sigma, q=q_div, option_type="PE"))
        expected_diff = np.exp(-q_div * T)
        assert abs(put_d - (call_d - expected_diff)) < 1e-10


class TestGamma:
    """Test gamma values."""

    def test_gamma_positive_for_call(self):
        """Gamma should be positive for a call option."""
        g = float(gamma(S=S, K=K, T=T, r=r, sigma=sigma, q=q))
        assert g > 0

    def test_gamma_positive_for_put(self):
        """Gamma is the same for calls and puts (it is option-type independent)."""
        g = float(gamma(S=S, K=K, T=T, r=r, sigma=sigma, q=q))
        assert g > 0

    def test_gamma_highest_atm(self):
        """Gamma should be highest for ATM options."""
        g_atm = float(gamma(S=100, K=100, T=T, r=r, sigma=sigma, q=q))
        g_itm = float(gamma(S=120, K=100, T=T, r=r, sigma=sigma, q=q))
        g_otm = float(gamma(S=80, K=100, T=T, r=r, sigma=sigma, q=q))
        assert g_atm > g_itm
        assert g_atm > g_otm

    def test_gamma_increases_near_expiry(self):
        """ATM gamma should increase as time to expiry decreases."""
        g_far = float(gamma(S=S, K=K, T=1.0, r=r, sigma=sigma, q=q))
        g_near = float(gamma(S=S, K=K, T=0.05, r=r, sigma=sigma, q=q))
        assert g_near > g_far


class TestTheta:
    """Test theta values."""

    def test_theta_negative_for_long_call(self):
        """Theta should be negative for a long call (time decay hurts)."""
        t = float(theta(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="CE"))
        assert t < 0

    def test_theta_negative_for_long_put(self):
        """Theta should be negative for a long put (time decay hurts)."""
        t = float(theta(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="PE"))
        assert t < 0

    def test_theta_magnitude_increases_near_expiry(self):
        """ATM theta (daily) magnitude should increase as expiry approaches."""
        t_far = abs(float(theta(S=S, K=K, T=1.0, r=r, sigma=sigma, q=q, option_type="CE")))
        t_near = abs(float(theta(S=S, K=K, T=0.05, r=r, sigma=sigma, q=q, option_type="CE")))
        assert t_near > t_far

    def test_theta_is_per_calendar_day(self):
        """Theta should be reported per calendar day (annualized / 365)."""
        # For a 1-year ATM call: annualized theta / 365 should be small negative
        t = float(theta(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="CE"))
        # Theta per day for ATM option should be order of -0.01 to -0.1 for these params
        assert -1.0 < t < 0


class TestVega:
    """Test vega values."""

    def test_vega_positive_for_call(self):
        """Vega should be positive for a call option."""
        v = float(vega(S=S, K=K, T=T, r=r, sigma=sigma, q=q))
        assert v > 0

    def test_vega_positive_for_put(self):
        """Vega is the same for calls and puts."""
        v = float(vega(S=S, K=K, T=T, r=r, sigma=sigma, q=q))
        assert v > 0

    def test_vega_highest_atm(self):
        """Vega should be highest for ATM options."""
        v_atm = float(vega(S=100, K=100, T=T, r=r, sigma=sigma, q=q))
        v_itm = float(vega(S=130, K=100, T=T, r=r, sigma=sigma, q=q))
        v_otm = float(vega(S=70, K=100, T=T, r=r, sigma=sigma, q=q))
        assert v_atm > v_itm
        assert v_atm > v_otm

    def test_vega_is_per_1_pct_move(self):
        """Vega should be scaled per 1% vol move (divided by 100)."""
        v = float(vega(S=S, K=K, T=T, r=r, sigma=sigma, q=q))
        # For S=100, T=0.5, vega per 1% should be a few cents
        assert 0.01 < v < 1.0


class TestRho:
    """Test rho values."""

    def test_rho_positive_for_call(self):
        """Rho should be positive for a call option (higher rates benefit calls)."""
        r_val = float(rho(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="CE"))
        assert r_val > 0

    def test_rho_negative_for_put(self):
        """Rho should be negative for a put option (higher rates hurt puts)."""
        r_val = float(rho(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="PE"))
        assert r_val < 0


class TestComputeAllGreeks:
    """Test convenience function that computes all Greeks at once."""

    def test_returns_all_keys(self):
        """compute_all_greeks should return dict with delta, gamma, theta, vega, rho."""
        greeks = compute_all_greeks(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="CE")
        assert set(greeks.keys()) == {"delta", "gamma", "theta", "vega", "rho"}

    def test_matches_individual_calls(self):
        """Values from compute_all_greeks should match individual function calls."""
        greeks = compute_all_greeks(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="CE")
        assert abs(float(greeks["delta"]) - float(delta(S, K, T, r, sigma, q, "CE"))) < 1e-12
        assert abs(float(greeks["gamma"]) - float(gamma(S, K, T, r, sigma, q))) < 1e-12
        assert abs(float(greeks["theta"]) - float(theta(S, K, T, r, sigma, q, "CE"))) < 1e-12
        assert abs(float(greeks["vega"]) - float(vega(S, K, T, r, sigma, q))) < 1e-12
        assert abs(float(greeks["rho"]) - float(rho(S, K, T, r, sigma, q, "CE"))) < 1e-12

    def test_invalid_option_type_raises(self):
        """compute_all_greeks with invalid option_type should raise."""
        with pytest.raises(ValueError):
            compute_all_greeks(S=S, K=K, T=T, r=r, sigma=sigma, q=q, option_type="XX")
