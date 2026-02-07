"""Pricing engine for NSE European options.

Provides Black-Scholes pricing, Greeks computation, implied volatility
solving, and risk-free rate / dividend yield management.
"""

from __future__ import annotations

from nse_optbt.pricing.black_scholes import bs_call, bs_price, bs_put
from nse_optbt.pricing.greeks import (
    compute_all_greeks,
    delta,
    gamma,
    rho,
    theta,
    vega,
)
from nse_optbt.pricing.iv_solver import implied_volatility, iv_vectorized
from nse_optbt.pricing.risk_free_rate import get_dividend_yield, get_risk_free_rate

__all__ = [
    # Black-Scholes pricing
    "bs_price",
    "bs_call",
    "bs_put",
    # Greeks
    "delta",
    "gamma",
    "theta",
    "vega",
    "rho",
    "compute_all_greeks",
    # Implied volatility
    "implied_volatility",
    "iv_vectorized",
    # Rates
    "get_risk_free_rate",
    "get_dividend_yield",
]
