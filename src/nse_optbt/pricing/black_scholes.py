"""Vectorized Black-Scholes pricing for European options (NSE style).

NSE options (NIFTY, BANKNIFTY, etc.) are EUROPEAN style -- no early exercise.
This module implements the standard Black-Scholes-Merton (1973) model with
continuous dividend yield adjustment (Merton, 1973).

Black-Scholes Formula
---------------------
For a European call:
    C = S * e^(-qT) * N(d1) - K * e^(-rT) * N(d2)

For a European put:
    P = K * e^(-rT) * N(-d2) - S * e^(-qT) * N(-d1)

where:
    d1 = [ln(S/K) + (r - q + sigma^2/2) * T] / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    S     = spot price of the underlying
    K     = strike price
    T     = time to expiry in years
    r     = risk-free interest rate (annualized, continuous compounding)
    sigma = volatility of the underlying (annualized)
    q     = continuous dividend yield
    N(.)  = cumulative standard normal distribution function

All functions are fully vectorized using numpy and accept both scalar and
array inputs.

References
----------
- Black, F. & Scholes, M. (1973). "The Pricing of Options and Corporate
  Liabilities." Journal of Political Economy, 81(3), 637-654.
- Merton, R.C. (1973). "Theory of Rational Option Pricing." Bell Journal
  of Economics and Management Science, 4(1), 141-183.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Helper: d1 and d2
# ---------------------------------------------------------------------------

def _d1(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Compute d1 of the Black-Scholes formula.

    d1 = [ln(S/K) + (r - q + sigma^2 / 2) * T] / (sigma * sqrt(T))

    Parameters
    ----------
    S : spot / underlying price
    K : strike price
    T : time to expiry in years
    r : risk-free rate (annualized)
    sigma : volatility (annualized)
    q : continuous dividend yield (default 0)

    Returns
    -------
    np.ndarray
        d1 values (same shape as broadcast of inputs).
    """
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    sqrt_T = np.sqrt(np.maximum(T, 0.0))
    denom = sigma * sqrt_T

    # Avoid division by zero -- will be masked out by edge-case handling
    safe_denom = np.where(denom > 0.0, denom, 1.0)

    numerator = np.log(S / np.where(K > 0, K, 1.0)) + (r - q + 0.5 * sigma ** 2) * T

    return np.where(denom > 0.0, numerator / safe_denom, 0.0)


def _d2(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Compute d2 of the Black-Scholes formula.

    d2 = d1 - sigma * sqrt(T)

    Parameters
    ----------
    S, K, T, r, sigma, q : see ``_d1``.

    Returns
    -------
    np.ndarray
        d2 values.
    """
    T = np.asarray(T, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)

    return _d1(S, K, T, r, sigma, q) - sigma * np.sqrt(np.maximum(T, 0.0))


# ---------------------------------------------------------------------------
# Core pricing
# ---------------------------------------------------------------------------

def bs_call(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Black-Scholes price for a European call option.

    C = S * e^{-qT} * N(d1) - K * e^{-rT} * N(d2)

    Parameters
    ----------
    S : float or array-like
        Spot / underlying price.
    K : float or array-like
        Strike price.
    T : float or array-like
        Time to expiry in years.
    r : float or array-like
        Risk-free interest rate (annualized, continuous compounding).
    sigma : float or array-like
        Volatility of the underlying (annualized).
    q : float or array-like, default 0
        Continuous dividend yield.

    Returns
    -------
    np.ndarray
        European call option prices.
    """
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    # --- Edge cases ---
    # Invalid inputs
    invalid = (S <= 0) | (K <= 0)

    # At expiry or zero vol -> intrinsic value
    at_expiry = (T <= 0) | (sigma <= 0)

    intrinsic = np.maximum(S - K, 0.0)

    # Standard BS calculation
    d1_val = _d1(S, K, T, r, sigma, q)
    d2_val = d1_val - sigma * np.sqrt(np.maximum(T, 0.0))

    price = (
        S * np.exp(-q * T) * norm.cdf(d1_val)
        - K * np.exp(-r * T) * norm.cdf(d2_val)
    )

    # Apply edge cases
    result = np.where(invalid, 0.0, np.where(at_expiry, intrinsic, price))

    return result


def bs_put(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Black-Scholes price for a European put option.

    P = K * e^{-rT} * N(-d2) - S * e^{-qT} * N(-d1)

    Parameters
    ----------
    S : float or array-like
        Spot / underlying price.
    K : float or array-like
        Strike price.
    T : float or array-like
        Time to expiry in years.
    r : float or array-like
        Risk-free interest rate (annualized, continuous compounding).
    sigma : float or array-like
        Volatility of the underlying (annualized).
    q : float or array-like, default 0
        Continuous dividend yield.

    Returns
    -------
    np.ndarray
        European put option prices.
    """
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    # --- Edge cases ---
    invalid = (S <= 0) | (K <= 0)
    at_expiry = (T <= 0) | (sigma <= 0)
    intrinsic = np.maximum(K - S, 0.0)

    # Standard BS calculation
    d1_val = _d1(S, K, T, r, sigma, q)
    d2_val = d1_val - sigma * np.sqrt(np.maximum(T, 0.0))

    price = (
        K * np.exp(-r * T) * norm.cdf(-d2_val)
        - S * np.exp(-q * T) * norm.cdf(-d1_val)
    )

    # Apply edge cases
    result = np.where(invalid, 0.0, np.where(at_expiry, intrinsic, price))

    return result


def bs_price(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
    option_type: str = "CE",
) -> np.ndarray:
    """Black-Scholes price for a European option.

    Dispatches to ``bs_call`` or ``bs_put`` based on *option_type*.

    Parameters
    ----------
    S : float or array-like
        Spot / underlying price.
    K : float or array-like
        Strike price.
    T : float or array-like
        Time to expiry in years.
    r : float or array-like
        Risk-free interest rate (annualized, continuous compounding).
    sigma : float or array-like
        Volatility of the underlying (annualized).
    q : float or array-like, default 0
        Continuous dividend yield.
    option_type : str, default ``'CE'``
        ``'CE'`` for call, ``'PE'`` for put.  Also accepts ``'C'`` / ``'P'``.

    Returns
    -------
    np.ndarray
        European option prices.

    Raises
    ------
    ValueError
        If *option_type* is not one of ``'CE'``, ``'PE'``, ``'C'``, ``'P'``.
    """
    ot = option_type.upper().strip()
    if ot in ("CE", "C", "CALL"):
        return bs_call(S, K, T, r, sigma, q)
    elif ot in ("PE", "P", "PUT"):
        return bs_put(S, K, T, r, sigma, q)
    else:
        raise ValueError(
            f"Unknown option_type '{option_type}'. Use 'CE' (call) or 'PE' (put)."
        )
