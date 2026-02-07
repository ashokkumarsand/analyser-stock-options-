"""Vectorized Greeks computation for European options (Black-Scholes model).

All Greeks are derived analytically from the Black-Scholes-Merton (1973)
formula.  NSE options are European style, so these closed-form expressions
are exact.

Greek Formulas (with continuous dividend yield q)
-------------------------------------------------

**Delta** -- sensitivity of option price to spot price change:
    Call: delta_C = e^{-qT} * N(d1)
    Put:  delta_P = -e^{-qT} * N(-d1)  =  e^{-qT} * [N(d1) - 1]

**Gamma** -- sensitivity of delta to spot price change (same for call & put):
    gamma = e^{-qT} * n(d1) / (S * sigma * sqrt(T))

    where n(.) is the standard normal PDF.

**Theta** -- sensitivity of option price to passage of time:
    Call: theta_C = -(S * sigma * e^{-qT} * n(d1)) / (2 * sqrt(T))
                    - r * K * e^{-rT} * N(d2)
                    + q * S * e^{-qT} * N(d1)
    Put:  theta_P = -(S * sigma * e^{-qT} * n(d1)) / (2 * sqrt(T))
                    + r * K * e^{-rT} * N(-d2)
                    - q * S * e^{-qT} * N(-d1)

    Returned **per calendar day** (divided by 365).

**Vega** -- sensitivity of option price to volatility change
           (same for call & put):
    vega = S * e^{-qT} * sqrt(T) * n(d1)

    Returned **per 1% move** in volatility (divided by 100).

**Rho** -- sensitivity of option price to interest rate change:
    Call: rho_C = K * T * e^{-rT} * N(d2)
    Put:  rho_P = -K * T * e^{-rT} * N(-d2)

    Returned per 1% move in rate (divided by 100).

References
----------
- Hull, J.C. "Options, Futures, and Other Derivatives", Ch. 19.
- Black, F. & Scholes, M. (1973).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from nse_optbt.pricing.black_scholes import _d1, _d2


# ---------------------------------------------------------------------------
# Delta
# ---------------------------------------------------------------------------

def delta(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
    option_type: str = "CE",
) -> np.ndarray:
    """Compute Black-Scholes delta.

    Call delta = e^{-qT} * N(d1)
    Put  delta = e^{-qT} * (N(d1) - 1)

    Parameters
    ----------
    S : spot price
    K : strike price
    T : time to expiry in years
    r : risk-free rate
    sigma : volatility
    q : dividend yield (default 0)
    option_type : 'CE' or 'PE'

    Returns
    -------
    np.ndarray
        Delta values.
    """
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    # Edge case: at expiry or zero vol
    at_expiry = (T <= 0) | (sigma <= 0)

    d1_val = _d1(S, K, T, r, sigma, q)
    discount_q = np.exp(-q * T)

    ot = option_type.upper().strip()
    if ot in ("CE", "C", "CALL"):
        result = discount_q * norm.cdf(d1_val)
        # At expiry: 1 if ITM, 0 if OTM, ~0.5 if ATM
        expiry_val = np.where(S > K, 1.0, np.where(S == K, 0.5, 0.0))
    elif ot in ("PE", "P", "PUT"):
        result = discount_q * (norm.cdf(d1_val) - 1.0)
        expiry_val = np.where(S < K, -1.0, np.where(S == K, -0.5, 0.0))
    else:
        raise ValueError(
            f"Unknown option_type '{option_type}'. Use 'CE' or 'PE'."
        )

    return np.where(at_expiry, expiry_val, result)


# ---------------------------------------------------------------------------
# Gamma
# ---------------------------------------------------------------------------

def gamma(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Compute Black-Scholes gamma (same for calls and puts).

    gamma = e^{-qT} * n(d1) / (S * sigma * sqrt(T))

    Parameters
    ----------
    S, K, T, r, sigma, q : see ``delta``.

    Returns
    -------
    np.ndarray
        Gamma values.
    """
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    at_expiry = (T <= 0) | (sigma <= 0) | (S <= 0)

    sqrt_T = np.sqrt(np.maximum(T, 0.0))
    denom = S * sigma * sqrt_T
    safe_denom = np.where(denom > 0, denom, 1.0)

    d1_val = _d1(S, K, T, r, sigma, q)
    discount_q = np.exp(-q * T)

    result = discount_q * norm.pdf(d1_val) / safe_denom

    # At expiry gamma is 0 (or theoretically infinite at ATM, but 0 is safer
    # for numerical purposes in backtesting).
    return np.where(at_expiry, 0.0, result)


# ---------------------------------------------------------------------------
# Theta
# ---------------------------------------------------------------------------

def theta(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
    option_type: str = "CE",
) -> np.ndarray:
    """Compute Black-Scholes theta (per calendar day).

    Call theta (annualized):
        theta_C = -(S * sigma * e^{-qT} * n(d1)) / (2 * sqrt(T))
                  - r * K * e^{-rT} * N(d2)
                  + q * S * e^{-qT} * N(d1)

    Put theta (annualized):
        theta_P = -(S * sigma * e^{-qT} * n(d1)) / (2 * sqrt(T))
                  + r * K * e^{-rT} * N(-d2)
                  - q * S * e^{-qT} * N(-d1)

    Returned value is **per calendar day** (annualized theta / 365).

    Parameters
    ----------
    S, K, T, r, sigma, q, option_type : see ``delta``.

    Returns
    -------
    np.ndarray
        Theta values (typically negative for long options).
    """
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    at_expiry = (T <= 0) | (sigma <= 0)

    d1_val = _d1(S, K, T, r, sigma, q)
    d2_val = d1_val - sigma * np.sqrt(np.maximum(T, 0.0))

    discount_q = np.exp(-q * T)
    discount_r = np.exp(-r * T)
    sqrt_T = np.sqrt(np.maximum(T, 1e-16))  # avoid division by zero

    # Common term (always negative contribution for long options)
    common = -(S * sigma * discount_q * norm.pdf(d1_val)) / (2.0 * sqrt_T)

    ot = option_type.upper().strip()
    if ot in ("CE", "C", "CALL"):
        annual_theta = (
            common
            - r * K * discount_r * norm.cdf(d2_val)
            + q * S * discount_q * norm.cdf(d1_val)
        )
    elif ot in ("PE", "P", "PUT"):
        annual_theta = (
            common
            + r * K * discount_r * norm.cdf(-d2_val)
            - q * S * discount_q * norm.cdf(-d1_val)
        )
    else:
        raise ValueError(
            f"Unknown option_type '{option_type}'. Use 'CE' or 'PE'."
        )

    # Convert annualized theta to per-calendar-day
    daily_theta = annual_theta / 365.0

    return np.where(at_expiry, 0.0, daily_theta)


# ---------------------------------------------------------------------------
# Vega
# ---------------------------------------------------------------------------

def vega(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Compute Black-Scholes vega (per 1% volatility move).

    vega (annualized) = S * e^{-qT} * sqrt(T) * n(d1)

    Returned value is **per 1% move** in volatility (divided by 100).
    Same for calls and puts.

    Parameters
    ----------
    S, K, T, r, sigma, q : see ``delta``.

    Returns
    -------
    np.ndarray
        Vega values (per 1% vol move).
    """
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    at_expiry = (T <= 0) | (sigma <= 0)

    d1_val = _d1(S, K, T, r, sigma, q)
    discount_q = np.exp(-q * T)
    sqrt_T = np.sqrt(np.maximum(T, 0.0))

    # Full (1-point, i.e. 100%) vega, then scale to per-1% move
    full_vega = S * discount_q * sqrt_T * norm.pdf(d1_val)
    result = full_vega / 100.0

    return np.where(at_expiry, 0.0, result)


# ---------------------------------------------------------------------------
# Rho
# ---------------------------------------------------------------------------

def rho(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
    option_type: str = "CE",
) -> np.ndarray:
    """Compute Black-Scholes rho (per 1% rate move).

    Call: rho_C = K * T * e^{-rT} * N(d2)   (/ 100)
    Put:  rho_P = -K * T * e^{-rT} * N(-d2)  (/ 100)

    Returned value is **per 1% move** in the risk-free rate.

    Parameters
    ----------
    S, K, T, r, sigma, q, option_type : see ``delta``.

    Returns
    -------
    np.ndarray
        Rho values (per 1% rate move).
    """
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    at_expiry = (T <= 0) | (sigma <= 0)

    d2_val = _d2(S, K, T, r, sigma, q)
    discount_r = np.exp(-r * T)

    ot = option_type.upper().strip()
    if ot in ("CE", "C", "CALL"):
        full_rho = K * T * discount_r * norm.cdf(d2_val)
    elif ot in ("PE", "P", "PUT"):
        full_rho = -K * T * discount_r * norm.cdf(-d2_val)
    else:
        raise ValueError(
            f"Unknown option_type '{option_type}'. Use 'CE' or 'PE'."
        )

    result = full_rho / 100.0

    return np.where(at_expiry, 0.0, result)


# ---------------------------------------------------------------------------
# Convenience: compute all Greeks at once
# ---------------------------------------------------------------------------

def compute_all_greeks(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
    option_type: str = "CE",
) -> dict[str, np.ndarray]:
    """Compute all Greeks for a European option in a single call.

    This is slightly more efficient than calling each Greek function
    individually because intermediate values (d1, d2, etc.) are shared.
    However, for clarity, this delegates to the individual functions.

    Parameters
    ----------
    S, K, T, r, sigma, q, option_type : see ``delta``.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with keys ``'delta'``, ``'gamma'``, ``'theta'``,
        ``'vega'``, ``'rho'``.
    """
    return {
        "delta": delta(S, K, T, r, sigma, q, option_type),
        "gamma": gamma(S, K, T, r, sigma, q),
        "theta": theta(S, K, T, r, sigma, q, option_type),
        "vega": vega(S, K, T, r, sigma, q),
        "rho": rho(S, K, T, r, sigma, q, option_type),
    }
