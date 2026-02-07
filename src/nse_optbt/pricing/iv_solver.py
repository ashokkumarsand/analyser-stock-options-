"""Implied volatility solver for European options.

Recovers the implied volatility (IV) from observed option prices by
numerically inverting the Black-Scholes formula.

Algorithm
---------
1. **Initial guess** -- Brenner-Subrahmanyam (1988) approximation:

       sigma_0 = sqrt(2 * pi / T) * C / S

   where C is the option mid-price and S is the spot price.  This gives a
   remarkably good first estimate for near-the-money options.

2. **Newton-Raphson** with analytical vega as the derivative.  Converges
   quadratically for well-behaved inputs (typically 3-6 iterations).

3. **Fallback to Brent's method** (``scipy.optimize.brentq``) when
   Newton-Raphson fails to converge (e.g., deep ITM/OTM, near-zero vega).
   Brent is bracketed and guaranteed to converge.

Edge Cases
----------
- price <= 0 -> NaN
- price < intrinsic value -> NaN (arbitrage / bad data)
- T <= 0 -> NaN
- Deep ITM / OTM -> wider Brent bounds [1e-4, 10.0]

References
----------
- Brenner, M. & Subrahmanyam, M. (1988). "A Simple Formula to Compute the
  Implied Standard Deviation." Financial Analysts Journal, 44(5), 80-83.
- Manaster, S. & Koehler, G. (1982). "The Calculation of Implied Variances
  from the Black-Scholes Model." Journal of Finance, 37(1), 227-230.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import brentq

from nse_optbt.pricing.black_scholes import bs_price


# ---------------------------------------------------------------------------
# Configuration defaults (can be overridden from config/default.toml)
# ---------------------------------------------------------------------------

_MAX_ITERATIONS: int = 100
_TOLERANCE: float = 1e-6

# Brent search bounds for IV
_IV_LOWER: float = 1e-4   # 0.01% vol floor
_IV_UPPER: float = 10.0   # 1000% vol ceiling (handles crazy situations)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _intrinsic_value(
    S: float | np.ndarray,
    K: float | np.ndarray,
    r: float | np.ndarray,
    T: float | np.ndarray,
    q: float | np.ndarray,
    option_type: str,
) -> np.ndarray:
    """Compute the intrinsic value (lower bound) of a European option.

    For a European call:  max(S * e^{-qT} - K * e^{-rT}, 0)
    For a European put:   max(K * e^{-rT} - S * e^{-qT}, 0)

    Using discounted intrinsic for European options to avoid false NaN on
    deep ITM options where market price may be below American intrinsic.
    """
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    fwd_S = S * np.exp(-q * T)
    pv_K = K * np.exp(-r * T)

    ot = option_type.upper().strip()
    if ot in ("CE", "C", "CALL"):
        return np.maximum(fwd_S - pv_K, 0.0)
    elif ot in ("PE", "P", "PUT"):
        return np.maximum(pv_K - fwd_S, 0.0)
    else:
        raise ValueError(f"Unknown option_type '{option_type}'.")


def _brenner_subrahmanyam_guess(
    price: float | np.ndarray,
    S: float | np.ndarray,
    T: float | np.ndarray,
) -> np.ndarray:
    """Brenner-Subrahmanyam (1988) initial IV estimate.

    sigma_0 = sqrt(2 * pi / T) * price / S

    Clipped to [0.01, 5.0] to keep Newton-Raphson stable.
    """
    price = np.asarray(price, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)

    safe_S = np.where(S > 0, S, 1.0)
    safe_T = np.where(T > 0, T, 1.0)

    guess = np.sqrt(2.0 * np.pi / safe_T) * price / safe_S

    return np.clip(guess, 0.01, 5.0)


def _bs_vega_raw(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray,
) -> np.ndarray:
    """Full (un-scaled) Black-Scholes vega for Newton-Raphson.

    vega = S * e^{-qT} * sqrt(T) * n(d1)

    This is the derivative of option price w.r.t. sigma (not the
    per-1%-move version from greeks.py).
    """
    from scipy.stats import norm as _norm

    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    sqrt_T = np.sqrt(np.maximum(T, 0.0))
    denom = sigma * sqrt_T
    safe_denom = np.where(denom > 0, denom, 1.0)

    d1 = (np.log(S / np.where(K > 0, K, 1.0)) + (r - q + 0.5 * sigma ** 2) * T) / safe_denom
    d1 = np.where(denom > 0, d1, 0.0)

    return S * np.exp(-q * T) * sqrt_T * _norm.pdf(d1)


# ---------------------------------------------------------------------------
# Scalar solver (used as fallback per-element)
# ---------------------------------------------------------------------------

def _solve_iv_scalar(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    option_type: str,
) -> float:
    """Solve IV for a single option using Newton-Raphson + Brent fallback.

    Returns
    -------
    float
        Implied volatility, or ``NaN`` if unsolvable.
    """
    # Quick sanity checks
    if np.isnan(price) or price <= 0.0:
        return np.nan
    if T <= 0.0 or S <= 0.0 or K <= 0.0:
        return np.nan

    intrinsic = float(
        _intrinsic_value(S, K, r, T, q, option_type)
    )

    if price < intrinsic - _TOLERANCE:
        # Price below intrinsic -> no valid IV (arbitrage / bad data)
        return np.nan

    # Upper bound: for a call, price < S; for a put, price < K * e^{-rT}
    ot = option_type.upper().strip()
    if ot in ("CE", "C", "CALL"):
        upper_bound = S * np.exp(-q * T)
    else:
        upper_bound = K * np.exp(-r * T)

    if price > upper_bound + _TOLERANCE:
        return np.nan

    # --- Newton-Raphson ---
    sigma = float(_brenner_subrahmanyam_guess(price, S, T))

    for _ in range(_MAX_ITERATIONS):
        bs_val = float(bs_price(S, K, T, r, sigma, q, option_type))
        diff = bs_val - price

        if abs(diff) < _TOLERANCE:
            return sigma

        v = float(_bs_vega_raw(S, K, T, r, sigma, q))
        if v < 1e-12:
            # Vega too small -- Newton step would be huge; bail to Brent
            break

        sigma -= diff / v

        # Keep sigma in reasonable range
        if sigma <= 0.0:
            sigma = _IV_LOWER
        elif sigma > _IV_UPPER:
            break  # out of range, try Brent

    # --- Brent fallback ---
    def objective(sig: float) -> float:
        return float(bs_price(S, K, T, r, sig, q, option_type)) - price

    try:
        # Check that bounds bracket the root
        f_lo = objective(_IV_LOWER)
        f_hi = objective(_IV_UPPER)
        if f_lo * f_hi > 0:
            # No bracket -> try tighter upper bound
            # This can happen if price equals intrinsic almost exactly
            return np.nan
        iv = brentq(objective, _IV_LOWER, _IV_UPPER, xtol=_TOLERANCE, maxiter=_MAX_ITERATIONS)
        return iv
    except (ValueError, RuntimeError):
        return np.nan


# ---------------------------------------------------------------------------
# Public: scalar-friendly solver
# ---------------------------------------------------------------------------

def implied_volatility(
    price: float | np.ndarray,
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    q: float | np.ndarray = 0.0,
    option_type: str = "CE",
) -> float | np.ndarray:
    """Compute implied volatility from an observed option price.

    Uses Newton-Raphson with analytical vega, falling back to Brent's
    method if Newton fails.  Returns ``NaN`` for unsolvable cases.

    Parameters
    ----------
    price : float or array-like
        Observed market price of the option.
    S : float or array-like
        Spot / underlying price.
    K : float or array-like
        Strike price.
    T : float or array-like
        Time to expiry in years.
    r : float or array-like
        Risk-free interest rate (annualized).
    q : float or array-like, default 0
        Continuous dividend yield.
    option_type : str, default ``'CE'``
        ``'CE'`` for call, ``'PE'`` for put.

    Returns
    -------
    float or np.ndarray
        Implied volatility.  NaN where the solver cannot converge.

    Examples
    --------
    >>> implied_volatility(price=150.0, S=22000, K=22000, T=30/365,
    ...                    r=0.065, q=0.012, option_type='CE')
    0.11...  # approximately 11% IV
    """
    price_arr = np.asarray(price, dtype=np.float64)

    # Scalar fast path
    if price_arr.ndim == 0:
        return _solve_iv_scalar(
            float(price_arr), float(S), float(K), float(T),
            float(r), float(q), option_type,
        )

    # Array path -- delegate to iv_vectorized
    return iv_vectorized(price_arr, S, K, T, r, q, option_type)


# ---------------------------------------------------------------------------
# Public: vectorized solver
# ---------------------------------------------------------------------------

def iv_vectorized(
    prices: np.ndarray,
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    q: float | np.ndarray = 0.0,
    option_type: str = "CE",
) -> np.ndarray:
    """Vectorized implied volatility solver.

    First attempts a batched Newton-Raphson across the whole array.
    Elements that fail to converge are individually solved via the scalar
    Newton + Brent fallback.

    Parameters
    ----------
    prices : np.ndarray
        Array of observed market prices.
    S, K, T, r, q : float or np.ndarray
        Black-Scholes parameters (broadcast to ``prices`` shape).
    option_type : str, default ``'CE'``
        ``'CE'`` or ``'PE'``.

    Returns
    -------
    np.ndarray
        Implied volatilities (same shape as ``prices``).
    """
    prices = np.asarray(prices, dtype=np.float64)
    S_arr = np.broadcast_to(np.asarray(S, dtype=np.float64), prices.shape).copy()
    K_arr = np.broadcast_to(np.asarray(K, dtype=np.float64), prices.shape).copy()
    T_arr = np.broadcast_to(np.asarray(T, dtype=np.float64), prices.shape).copy()
    r_arr = np.broadcast_to(np.asarray(r, dtype=np.float64), prices.shape).copy()
    q_arr = np.broadcast_to(np.asarray(q, dtype=np.float64), prices.shape).copy()

    n = prices.size
    flat_prices = prices.ravel()
    flat_S = S_arr.ravel()
    flat_K = K_arr.ravel()
    flat_T = T_arr.ravel()
    flat_r = r_arr.ravel()
    flat_q = q_arr.ravel()

    # Pre-filter obviously invalid entries
    intrinsic = _intrinsic_value(flat_S, flat_K, flat_r, flat_T, flat_q, option_type)
    valid = (
        (flat_prices > 0)
        & (flat_T > 0)
        & (flat_S > 0)
        & (flat_K > 0)
        & ~np.isnan(flat_prices)
        & (flat_prices >= intrinsic - _TOLERANCE)
    )

    # Output array
    result = np.full(n, np.nan, dtype=np.float64)

    if not np.any(valid):
        return result.reshape(prices.shape)

    # --- Batched Newton-Raphson on valid subset ---
    idx_valid = np.where(valid)[0]

    vS = flat_S[idx_valid]
    vK = flat_K[idx_valid]
    vT = flat_T[idx_valid]
    vr = flat_r[idx_valid]
    vq = flat_q[idx_valid]
    vP = flat_prices[idx_valid]

    sigma = _brenner_subrahmanyam_guess(vP, vS, vT).copy()
    converged = np.zeros(len(idx_valid), dtype=bool)

    for _iteration in range(_MAX_ITERATIONS):
        if np.all(converged):
            break

        mask = ~converged
        bs_val = bs_price(vS[mask], vK[mask], vT[mask], vr[mask], sigma[mask], vq[mask], option_type)
        diff = bs_val - vP[mask]

        # Check convergence
        newly_converged = np.abs(diff) < _TOLERANCE
        converged_indices = np.where(mask)[0][newly_converged]
        converged[converged_indices] = True

        # Vega for Newton step
        v = _bs_vega_raw(vS[mask], vK[mask], vT[mask], vr[mask], sigma[mask], vq[mask])
        good_vega = v > 1e-12

        # Update sigma where vega is usable and not yet converged
        update_mask_local = (~newly_converged) & good_vega
        if np.any(update_mask_local):
            update_indices = np.where(mask)[0][update_mask_local]
            sigma[update_indices] -= diff[update_mask_local] / v[update_mask_local]
            sigma[update_indices] = np.clip(sigma[update_indices], _IV_LOWER, _IV_UPPER)

        # Mark elements with tiny vega as "give up on batch" (will fallback)
        bad_vega_indices = np.where(mask)[0][(~newly_converged) & (~good_vega)]
        # Don't mark as converged -- they'll be handled by scalar fallback

    # Store batch results for converged elements
    result[idx_valid[converged]] = sigma[converged]

    # --- Scalar fallback for non-converged ---
    not_converged_batch = idx_valid[~converged]
    for i in not_converged_batch:
        result[i] = _solve_iv_scalar(
            flat_prices[i], flat_S[i], flat_K[i], flat_T[i],
            flat_r[i], flat_q[i], option_type,
        )

    return result.reshape(prices.shape)
