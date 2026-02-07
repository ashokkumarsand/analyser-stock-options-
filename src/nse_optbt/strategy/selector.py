"""Strike selection logic.

Resolves abstract strike selection rules to actual strikes from the option
chain.  Every public function in this module is pure (no side-effects) so it
is straightforward to test.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from .leg import (
    Direction,
    OptionLeg,
    OptionType,
    StrikeSelection,
    StrikeSelectionMethod,
)
from .strategy import Strategy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def snap_to_strike(target: float, available_strikes: list[float]) -> float:
    """Return the available strike closest to *target*.

    Parameters
    ----------
    target:
        The ideal strike price (may not exist in the chain).
    available_strikes:
        Sorted list of strikes present in the option chain.

    Returns
    -------
    float
        The nearest strike from *available_strikes*.

    Raises
    ------
    ValueError
        If *available_strikes* is empty.
    """
    if not available_strikes:
        raise ValueError("available_strikes must not be empty")
    return min(available_strikes, key=lambda s: abs(s - target))


# ---------------------------------------------------------------------------
# Core resolver
# ---------------------------------------------------------------------------

def resolve_strike(
    selection: StrikeSelection,
    option_type: OptionType,
    spot: float,
    available_strikes: list[float],
    strike_interval: float = 50.0,
) -> float:
    """Resolve an abstract :class:`StrikeSelection` to an actual strike price.

    Parameters
    ----------
    selection:
        The strike selection rule to apply.
    option_type:
        CE or PE -- needed to determine OTM / ITM direction.
    spot:
        Current underlying spot price.
    available_strikes:
        Sorted list of available strikes in the chain.
    strike_interval:
        The gap between consecutive strikes (used as a fallback
        when *available_strikes* is empty, though that case should
        be rare in practice).

    Returns
    -------
    float
        The resolved strike price, snapped to the nearest available
        strike.
    """
    method = selection.method
    value = selection.value

    if method == StrikeSelectionMethod.ATM:
        target = spot

    elif method == StrikeSelectionMethod.OTM_PCT:
        # OTM for CE means *above* spot; for PE, *below* spot.
        if option_type == OptionType.CE:
            target = spot * (1.0 + value)
        else:
            target = spot * (1.0 - value)

    elif method == StrikeSelectionMethod.ITM_PCT:
        # ITM is the reverse of OTM.
        if option_type == OptionType.CE:
            target = spot * (1.0 - value)
        else:
            target = spot * (1.0 + value)

    elif method == StrikeSelectionMethod.OTM_POINTS:
        if option_type == OptionType.CE:
            target = spot + value
        else:
            target = spot - value

    elif method == StrikeSelectionMethod.ITM_POINTS:
        if option_type == OptionType.CE:
            target = spot - value
        else:
            target = spot + value

    elif method == StrikeSelectionMethod.DELTA:
        # Delta-based selection requires a greeks lookup which is not
        # available in this pure function.  We fall back to a rough
        # heuristic: delta ~0.50 is ATM, and each strike_interval away
        # shifts delta by roughly 0.05.  This is intentionally crude --
        # a proper implementation should use the pricing module.
        #
        # For calls, delta decreases as strike increases (OTM).
        # For puts, |delta| decreases as strike decreases (OTM).
        atm_delta = 0.50
        delta_diff = atm_delta - abs(value)
        strikes_away = delta_diff / 0.05
        if option_type == OptionType.CE:
            target = spot + strikes_away * strike_interval
        else:
            target = spot - strikes_away * strike_interval

    elif method == StrikeSelectionMethod.FIXED_STRIKE:
        target = value

    elif method == StrikeSelectionMethod.NEAREST:
        target = value

    else:
        raise ValueError(f"Unknown StrikeSelectionMethod: {method}")

    return snap_to_strike(target, available_strikes)


# ---------------------------------------------------------------------------
# Strategy-level resolver
# ---------------------------------------------------------------------------

def resolve_strategy_strikes(
    strategy: Strategy,
    spot: float,
    chain_df: pd.DataFrame,
    strike_interval: float = 50.0,
) -> list[tuple[OptionLeg, float]]:
    """Resolve every leg in *strategy* to concrete strike prices.

    Parameters
    ----------
    strategy:
        The strategy whose legs need strike resolution.
    spot:
        Current underlying spot price.
    chain_df:
        A DataFrame that **must** contain a ``strike`` column with all
        available strikes.  It is used solely to derive the sorted list
        of unique strikes.
    strike_interval:
        Passed through to :func:`resolve_strike`.

    Returns
    -------
    list[tuple[OptionLeg, float]]
        A list of ``(leg, resolved_strike)`` pairs in the same order
        as ``strategy.legs``.
    """
    available_strikes: list[float] = sorted(chain_df["strike"].unique().tolist())

    resolved: list[tuple[OptionLeg, float]] = []
    for leg in strategy.legs:
        strike = resolve_strike(
            selection=leg.strike_selection,
            option_type=leg.option_type,
            spot=spot,
            available_strikes=available_strikes,
            strike_interval=strike_interval,
        )
        resolved.append((leg, strike))

    return resolved
