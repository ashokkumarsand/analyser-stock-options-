"""Simplified SPAN margin estimator for NSE options.

Provides a reasonable approximation of margin requirements for common
option strategies.  This is NOT a full SPAN implementation but covers
the most important cases:

- Naked short options
- Vertical spreads (bull/bear call/put spreads)
- Iron condors and iron butterflies
- Long options (no margin, just premium)

The estimates are conservative to avoid over-leveraging in backtests.

NSE Margin Rules (Simplified)
------------------------------
- Naked short option: ~15-20% of underlying value + premium - OTM amount
- Spread: limited to max loss (width of spread * lot_size)
- Iron condor: max of call spread margin or put spread margin
- Long option: premium paid (no additional margin)

References:
- NSE F&O margin guidelines
- SEBI circular on peak margin reporting
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .position import ResolvedLeg

logger = logging.getLogger(__name__)

# Default margin percentages
_NAKED_MARGIN_PCT = 0.15        # 15% of underlying for naked options
_NAKED_MARGIN_PCT_HIGH = 0.20   # 20% for deeper ITM / high-risk
_SPREAD_BUFFER_PCT = 1.10       # 10% buffer on spread margin
_MIN_MARGIN_PER_LOT = 10_000.0  # Minimum margin floor per lot


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def estimate_margin(
    legs: list["ResolvedLeg"],
    spot: float,
    lot_size: int,
    symbol: str = "NIFTY",
) -> float:
    """Estimate margin required for a multi-leg position.

    Strategy detection is done by analyzing the combination of legs:
    their direction (BUY/SELL), option type (CE/PE), and strikes.

    Parameters
    ----------
    legs:
        List of ``ResolvedLeg`` instances forming the position.
    spot:
        Current underlying spot price.
    lot_size:
        Contract lot size.
    symbol:
        Underlying symbol (used for symbol-specific adjustments).

    Returns
    -------
    float
        Estimated margin requirement in INR.
    """
    if not legs:
        return 0.0

    # Separate legs by type
    buy_legs = [l for l in legs if l.direction == "BUY"]
    sell_legs = [l for l in legs if l.direction == "SELL"]

    # If only long options, margin = total premium paid
    if not sell_legs:
        return _long_only_margin(buy_legs, lot_size)

    # If only short options (naked), full margin
    if not buy_legs:
        return _naked_short_margin(sell_legs, spot, lot_size)

    # Multi-leg: try to match spreads
    ce_buys = [l for l in buy_legs if l.option_type == "CE"]
    ce_sells = [l for l in sell_legs if l.option_type == "CE"]
    pe_buys = [l for l in buy_legs if l.option_type == "PE"]
    pe_sells = [l for l in sell_legs if l.option_type == "PE"]

    # Iron condor / iron butterfly: both call spread and put spread
    if ce_buys and ce_sells and pe_buys and pe_sells:
        return _iron_condor_margin(
            ce_buys, ce_sells, pe_buys, pe_sells, spot, lot_size,
        )

    # Call spread
    if ce_buys and ce_sells and not pe_buys and not pe_sells:
        return _spread_margin_calc(ce_buys, ce_sells, spot, lot_size)

    # Put spread
    if pe_buys and pe_sells and not ce_buys and not ce_sells:
        return _spread_margin_calc(pe_buys, pe_sells, spot, lot_size)

    # Straddle / strangle with hedge: mixed
    # Fall back to summing individual leg margins with hedge discount
    return _mixed_position_margin(buy_legs, sell_legs, spot, lot_size)


# ---------------------------------------------------------------------------
# Individual margin calculators
# ---------------------------------------------------------------------------

def _long_only_margin(
    buy_legs: list["ResolvedLeg"],
    lot_size: int,
) -> float:
    """Margin for long-only positions = total premium paid."""
    total = 0.0
    for leg in buy_legs:
        total += leg.entry_price * leg.lots * lot_size
    return total


def _naked_short_margin(
    sell_legs: list["ResolvedLeg"],
    spot: float,
    lot_size: int,
) -> float:
    """Margin for naked short options.

    Each naked short gets full margin treatment.
    """
    total = 0.0
    for leg in sell_legs:
        total += _naked_option_margin(
            strike=leg.strike,
            spot=spot,
            premium=leg.entry_price,
            lot_size=lot_size,
            lots=leg.lots,
            option_type=leg.option_type,
        )
    return total


def _naked_option_margin(
    strike: float,
    spot: float,
    premium: float,
    lot_size: int,
    lots: int,
    option_type: str,
) -> float:
    """Estimate margin for a single naked short option.

    Simplified SPAN-like calculation:
        margin = max(
            pct_of_underlying - otm_amount + premium,
            min_margin
        ) * lot_size * lots

    Parameters
    ----------
    strike:
        Strike price of the option.
    spot:
        Current underlying spot price.
    premium:
        Option premium (entry price).
    lot_size:
        Contract lot size.
    lots:
        Number of lots.
    option_type:
        ``"CE"`` or ``"PE"``.

    Returns
    -------
    float
        Estimated margin in INR.
    """
    underlying_value = spot * lot_size * lots

    # OTM amount
    if option_type == "CE":
        otm_amount = max(0.0, strike - spot) * lot_size * lots
    else:
        otm_amount = max(0.0, spot - strike) * lot_size * lots

    premium_value = premium * lot_size * lots

    # Method 1: percentage of underlying - OTM discount + premium
    margin_1 = (underlying_value * _NAKED_MARGIN_PCT) - otm_amount + premium_value

    # Method 2: higher percentage of underlying (floor)
    margin_2 = underlying_value * (_NAKED_MARGIN_PCT / 2.0) + premium_value

    # Take the higher of the two methods (conservative)
    margin = max(margin_1, margin_2)

    # Apply minimum floor
    min_floor = _MIN_MARGIN_PER_LOT * lots
    return max(margin, min_floor)


def _spread_margin(
    long_strike: float,
    short_strike: float,
    lot_size: int,
    lots: int,
) -> float:
    """Margin for a simple vertical spread.

    The maximum loss on a spread is the width of the strikes times
    lot_size, adjusted with a small buffer.

    Parameters
    ----------
    long_strike:
        Strike of the long (bought) leg.
    short_strike:
        Strike of the short (sold) leg.
    lot_size:
        Contract lot size.
    lots:
        Number of lots.

    Returns
    -------
    float
        Estimated margin in INR.
    """
    width = abs(short_strike - long_strike)
    max_loss = width * lot_size * lots
    return max_loss * _SPREAD_BUFFER_PCT


def _spread_margin_calc(
    buy_legs: list["ResolvedLeg"],
    sell_legs: list["ResolvedLeg"],
    spot: float,
    lot_size: int,
) -> float:
    """Calculate margin for a vertical spread (call or put).

    Matches buy and sell legs by lots and calculates spread margin.
    Any unmatched sell legs get naked margin treatment.
    """
    total_margin = 0.0

    # Sort by strike for matching
    buys_sorted = sorted(buy_legs, key=lambda l: l.strike)
    sells_sorted = sorted(sell_legs, key=lambda l: l.strike)

    matched_buy_lots = 0
    matched_sell_lots = 0

    # Simple matching: pair up buy and sell legs
    for sell_leg in sells_sorted:
        remaining_sell_lots = sell_leg.lots
        for buy_leg in buys_sorted:
            available_buy = buy_leg.lots - matched_buy_lots
            if available_buy <= 0:
                matched_buy_lots = 0
                continue

            paired_lots = min(remaining_sell_lots, available_buy)
            if paired_lots > 0:
                total_margin += _spread_margin(
                    long_strike=buy_leg.strike,
                    short_strike=sell_leg.strike,
                    lot_size=lot_size,
                    lots=paired_lots,
                )
                remaining_sell_lots -= paired_lots

            if remaining_sell_lots <= 0:
                break

        # Any unmatched sell lots get naked margin
        if remaining_sell_lots > 0:
            total_margin += _naked_option_margin(
                strike=sell_leg.strike,
                spot=spot,
                premium=sell_leg.entry_price,
                lot_size=lot_size,
                lots=remaining_sell_lots,
                option_type=sell_leg.option_type,
            )

    return total_margin


def _iron_condor_margin(
    ce_buys: list["ResolvedLeg"],
    ce_sells: list["ResolvedLeg"],
    pe_buys: list["ResolvedLeg"],
    pe_sells: list["ResolvedLeg"],
    spot: float,
    lot_size: int,
) -> float:
    """Margin for an iron condor / iron butterfly.

    Iron condor margin = max(call_spread_margin, put_spread_margin).
    Only one side can be at max loss at any time.
    """
    call_margin = _spread_margin_calc(ce_buys, ce_sells, spot, lot_size)
    put_margin = _spread_margin_calc(pe_buys, pe_sells, spot, lot_size)

    # Iron condor margin is the maximum of the two sides
    return max(call_margin, put_margin)


def _mixed_position_margin(
    buy_legs: list["ResolvedLeg"],
    sell_legs: list["ResolvedLeg"],
    spot: float,
    lot_size: int,
) -> float:
    """Margin for mixed positions that don't fit standard patterns.

    Calculates naked margin for all sell legs, then applies a hedge
    discount if there are buy legs providing some protection.
    """
    # Start with full naked margin for all sell legs
    naked_total = _naked_short_margin(sell_legs, spot, lot_size)

    # Premium paid for long options provides some offset
    long_premium = sum(
        l.entry_price * l.lots * lot_size for l in buy_legs
    )

    # Apply hedge discount: reduce margin by up to 50% based on hedging
    total_sell_lots = sum(l.lots for l in sell_legs)
    total_buy_lots = sum(l.lots for l in buy_legs)
    hedge_ratio = min(1.0, total_buy_lots / max(total_sell_lots, 1))
    discount = hedge_ratio * 0.50  # Up to 50% discount for fully hedged

    adjusted_margin = naked_total * (1.0 - discount)

    return max(adjusted_margin, long_premium)
