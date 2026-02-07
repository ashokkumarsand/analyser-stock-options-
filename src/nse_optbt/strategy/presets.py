"""Pre-built option strategies using the :class:`StrategyBuilder`.

Every function returns a fully configured :class:`Strategy` ready to be
passed to the backtesting engine.  Parameters are exposed so callers can
tweak sizing, DTE windows, and risk limits without building from scratch.
"""

from __future__ import annotations

from .builder import StrategyBuilder
from .strategy import Strategy


# ---------------------------------------------------------------------------
# Straddles
# ---------------------------------------------------------------------------

def short_straddle(
    lots: int = 1,
    dte_min: int = 15,
    dte_max: int = 35,
    sl_pct: float = 50,
) -> Strategy:
    """Sell ATM Call + ATM Put.

    A market-neutral strategy that profits from time decay when the
    underlying stays near the current price.  Maximum profit equals the
    total premium collected; risk is theoretically unlimited on both
    sides.
    """
    return (
        StrategyBuilder("Short Straddle")
        .sell_call(lots=lots)
        .sell_put(lots=lots)
        .enter_at_dte(dte_min, dte_max)
        .stop_loss(pct=sl_pct)
        .description(
            "Sell ATM CE + PE.  Profits from time decay; "
            "risks large moves in either direction."
        )
        .build()
    )


def long_straddle(
    lots: int = 1,
    dte_min: int = 20,
    dte_max: int = 40,
) -> Strategy:
    """Buy ATM Call + ATM Put.

    A volatility play that profits when the underlying makes a large
    move in either direction.  Maximum loss is the total premium paid.
    """
    return (
        StrategyBuilder("Long Straddle")
        .buy_call(lots=lots)
        .buy_put(lots=lots)
        .enter_at_dte(dte_min, dte_max)
        .description(
            "Buy ATM CE + PE.  Profits from large moves; "
            "max loss is the premium paid."
        )
        .build()
    )


# ---------------------------------------------------------------------------
# Strangles
# ---------------------------------------------------------------------------

def short_strangle(
    put_otm_pct: float = 0.03,
    call_otm_pct: float = 0.03,
    lots: int = 1,
    dte_min: int = 15,
    dte_max: int = 35,
    sl_pct: float = 100,
) -> Strategy:
    """Sell OTM Call + OTM Put.

    Similar to a short straddle but with wider breakevens because both
    strikes are out of the money.  Lower premium collected but higher
    probability of profit.
    """
    return (
        StrategyBuilder("Short Strangle")
        .sell_call(lots=lots, otm_pct=call_otm_pct)
        .sell_put(lots=lots, otm_pct=put_otm_pct)
        .enter_at_dte(dte_min, dte_max)
        .stop_loss(pct=sl_pct)
        .description(
            f"Sell {call_otm_pct:.0%} OTM CE + {put_otm_pct:.0%} OTM PE.  "
            "Wider breakevens than straddle; profits from range-bound markets."
        )
        .build()
    )


def long_strangle(
    put_otm_pct: float = 0.03,
    call_otm_pct: float = 0.03,
    lots: int = 1,
    dte_min: int = 20,
    dte_max: int = 40,
) -> Strategy:
    """Buy OTM Call + OTM Put.

    Cheaper than a long straddle but requires a larger move to become
    profitable.
    """
    return (
        StrategyBuilder("Long Strangle")
        .buy_call(lots=lots, otm_pct=call_otm_pct)
        .buy_put(lots=lots, otm_pct=put_otm_pct)
        .enter_at_dte(dte_min, dte_max)
        .description(
            f"Buy {call_otm_pct:.0%} OTM CE + {put_otm_pct:.0%} OTM PE.  "
            "Profits from large moves; cheaper than a straddle."
        )
        .build()
    )


# ---------------------------------------------------------------------------
# Iron Condor / Iron Butterfly
# ---------------------------------------------------------------------------

def iron_condor(
    put_sell_otm: float = 0.03,
    put_buy_otm: float = 0.06,
    call_sell_otm: float = 0.03,
    call_buy_otm: float = 0.06,
    lots: int = 1,
    dte_min: int = 15,
    dte_max: int = 35,
    sl_pct: float = 100,
) -> Strategy:
    """Sell OTM strangle + buy further OTM options for protection.

    A defined-risk, range-bound strategy.  Maximum profit is the net
    premium collected; maximum loss is the width of the wider wing
    minus the premium.

    Legs:
      - Sell OTM PE (inner)
      - Buy further OTM PE (outer, protection)
      - Sell OTM CE (inner)
      - Buy further OTM CE (outer, protection)
    """
    return (
        StrategyBuilder("Iron Condor")
        .sell_put(lots=lots, otm_pct=put_sell_otm, label="short_put")
        .buy_put(lots=lots, otm_pct=put_buy_otm, label="long_put")
        .sell_call(lots=lots, otm_pct=call_sell_otm, label="short_call")
        .buy_call(lots=lots, otm_pct=call_buy_otm, label="long_call")
        .enter_at_dte(dte_min, dte_max)
        .stop_loss(pct=sl_pct)
        .description(
            "Iron Condor: sell inner strangle, buy outer wings for "
            "defined risk.  Profits from range-bound markets."
        )
        .build()
    )


def iron_butterfly(
    wing_width_pct: float = 0.03,
    lots: int = 1,
    dte_min: int = 15,
    dte_max: int = 35,
) -> Strategy:
    """Sell ATM straddle + buy OTM wings for protection.

    Like an iron condor but the short strikes are both ATM, resulting
    in higher premium collected but narrower breakevens.

    Legs:
      - Sell ATM CE
      - Sell ATM PE
      - Buy OTM CE (wing)
      - Buy OTM PE (wing)
    """
    return (
        StrategyBuilder("Iron Butterfly")
        .sell_call(lots=lots, label="short_call")
        .sell_put(lots=lots, label="short_put")
        .buy_call(lots=lots, otm_pct=wing_width_pct, label="long_call")
        .buy_put(lots=lots, otm_pct=wing_width_pct, label="long_put")
        .enter_at_dte(dte_min, dte_max)
        .description(
            "Iron Butterfly: sell ATM straddle, buy OTM wings.  "
            "Higher premium than iron condor but narrower profit zone."
        )
        .build()
    )


# ---------------------------------------------------------------------------
# Vertical Spreads -- Bullish
# ---------------------------------------------------------------------------

def bull_call_spread(
    buy_otm_pct: float = 0,
    sell_otm_pct: float = 0.03,
    lots: int = 1,
    dte_min: int = 15,
    dte_max: int = 35,
) -> Strategy:
    """Buy lower-strike call, sell higher-strike call (debit spread).

    A moderately bullish strategy with defined risk and defined reward.
    Maximum profit is the width of the strikes minus the debit paid;
    maximum loss is the debit paid.
    """
    builder = StrategyBuilder("Bull Call Spread")
    if buy_otm_pct == 0:
        builder.buy_call(lots=lots, label="long_call")
    else:
        builder.buy_call(lots=lots, otm_pct=buy_otm_pct, label="long_call")
    builder.sell_call(lots=lots, otm_pct=sell_otm_pct, label="short_call")
    return (
        builder
        .enter_at_dte(dte_min, dte_max)
        .description(
            "Bull Call Spread: buy near ATM call, sell higher OTM call.  "
            "Defined-risk bullish strategy."
        )
        .build()
    )


def bull_put_spread(
    sell_otm_pct: float = 0.02,
    buy_otm_pct: float = 0.05,
    lots: int = 1,
    dte_min: int = 15,
    dte_max: int = 35,
    sl_pct: float = 100,
) -> Strategy:
    """Sell OTM put, buy further OTM put (credit spread).

    A moderately bullish strategy that collects premium.  Maximum
    profit is the net credit; maximum loss is the spread width minus
    the credit.
    """
    return (
        StrategyBuilder("Bull Put Spread")
        .sell_put(lots=lots, otm_pct=sell_otm_pct, label="short_put")
        .buy_put(lots=lots, otm_pct=buy_otm_pct, label="long_put")
        .enter_at_dte(dte_min, dte_max)
        .stop_loss(pct=sl_pct)
        .description(
            "Bull Put Spread: sell near OTM put, buy further OTM put.  "
            "Credit spread; profits if underlying stays above short strike."
        )
        .build()
    )


# ---------------------------------------------------------------------------
# Vertical Spreads -- Bearish
# ---------------------------------------------------------------------------

def bear_put_spread(
    buy_otm_pct: float = 0,
    sell_otm_pct: float = 0.03,
    lots: int = 1,
    dte_min: int = 15,
    dte_max: int = 35,
) -> Strategy:
    """Buy higher-strike put, sell lower-strike put (debit spread).

    A moderately bearish strategy with defined risk and reward.
    """
    builder = StrategyBuilder("Bear Put Spread")
    if buy_otm_pct == 0:
        builder.buy_put(lots=lots, label="long_put")
    else:
        builder.buy_put(lots=lots, otm_pct=buy_otm_pct, label="long_put")
    builder.sell_put(lots=lots, otm_pct=sell_otm_pct, label="short_put")
    return (
        builder
        .enter_at_dte(dte_min, dte_max)
        .description(
            "Bear Put Spread: buy near ATM put, sell lower OTM put.  "
            "Defined-risk bearish strategy."
        )
        .build()
    )


def bear_call_spread(
    sell_otm_pct: float = 0.02,
    buy_otm_pct: float = 0.05,
    lots: int = 1,
    dte_min: int = 15,
    dte_max: int = 35,
    sl_pct: float = 100,
) -> Strategy:
    """Sell OTM call, buy further OTM call (credit spread).

    A moderately bearish strategy that collects premium.
    """
    return (
        StrategyBuilder("Bear Call Spread")
        .sell_call(lots=lots, otm_pct=sell_otm_pct, label="short_call")
        .buy_call(lots=lots, otm_pct=buy_otm_pct, label="long_call")
        .enter_at_dte(dte_min, dte_max)
        .stop_loss(pct=sl_pct)
        .description(
            "Bear Call Spread: sell near OTM call, buy further OTM call.  "
            "Credit spread; profits if underlying stays below short strike."
        )
        .build()
    )


# ---------------------------------------------------------------------------
# Complex / Multi-leg
# ---------------------------------------------------------------------------

def jade_lizard(
    put_sell_otm: float = 0.03,
    call_sell_otm: float = 0.02,
    call_buy_otm: float = 0.05,
    lots: int = 1,
    dte_min: int = 15,
    dte_max: int = 35,
) -> Strategy:
    """Short put + bear call spread (no upside risk if done for enough credit).

    The jade lizard combines a naked short put with a bear call spread.
    When structured correctly the total credit received exceeds the
    width of the call spread, eliminating upside risk entirely.  The
    only risk is to the downside from the short put.

    Legs:
      - Sell OTM PE
      - Sell OTM CE (closer to ATM)
      - Buy further OTM CE (protection)
    """
    return (
        StrategyBuilder("Jade Lizard")
        .sell_put(lots=lots, otm_pct=put_sell_otm, label="short_put")
        .sell_call(lots=lots, otm_pct=call_sell_otm, label="short_call")
        .buy_call(lots=lots, otm_pct=call_buy_otm, label="long_call")
        .enter_at_dte(dte_min, dte_max)
        .description(
            "Jade Lizard: short put + bear call spread.  "
            "No upside risk if credit > call spread width."
        )
        .build()
    )


def calendar_spread(
    option_type: str = "CE",
    otm_pct: float = 0,
    lots: int = 1,
    dte_min: int = 15,
    dte_max: int = 35,
) -> Strategy:
    """Buy far-month option, sell near-month option at same strike.

    A time-spread that profits from the faster decay of the near-month
    option.  Uses ``expiry_offset`` to differentiate expiry cycles:
    offset 0 is the nearest expiry (sold), offset 1 is the next
    (bought).

    Parameters
    ----------
    option_type:
        ``"CE"`` or ``"PE"``.
    otm_pct:
        How far OTM to place the strike.  0 means ATM.
    """
    builder = StrategyBuilder(f"Calendar Spread ({option_type})")

    if option_type.upper() == "CE":
        if otm_pct == 0:
            builder.sell_call(lots=lots, expiry_offset=0, label="near_month")
            builder.buy_call(lots=lots, expiry_offset=1, label="far_month")
        else:
            builder.sell_call(lots=lots, otm_pct=otm_pct, expiry_offset=0, label="near_month")
            builder.buy_call(lots=lots, otm_pct=otm_pct, expiry_offset=1, label="far_month")
    else:
        if otm_pct == 0:
            builder.sell_put(lots=lots, expiry_offset=0, label="near_month")
            builder.buy_put(lots=lots, expiry_offset=1, label="far_month")
        else:
            builder.sell_put(lots=lots, otm_pct=otm_pct, expiry_offset=0, label="near_month")
            builder.buy_put(lots=lots, otm_pct=otm_pct, expiry_offset=1, label="far_month")

    return (
        builder
        .enter_at_dte(dte_min, dte_max)
        .description(
            f"Calendar Spread ({option_type}): sell near-month, buy far-month "
            "at the same strike.  Profits from time decay differential."
        )
        .build()
    )
