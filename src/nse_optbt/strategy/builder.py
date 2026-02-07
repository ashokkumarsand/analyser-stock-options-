"""Fluent builder API for constructing :class:`Strategy` objects.

Example
-------
>>> from nse_optbt.strategy.builder import StrategyBuilder
>>> strategy = (
...     StrategyBuilder("Short Straddle")
...     .sell_call()
...     .sell_put()
...     .enter_at_dte(15, 35)
...     .stop_loss(pct=50)
...     .build()
... )
"""

from __future__ import annotations

from typing import Optional

from .leg import (
    Direction,
    OptionLeg,
    OptionType,
    StrikeSelection,
    StrikeSelectionMethod,
)
from .signals import EntryCondition, EntryTiming, ExitCondition
from .strategy import Strategy


class StrategyBuilder:
    """A builder pattern for constructing strategies with a fluent API."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._legs: list[OptionLeg] = []
        self._entry = EntryCondition()
        self._exit = ExitCondition()
        self._description = ""

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_strike_selection(
        *,
        otm_pct: Optional[float] = None,
        itm_pct: Optional[float] = None,
        otm_points: Optional[float] = None,
        itm_points: Optional[float] = None,
        delta: Optional[float] = None,
        strike: Optional[float] = None,
    ) -> StrikeSelection:
        """Determine the :class:`StrikeSelection` from keyword arguments.

        Exactly zero or one of the keyword arguments should be set.  If
        none are provided the default is ATM.
        """
        provided = {
            k: v
            for k, v in {
                "otm_pct": otm_pct,
                "itm_pct": itm_pct,
                "otm_points": otm_points,
                "itm_points": itm_points,
                "delta": delta,
                "strike": strike,
            }.items()
            if v is not None
        }

        if len(provided) > 1:
            raise ValueError(
                "Only one strike selection method may be specified.  "
                f"Got: {', '.join(provided.keys())}"
            )

        if not provided:
            return StrikeSelection(StrikeSelectionMethod.ATM)

        key, value = next(iter(provided.items()))
        mapping = {
            "otm_pct": StrikeSelectionMethod.OTM_PCT,
            "itm_pct": StrikeSelectionMethod.ITM_PCT,
            "otm_points": StrikeSelectionMethod.OTM_POINTS,
            "itm_points": StrikeSelectionMethod.ITM_POINTS,
            "delta": StrikeSelectionMethod.DELTA,
            "strike": StrikeSelectionMethod.FIXED_STRIKE,
        }
        return StrikeSelection(mapping[key], value)

    def _add_leg(
        self,
        option_type: OptionType,
        direction: Direction,
        lots: int = 1,
        otm_pct: Optional[float] = None,
        itm_pct: Optional[float] = None,
        otm_points: Optional[float] = None,
        itm_points: Optional[float] = None,
        delta: Optional[float] = None,
        strike: Optional[float] = None,
        expiry_offset: int = 0,
        label: str = "",
    ) -> StrategyBuilder:
        selection = self._make_strike_selection(
            otm_pct=otm_pct,
            itm_pct=itm_pct,
            otm_points=otm_points,
            itm_points=itm_points,
            delta=delta,
            strike=strike,
        )
        self._legs.append(
            OptionLeg(
                option_type=option_type,
                direction=direction,
                lots=lots,
                strike_selection=selection,
                expiry_offset=expiry_offset,
                label=label,
            )
        )
        return self

    # ------------------------------------------------------------------
    # Leg addition methods
    # ------------------------------------------------------------------

    def buy_call(
        self,
        lots: int = 1,
        otm_pct: Optional[float] = None,
        itm_pct: Optional[float] = None,
        otm_points: Optional[float] = None,
        itm_points: Optional[float] = None,
        delta: Optional[float] = None,
        strike: Optional[float] = None,
        expiry_offset: int = 0,
        label: str = "",
    ) -> StrategyBuilder:
        return self._add_leg(
            OptionType.CE, Direction.BUY, lots,
            otm_pct=otm_pct, itm_pct=itm_pct,
            otm_points=otm_points, itm_points=itm_points,
            delta=delta, strike=strike,
            expiry_offset=expiry_offset, label=label,
        )

    def sell_call(
        self,
        lots: int = 1,
        otm_pct: Optional[float] = None,
        itm_pct: Optional[float] = None,
        otm_points: Optional[float] = None,
        itm_points: Optional[float] = None,
        delta: Optional[float] = None,
        strike: Optional[float] = None,
        expiry_offset: int = 0,
        label: str = "",
    ) -> StrategyBuilder:
        return self._add_leg(
            OptionType.CE, Direction.SELL, lots,
            otm_pct=otm_pct, itm_pct=itm_pct,
            otm_points=otm_points, itm_points=itm_points,
            delta=delta, strike=strike,
            expiry_offset=expiry_offset, label=label,
        )

    def buy_put(
        self,
        lots: int = 1,
        otm_pct: Optional[float] = None,
        itm_pct: Optional[float] = None,
        otm_points: Optional[float] = None,
        itm_points: Optional[float] = None,
        delta: Optional[float] = None,
        strike: Optional[float] = None,
        expiry_offset: int = 0,
        label: str = "",
    ) -> StrategyBuilder:
        return self._add_leg(
            OptionType.PE, Direction.BUY, lots,
            otm_pct=otm_pct, itm_pct=itm_pct,
            otm_points=otm_points, itm_points=itm_points,
            delta=delta, strike=strike,
            expiry_offset=expiry_offset, label=label,
        )

    def sell_put(
        self,
        lots: int = 1,
        otm_pct: Optional[float] = None,
        itm_pct: Optional[float] = None,
        otm_points: Optional[float] = None,
        itm_points: Optional[float] = None,
        delta: Optional[float] = None,
        strike: Optional[float] = None,
        expiry_offset: int = 0,
        label: str = "",
    ) -> StrategyBuilder:
        return self._add_leg(
            OptionType.PE, Direction.SELL, lots,
            otm_pct=otm_pct, itm_pct=itm_pct,
            otm_points=otm_points, itm_points=itm_points,
            delta=delta, strike=strike,
            expiry_offset=expiry_offset, label=label,
        )

    # ------------------------------------------------------------------
    # Entry configuration
    # ------------------------------------------------------------------

    def enter_every_expiry(self) -> StrategyBuilder:
        self._entry.timing = EntryTiming.EVERY_EXPIRY
        return self

    def enter_at_dte(self, min_dte: int, max_dte: int) -> StrategyBuilder:
        self._entry.timing = EntryTiming.DTE_RANGE
        self._entry.dte_min = min_dte
        self._entry.dte_max = max_dte
        return self

    def enter_daily(self, max_positions: int = 1) -> StrategyBuilder:
        self._entry.timing = EntryTiming.DAILY
        self._entry.max_positions = max_positions
        return self

    def max_positions(self, n: int) -> StrategyBuilder:
        self._entry.max_positions = n
        return self

    # ------------------------------------------------------------------
    # Exit configuration
    # ------------------------------------------------------------------

    def exit_at_expiry(self) -> StrategyBuilder:
        self._exit.exit_at_expiry = True
        self._exit.exit_dte = None
        return self

    def exit_at_dte(self, dte: int) -> StrategyBuilder:
        self._exit.exit_dte = dte
        return self

    def stop_loss(
        self,
        pct: Optional[float] = None,
        points: Optional[float] = None,
    ) -> StrategyBuilder:
        if pct is not None:
            self._exit.stop_loss_pct = pct
        if points is not None:
            self._exit.stop_loss_points = points
        return self

    def take_profit(
        self,
        pct: Optional[float] = None,
        points: Optional[float] = None,
    ) -> StrategyBuilder:
        if pct is not None:
            self._exit.take_profit_pct = pct
        if points is not None:
            self._exit.take_profit_points = points
        return self

    def trailing_stop(self, pct: float) -> StrategyBuilder:
        self._exit.trailing_stop_pct = pct
        return self

    def max_holding(self, days: int) -> StrategyBuilder:
        self._exit.max_holding_days = days
        return self

    # ------------------------------------------------------------------
    # Description
    # ------------------------------------------------------------------

    def description(self, text: str) -> StrategyBuilder:
        self._description = text
        return self

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self) -> Strategy:
        """Construct the :class:`Strategy` and validate it."""
        strategy = Strategy(
            name=self._name,
            legs=list(self._legs),
            entry=self._entry,
            exit=self._exit,
            description=self._description,
        )
        errors = strategy.validate()
        if errors:
            raise ValueError(
                f"Invalid strategy '{self._name}': " + "; ".join(errors)
            )
        return strategy
