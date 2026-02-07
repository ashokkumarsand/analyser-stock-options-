"""Multi-leg position tracking.

A ``Position`` represents an active trade with multiple option legs.
Each leg is a ``ResolvedLeg`` -- a concrete option leg with a resolved
strike price and live price tracking.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import pandas as pd

from .results import LegRecord, TradeRecord

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ResolvedLeg
# ---------------------------------------------------------------------------

@dataclass
class ResolvedLeg:
    """A concrete option leg with resolved strike and prices.

    This is the runtime representation of a leg after the abstract
    ``StrikeSelection`` has been resolved against the live option chain.
    """

    option_type: str        # "CE" or "PE"
    direction: str          # "BUY" or "SELL"
    strike: float
    expiry_date: date
    lots: int
    lot_size: int
    entry_price: float
    current_price: float = 0.0
    label: str = ""

    @property
    def quantity(self) -> int:
        """Total number of units (lots * lot_size)."""
        return self.lots * self.lot_size

    @property
    def sign(self) -> int:
        """Direction sign: +1 for BUY, -1 for SELL."""
        return 1 if self.direction == "BUY" else -1

    @property
    def is_buy(self) -> bool:
        return self.direction == "BUY"

    def mtm_pnl(self) -> float:
        """Mark-to-market P&L in points per single lot.

        For a BUY leg:  pnl = (current_price - entry_price)
        For a SELL leg: pnl = (entry_price - current_price)
        """
        return self.sign * (self.current_price - self.entry_price)

    def mtm_pnl_total(self) -> float:
        """Total MTM P&L in points across all lots.

        Returns mtm_pnl() * lots.  This is in *points*, not INR.
        To get INR, multiply by lot_size.
        """
        return self.mtm_pnl() * self.lots

    def mtm_pnl_inr(self) -> float:
        """Total MTM P&L in INR (points * lot_size * lots)."""
        return self.mtm_pnl() * self.lots * self.lot_size


# ---------------------------------------------------------------------------
# Position
# ---------------------------------------------------------------------------

class Position:
    """Multi-leg options position with MTM tracking.

    A Position aggregates one or more ``ResolvedLeg`` instances that form
    a single trade (e.g. a spread, iron condor, etc.).  It tracks
    mark-to-market P&L, peak/trough values for trailing stops, and
    provides exit-condition checking.

    Parameters
    ----------
    position_id:
        Unique identifier for this position.
    strategy_name:
        Name of the strategy that generated this position.
    symbol:
        Underlying symbol (e.g. ``"NIFTY"``).
    entry_date:
        The date the position was opened.
    legs:
        List of resolved option legs.
    lot_size:
        Contract lot size (used for INR conversion).
    """

    def __init__(
        self,
        position_id: int,
        strategy_name: str,
        symbol: str,
        entry_date: date,
        legs: list[ResolvedLeg],
        lot_size: int,
    ) -> None:
        self.position_id = position_id
        self.strategy_name = strategy_name
        self.symbol = symbol
        self.entry_date = entry_date
        self.legs = legs
        self.lot_size = lot_size

        # Peak / trough tracking for trailing stops
        self._peak_pnl: float = 0.0
        self._trough_pnl: float = 0.0

        # Track max drawdown and max profit during life of position
        self._max_drawdown: float = 0.0
        self._max_profit: float = 0.0

    # ------------------------------------------------------------------
    # Price updates
    # ------------------------------------------------------------------

    def update_prices(self, chain_df: pd.DataFrame) -> None:
        """Update current prices of all legs from option chain data.

        Matches each leg by ``(expiry_date, strike, option_type)`` and
        uses the ``close`` column as the current price.  If a matching
        row is not found for a leg, that leg's price is left unchanged
        and a warning is logged.

        Parameters
        ----------
        chain_df:
            The option chain DataFrame for the current trading day.
            Must contain columns: ``expiry_date``, ``strike``,
            ``option_type``, ``close``.
        """
        if chain_df.empty:
            return

        for leg in self.legs:
            mask = (
                (chain_df["strike"] == leg.strike)
                & (chain_df["option_type"] == leg.option_type)
            )

            # Match expiry_date -- handle both date objects and Timestamps
            if "expiry_date" in chain_df.columns:
                expiry_col = pd.to_datetime(chain_df["expiry_date"]).dt.date
                mask = mask & (expiry_col == leg.expiry_date)

            matched = chain_df.loc[mask]
            if not matched.empty:
                leg.current_price = float(matched.iloc[0]["close"])
            else:
                logger.debug(
                    "No price found for %s %s %.0f exp=%s in chain",
                    leg.option_type, leg.direction, leg.strike,
                    leg.expiry_date,
                )

        # Update peak / trough tracking
        current = self.mtm_pnl()
        if current > self._peak_pnl:
            self._peak_pnl = current
        if current < self._trough_pnl:
            self._trough_pnl = current

        # Update max drawdown / max profit
        if current > self._max_profit:
            self._max_profit = current
        if current < self._max_drawdown:
            self._max_drawdown = current

    # ------------------------------------------------------------------
    # P&L
    # ------------------------------------------------------------------

    def mtm_pnl(self) -> float:
        """Total mark-to-market P&L in points (sum of all legs)."""
        return sum(leg.mtm_pnl_total() for leg in self.legs)

    def mtm_pnl_inr(self) -> float:
        """Total MTM P&L in INR (points * lot_size * lots for each leg)."""
        return sum(leg.mtm_pnl_inr() for leg in self.legs)

    def net_premium(self) -> float:
        """Net premium collected/paid at entry.

        Positive value means net credit (more premium received than paid).
        Negative value means net debit (more premium paid than received).
        """
        total = 0.0
        for leg in self.legs:
            # SELL legs contribute positive premium (received)
            # BUY legs contribute negative premium (paid)
            total += -leg.sign * leg.entry_price * leg.lots
        return total

    def net_greeks(self) -> dict[str, float]:
        """Aggregate Greeks across all legs.

        This is a placeholder that returns zeros.  A full implementation
        would require the pricing module to compute Greeks from current
        market data and aggregate them with the correct sign and lot
        weighting.

        Returns
        -------
        dict[str, float]
            Dictionary with keys: ``delta``, ``gamma``, ``theta``,
            ``vega``, ``rho``.  All values are zero in this simplified
            implementation.
        """
        return {
            "delta": 0.0,
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
            "rho": 0.0,
        }

    # ------------------------------------------------------------------
    # Peak / trough tracking
    # ------------------------------------------------------------------

    @property
    def peak_pnl(self) -> float:
        """Highest P&L (in points) observed since entry."""
        return self._peak_pnl

    @property
    def trough_pnl(self) -> float:
        """Lowest P&L (in points) observed since entry."""
        return self._trough_pnl

    @property
    def max_drawdown(self) -> float:
        """Maximum adverse excursion (in points, as negative or zero)."""
        return self._max_drawdown

    @property
    def max_profit(self) -> float:
        """Maximum favorable excursion (in points, as positive or zero)."""
        return self._max_profit

    # ------------------------------------------------------------------
    # Exit condition checking
    # ------------------------------------------------------------------

    def should_exit(
        self,
        exit_condition: "ExitCondition",  # noqa: F821
        current_dte: int,
    ) -> tuple[bool, str]:
        """Check if position should be closed based on exit conditions.

        Evaluates each exit rule in priority order:
        1. Stop loss (points or percentage of premium)
        2. Take profit (points or percentage of premium)
        3. DTE-based exit (close N days before expiry)
        4. Trailing stop (percentage from peak P&L)
        5. Max holding days
        6. Expiry (DTE == 0)

        Parameters
        ----------
        exit_condition:
            The ``ExitCondition`` from the strategy definition.
        current_dte:
            Days to expiry for this position's nearest expiry.

        Returns
        -------
        tuple[bool, str]
            ``(should_exit, reason)`` where reason is one of:
            ``"stop_loss"``, ``"take_profit"``, ``"dte"``,
            ``"trailing_stop"``, ``"max_holding"``, ``"expiry"``.
        """
        current_pnl = self.mtm_pnl()
        premium = self.net_premium()  # positive = credit

        # 1. Stop loss - points based
        if exit_condition.stop_loss_points is not None:
            if current_pnl <= -abs(exit_condition.stop_loss_points):
                return True, "stop_loss"

        # 2. Stop loss - percentage of premium (for credit strategies)
        if exit_condition.stop_loss_pct is not None and premium > 0:
            # stop_loss_pct=100 means loss equals premium received (1x)
            stop_threshold = -(premium * exit_condition.stop_loss_pct / 100.0)
            if current_pnl <= stop_threshold:
                return True, "stop_loss"

        # 3. Take profit - points based
        if exit_condition.take_profit_points is not None:
            if current_pnl >= exit_condition.take_profit_points:
                return True, "take_profit"

        # 4. Take profit - percentage of max profit (premium for credit)
        if exit_condition.take_profit_pct is not None and premium > 0:
            # take_profit_pct=50 means capture 50% of premium
            profit_target = premium * exit_condition.take_profit_pct / 100.0
            if current_pnl >= profit_target:
                return True, "take_profit"

        # 5. DTE-based exit
        if exit_condition.exit_dte is not None:
            if current_dte <= exit_condition.exit_dte:
                return True, "dte"

        # 6. Trailing stop
        if exit_condition.trailing_stop_pct is not None and self._peak_pnl > 0:
            # trailing_stop_pct = percentage pullback from peak
            trail_threshold = self._peak_pnl * (1.0 - exit_condition.trailing_stop_pct / 100.0)
            if current_pnl <= trail_threshold:
                return True, "trailing_stop"

        # 7. Max holding days
        if exit_condition.max_holding_days is not None:
            holding = (date.today() - self.entry_date).days
            # Note: actual holding days will be computed by the backtester
            # using the backtest date, not date.today(). This is a fallback.
            # The backtester overrides this check with the correct date.
            pass

        # 8. Expiry
        if exit_condition.exit_at_expiry and current_dte <= 0:
            return True, "expiry"

        return False, ""

    def should_exit_with_date(
        self,
        exit_condition: "ExitCondition",  # noqa: F821
        current_dte: int,
        current_date: date,
    ) -> tuple[bool, str]:
        """Enhanced exit check that includes date-aware max holding days.

        Delegates to ``should_exit`` for most checks, then applies
        the ``max_holding_days`` rule using the actual backtest date.

        Parameters
        ----------
        exit_condition:
            The ``ExitCondition`` from the strategy definition.
        current_dte:
            Days to expiry for this position's nearest expiry.
        current_date:
            The current date in the backtest simulation.

        Returns
        -------
        tuple[bool, str]
            ``(should_exit, reason)``
        """
        should, reason = self.should_exit(exit_condition, current_dte)
        if should:
            return should, reason

        # Max holding days (date-aware)
        if exit_condition.max_holding_days is not None:
            holding_days = (current_date - self.entry_date).days
            if holding_days >= exit_condition.max_holding_days:
                return True, "max_holding"

        return False, ""

    # ------------------------------------------------------------------
    # Close position
    # ------------------------------------------------------------------

    def close(self, exit_date: date, exit_reason: str) -> TradeRecord:
        """Close position and generate a ``TradeRecord``.

        Uses the current prices on each leg as exit prices.

        Parameters
        ----------
        exit_date:
            The date the position is being closed.
        exit_reason:
            The reason for closing (e.g. ``"expiry"``, ``"stop_loss"``).

        Returns
        -------
        TradeRecord
            A complete record of the trade.
        """
        leg_records: list[LegRecord] = []
        total_pnl_points = 0.0
        total_pnl_inr = 0.0
        entry_premium = 0.0
        exit_premium = 0.0

        for leg in self.legs:
            # Compute leg P&L
            pnl_per_lot = leg.mtm_pnl()  # points per lot
            pnl_total = pnl_per_lot * leg.lots * leg.lot_size  # INR

            leg_record = LegRecord(
                option_type=leg.option_type,
                direction=leg.direction,
                strike=leg.strike,
                expiry_date=leg.expiry_date,
                lots=leg.lots,
                lot_size=leg.lot_size,
                entry_price=leg.entry_price,
                exit_price=leg.current_price,
                entry_date=self.entry_date,
                exit_date=exit_date,
                pnl=pnl_total,
                label=leg.label,
            )
            leg_records.append(leg_record)

            total_pnl_points += pnl_per_lot * leg.lots
            total_pnl_inr += pnl_total

            # Entry premium: SELL contributes positive, BUY negative
            entry_premium += -leg.sign * leg.entry_price * leg.lots
            exit_premium += -leg.sign * leg.current_price * leg.lots

        holding_days = (exit_date - self.entry_date).days

        return TradeRecord(
            trade_id=self.position_id,
            strategy_name=self.strategy_name,
            symbol=self.symbol,
            entry_date=self.entry_date,
            exit_date=exit_date,
            exit_reason=exit_reason,
            legs=leg_records,
            entry_premium=entry_premium,
            exit_premium=exit_premium,
            total_pnl=total_pnl_points,
            total_pnl_inr=total_pnl_inr,
            margin_used=0.0,  # Set by Portfolio
            max_drawdown=self._max_drawdown,
            max_profit=self._max_profit,
            holding_days=holding_days,
        )

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        legs_desc = ", ".join(
            f"{l.direction} {l.option_type} {l.strike:.0f}"
            for l in self.legs
        )
        return (
            f"Position(id={self.position_id}, {self.strategy_name}, "
            f"entry={self.entry_date}, legs=[{legs_desc}], "
            f"mtm={self.mtm_pnl():.1f}pts)"
        )
