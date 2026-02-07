"""Portfolio management for options backtesting.

The ``Portfolio`` class manages multiple active positions, tracks capital
allocation, handles commissions, and generates daily equity snapshots.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import pandas as pd

from .position import Position
from .results import DailyEquity, TradeRecord

logger = logging.getLogger(__name__)


class Portfolio:
    """Manages multiple active positions and capital allocation.

    The portfolio tracks:
    - Open positions and their aggregate MTM
    - Closed trades (history)
    - Current equity = initial_capital + realized P&L + unrealized MTM
    - Margin usage across all positions
    - Commissions

    Parameters
    ----------
    initial_capital:
        Starting capital in INR.
    commission_per_lot:
        Commission charged per lot per leg on both entry and exit.
        Default is 20 INR per lot.
    """

    def __init__(
        self,
        initial_capital: float,
        commission_per_lot: float = 20.0,
    ) -> None:
        self._initial_capital = initial_capital
        self._commission_per_lot = commission_per_lot

        # Open positions keyed by position_id
        self._open_positions: dict[int, Position] = {}
        # Margin reserved per position
        self._position_margins: dict[int, float] = {}

        # Completed trades
        self._closed_trades: list[TradeRecord] = []

        # Running totals
        self._realized_pnl: float = 0.0
        self._total_commissions: float = 0.0
        self._cumulative_pnl: float = 0.0

        # Peak equity for drawdown calculation
        self._peak_equity: float = initial_capital

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def initial_capital(self) -> float:
        return self._initial_capital

    @property
    def realized_pnl(self) -> float:
        """Total realized P&L from closed trades (after commissions)."""
        return self._realized_pnl

    @property
    def unrealized_pnl(self) -> float:
        """Total unrealized MTM P&L from open positions."""
        return sum(p.mtm_pnl_inr() for p in self._open_positions.values())

    @property
    def total_commissions(self) -> float:
        """Total commissions paid so far."""
        return self._total_commissions

    @property
    def margin_used(self) -> float:
        """Total margin currently reserved for open positions."""
        return sum(self._position_margins.values())

    @property
    def current_equity(self) -> float:
        """Current portfolio equity value.

        equity = initial_capital + realized_pnl + unrealized_pnl - commissions
        """
        return (
            self._initial_capital
            + self._realized_pnl
            + self.unrealized_pnl
            - self._total_commissions
        )

    @property
    def available_capital(self) -> float:
        """Capital available for new positions.

        available = current_equity - margin_used
        Clamped to zero (cannot go negative).
        """
        return max(0.0, self.current_equity - self.margin_used)

    @property
    def num_open_positions(self) -> int:
        """Number of currently open positions."""
        return len(self._open_positions)

    @property
    def open_positions(self) -> dict[int, Position]:
        """Reference to the open positions dictionary."""
        return self._open_positions

    @property
    def closed_trades(self) -> list[TradeRecord]:
        """List of all closed trade records."""
        return self._closed_trades

    # ------------------------------------------------------------------
    # Position management
    # ------------------------------------------------------------------

    def open_position(self, position: Position, margin: float) -> bool:
        """Add a new position to the portfolio.

        Checks that sufficient capital is available before opening.
        Charges entry commissions.

        Parameters
        ----------
        position:
            The ``Position`` to add.
        margin:
            Estimated margin requirement for this position.

        Returns
        -------
        bool
            ``True`` if the position was successfully opened,
            ``False`` if insufficient capital.
        """
        if margin > self.available_capital:
            logger.info(
                "Insufficient capital for position %d: need %.0f, have %.0f",
                position.position_id, margin, self.available_capital,
            )
            return False

        # Calculate entry commissions (per lot per leg)
        entry_commission = self._calculate_commission(position)
        self._total_commissions += entry_commission

        self._open_positions[position.position_id] = position
        self._position_margins[position.position_id] = margin

        logger.debug(
            "Opened position %d (%s): margin=%.0f, commission=%.0f",
            position.position_id, position.strategy_name,
            margin, entry_commission,
        )
        return True

    def close_position(
        self,
        position_id: int,
        exit_date: date,
        exit_reason: str,
    ) -> Optional[TradeRecord]:
        """Close a position and record the trade.

        Charges exit commissions and updates realized P&L.

        Parameters
        ----------
        position_id:
            The ID of the position to close.
        exit_date:
            The date on which the position is being closed.
        exit_reason:
            The reason for closing.

        Returns
        -------
        TradeRecord | None
            The trade record, or ``None`` if the position was not found.
        """
        position = self._open_positions.pop(position_id, None)
        if position is None:
            logger.warning("Position %d not found for closing", position_id)
            return None

        margin = self._position_margins.pop(position_id, 0.0)

        # Generate trade record
        trade = position.close(exit_date, exit_reason)
        trade.margin_used = margin

        # Exit commissions
        exit_commission = self._calculate_commission(position)
        self._total_commissions += exit_commission

        # Update realized P&L (trade pnl minus round-trip commissions for this trade)
        round_trip_commission = self._calculate_commission(position) * 2
        self._realized_pnl += trade.total_pnl_inr

        self._closed_trades.append(trade)

        logger.debug(
            "Closed position %d (%s): pnl=%.0f INR, reason=%s",
            position_id, trade.strategy_name,
            trade.total_pnl_inr, exit_reason,
        )
        return trade

    # ------------------------------------------------------------------
    # MTM updates
    # ------------------------------------------------------------------

    def update_all_mtm(self, chain_df: pd.DataFrame) -> float:
        """Update mark-to-market on all open positions.

        Parameters
        ----------
        chain_df:
            The option chain DataFrame for the current trading day.

        Returns
        -------
        float
            Total daily P&L change across all positions (in INR).
        """
        prev_unrealized = self.unrealized_pnl

        for position in self._open_positions.values():
            position.update_prices(chain_df)

        new_unrealized = self.unrealized_pnl
        daily_change = new_unrealized - prev_unrealized
        return daily_change

    # ------------------------------------------------------------------
    # Exit checking
    # ------------------------------------------------------------------

    def check_exits(
        self,
        exit_condition: "ExitCondition",  # noqa: F821
        current_dte_map: dict[int, int],
        current_date: date,
    ) -> list[TradeRecord]:
        """Check all open positions for exit conditions.

        Parameters
        ----------
        exit_condition:
            The ``ExitCondition`` from the strategy definition.
        current_dte_map:
            Mapping from ``position_id`` to the current days-to-expiry
            for that position's nearest expiry.
        current_date:
            The current date in the backtest loop.

        Returns
        -------
        list[TradeRecord]
            List of trade records for positions that were closed.
        """
        closed: list[TradeRecord] = []
        # Iterate over a copy of keys since we modify the dict during iteration
        position_ids = list(self._open_positions.keys())

        for pid in position_ids:
            position = self._open_positions[pid]
            dte = current_dte_map.get(pid, 999)

            should, reason = position.should_exit_with_date(
                exit_condition, dte, current_date,
            )
            if should:
                trade = self.close_position(pid, current_date, reason)
                if trade is not None:
                    closed.append(trade)

        return closed

    # ------------------------------------------------------------------
    # Daily snapshot
    # ------------------------------------------------------------------

    def daily_snapshot(self, d: date) -> DailyEquity:
        """Generate a daily equity snapshot.

        Parameters
        ----------
        d:
            The date for this snapshot.

        Returns
        -------
        DailyEquity
            A snapshot of the portfolio state on this date.
        """
        equity = self.current_equity

        # Update peak equity for drawdown calculation
        if equity > self._peak_equity:
            self._peak_equity = equity

        drawdown = equity - self._peak_equity  # Negative or zero

        cumulative_pnl = equity - self._initial_capital

        return DailyEquity(
            date=d,
            equity=equity,
            daily_pnl=0.0,  # Will be set by the caller if needed
            cumulative_pnl=cumulative_pnl,
            open_positions=self.num_open_positions,
            margin_used=self.margin_used,
            mtm=self.unrealized_pnl,
            drawdown=drawdown,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _calculate_commission(self, position: Position) -> float:
        """Calculate one-way commission for a position.

        Commission = commission_per_lot * total_lots_across_all_legs.

        Parameters
        ----------
        position:
            The position to calculate commission for.

        Returns
        -------
        float
            Total one-way commission in INR.
        """
        total_lots = sum(leg.lots for leg in position.legs)
        return self._commission_per_lot * total_lots

    def __repr__(self) -> str:
        return (
            f"Portfolio(equity={self.current_equity:,.0f}, "
            f"open={self.num_open_positions}, "
            f"closed={len(self._closed_trades)}, "
            f"margin_used={self.margin_used:,.0f})"
        )
