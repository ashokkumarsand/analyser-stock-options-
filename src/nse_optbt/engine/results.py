"""Backtest result containers.

Defines the data classes that hold the output of a backtest run:

- ``LegRecord`` -- a single option leg within a trade
- ``TradeRecord`` -- a complete trade (all legs together)
- ``DailyEquity`` -- daily portfolio equity snapshot
- ``BacktestResult`` -- the top-level container with trades + equity curve
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import pandas as pd


@dataclass
class LegRecord:
    """Record of a single option leg within a trade."""

    option_type: str          # CE or PE
    direction: str            # BUY or SELL
    strike: float
    expiry_date: date
    lots: int
    lot_size: int
    entry_price: float
    exit_price: float
    entry_date: date
    exit_date: date
    pnl: float               # P&L for this leg
    label: str = ""

    @property
    def quantity(self) -> int:
        return self.lots * self.lot_size

    @property
    def is_buy(self) -> bool:
        return self.direction == "BUY"


@dataclass
class TradeRecord:
    """Record of a complete trade (all legs together)."""

    trade_id: int
    strategy_name: str
    symbol: str
    entry_date: date
    exit_date: date
    exit_reason: str          # expiry, stop_loss, take_profit, etc.
    legs: list[LegRecord] = field(default_factory=list)
    entry_premium: float = 0  # Net premium at entry (positive = credit)
    exit_premium: float = 0   # Net premium at exit
    total_pnl: float = 0      # Total P&L in points
    total_pnl_inr: float = 0  # Total P&L in INR
    margin_used: float = 0    # Estimated margin
    max_drawdown: float = 0   # Max adverse movement during trade
    max_profit: float = 0     # Max favorable movement during trade
    holding_days: int = 0

    @property
    def pnl_per_lot(self) -> float:
        total_lots = sum(abs(leg.lots) for leg in self.legs) / 2 or 1
        return self.total_pnl / total_lots

    @property
    def is_winner(self) -> bool:
        return self.total_pnl > 0


@dataclass
class DailyEquity:
    """Daily portfolio equity snapshot."""

    date: date
    equity: float           # Current equity value
    daily_pnl: float        # P&L for the day
    cumulative_pnl: float   # Cumulative P&L
    open_positions: int     # Number of open positions
    margin_used: float      # Total margin in use
    mtm: float              # Mark-to-market of open positions
    drawdown: float         # Current drawdown from peak


@dataclass
class BacktestResult:
    """Complete backtest result container."""

    strategy_name: str
    symbol: str
    from_date: date
    to_date: date
    initial_capital: float
    trades: list[TradeRecord] = field(default_factory=list)
    daily_equity: list[DailyEquity] = field(default_factory=list)

    @property
    def num_trades(self) -> int:
        return len(self.trades)

    @property
    def winners(self) -> list[TradeRecord]:
        return [t for t in self.trades if t.is_winner]

    @property
    def losers(self) -> list[TradeRecord]:
        return [t for t in self.trades if not t.is_winner]

    @property
    def total_pnl(self) -> float:
        return sum(t.total_pnl_inr for t in self.trades)

    @property
    def final_equity(self) -> float:
        return self.initial_capital + self.total_pnl

    def to_trades_df(self) -> pd.DataFrame:
        """Convert trades to DataFrame."""
        if not self.trades:
            return pd.DataFrame()
        records = []
        for t in self.trades:
            records.append({
                'trade_id': t.trade_id,
                'strategy': t.strategy_name,
                'symbol': t.symbol,
                'entry_date': t.entry_date,
                'exit_date': t.exit_date,
                'exit_reason': t.exit_reason,
                'num_legs': len(t.legs),
                'entry_premium': t.entry_premium,
                'exit_premium': t.exit_premium,
                'pnl_points': t.total_pnl,
                'pnl_inr': t.total_pnl_inr,
                'margin_used': t.margin_used,
                'holding_days': t.holding_days,
                'max_drawdown': t.max_drawdown,
            })
        return pd.DataFrame(records)

    def to_equity_df(self) -> pd.DataFrame:
        """Convert daily equity to DataFrame."""
        if not self.daily_equity:
            return pd.DataFrame()
        return pd.DataFrame([
            {
                'date': e.date,
                'equity': e.equity,
                'daily_pnl': e.daily_pnl,
                'cumulative_pnl': e.cumulative_pnl,
                'open_positions': e.open_positions,
                'margin_used': e.margin_used,
                'drawdown': e.drawdown,
            }
            for e in self.daily_equity
        ])
