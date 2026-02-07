from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class EntryTiming(str, Enum):
    EVERY_EXPIRY = "every_expiry"      # Enter at every new expiry cycle
    DTE_RANGE = "dte_range"            # Enter when DTE is in range
    DAILY = "daily"                     # Enter every trading day (with max positions)
    SIGNAL = "signal"                   # Custom signal (future)


class ExitReason(str, Enum):
    EXPIRY = "expiry"
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    DTE = "dte"
    TRAILING_STOP = "trailing_stop"
    MAX_HOLDING = "max_holding"


@dataclass
class EntryCondition:
    timing: EntryTiming = EntryTiming.DTE_RANGE
    dte_min: int = 15          # Minimum DTE to enter
    dte_max: int = 35          # Maximum DTE to enter
    max_positions: int = 1     # Max concurrent positions
    entry_time: str = "open"   # "open" or "close" - which price to use


@dataclass
class ExitCondition:
    exit_at_expiry: bool = True
    exit_dte: Optional[int] = 1          # Exit N days before expiry
    stop_loss_pct: Optional[float] = None     # Stop loss as % of premium received (e.g., 100 = 1x premium)
    take_profit_pct: Optional[float] = None   # Take profit as % of max profit
    trailing_stop_pct: Optional[float] = None # Trailing stop as % from peak P&L
    max_holding_days: Optional[int] = None    # Max days to hold
    stop_loss_points: Optional[float] = None  # Absolute points stop loss on total P&L
    take_profit_points: Optional[float] = None # Absolute points take profit
