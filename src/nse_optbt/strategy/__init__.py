"""Strategy framework for NSE Options Backtesting.

Public API
----------
Core types:
    OptionLeg, OptionType, Direction, StrikeSelection, StrikeSelectionMethod
Signals:
    EntryCondition, ExitCondition, EntryTiming, ExitReason
Strategy:
    Strategy, StrategyBuilder
Selection:
    resolve_strike, snap_to_strike, resolve_strategy_strikes
Presets:
    presets module with 12 ready-made strategies
"""

from .leg import (
    Direction,
    OptionLeg,
    OptionType,
    StrikeSelection,
    StrikeSelectionMethod,
)
from .signals import (
    EntryCondition,
    EntryTiming,
    ExitCondition,
    ExitReason,
)
from .strategy import Strategy
from .builder import StrategyBuilder
from .selector import resolve_strike, resolve_strategy_strikes, snap_to_strike
from . import presets

__all__ = [
    # leg
    "OptionType",
    "Direction",
    "StrikeSelectionMethod",
    "StrikeSelection",
    "OptionLeg",
    # signals
    "EntryTiming",
    "ExitReason",
    "EntryCondition",
    "ExitCondition",
    # strategy
    "Strategy",
    # builder
    "StrategyBuilder",
    # selector
    "resolve_strike",
    "snap_to_strike",
    "resolve_strategy_strikes",
    # presets
    "presets",
]
