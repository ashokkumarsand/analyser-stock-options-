"""Backtesting engine for NSE options strategies.

Public API
----------
- ``Backtester`` -- main backtest runner
- ``BacktestResult``, ``TradeRecord``, ``LegRecord``, ``DailyEquity`` -- result containers
- ``Position``, ``ResolvedLeg`` -- position tracking
- ``Portfolio`` -- portfolio management
- ``SlippageModel``, ``get_slippage_model`` -- execution slippage
- ``estimate_margin`` -- simplified margin estimation
"""

from .backtest import Backtester
from .execution import (
    FixedBpsSlippage,
    FixedPointsSlippage,
    NoSlippage,
    PercentageSlippage,
    SlippageModel,
    get_slippage_model,
)
from .margin import estimate_margin
from .portfolio import Portfolio
from .position import Position, ResolvedLeg
from .results import BacktestResult, DailyEquity, LegRecord, TradeRecord

__all__ = [
    "Backtester",
    "BacktestResult",
    "DailyEquity",
    "LegRecord",
    "TradeRecord",
    "Position",
    "ResolvedLeg",
    "Portfolio",
    "SlippageModel",
    "NoSlippage",
    "FixedBpsSlippage",
    "FixedPointsSlippage",
    "PercentageSlippage",
    "get_slippage_model",
    "estimate_margin",
]
