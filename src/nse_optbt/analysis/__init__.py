"""Analysis sub-package for NSE Options Backtesting.

Provides performance metrics, trade logging, comparison, and
report generation utilities.
"""

from .comparison import BacktestComparison
from .metrics import PerformanceMetrics
from .report import ReportGenerator
from .trade_log import TradeLog

__all__ = [
    "PerformanceMetrics",
    "TradeLog",
    "BacktestComparison",
    "ReportGenerator",
]
