"""Visualization sub-package for NSE Options Backtesting.

Provides payoff diagrams, equity curve plots, Greeks profiles,
OI analysis charts, and IV visualizations.
"""

from .equity import plot_daily_pnl, plot_equity_curve, plot_monthly_returns
from .greeks_viz import plot_delta_exposure, plot_greeks_profile
from .iv_viz import (
    plot_iv_percentile,
    plot_iv_smile,
    plot_iv_surface,
    plot_iv_term_structure,
)
from .oi_analysis import plot_oi_buildup, plot_oi_change, plot_pcr_trend
from .payoff import plot_payoff_at_expiry, plot_payoff_with_greeks

__all__ = [
    "plot_payoff_at_expiry",
    "plot_payoff_with_greeks",
    "plot_equity_curve",
    "plot_monthly_returns",
    "plot_daily_pnl",
    "plot_greeks_profile",
    "plot_delta_exposure",
    "plot_oi_buildup",
    "plot_oi_change",
    "plot_pcr_trend",
    "plot_iv_smile",
    "plot_iv_term_structure",
    "plot_iv_surface",
    "plot_iv_percentile",
]
