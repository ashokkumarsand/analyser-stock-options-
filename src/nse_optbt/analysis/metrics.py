"""Performance metrics computation for backtest results.

Computes a comprehensive set of risk and return metrics from a
:class:`BacktestResult`, including Sharpe ratio, Sortino ratio,
maximum drawdown, CAGR, Calmar ratio, win rate, profit factor,
and expectancy.

All calculations use numpy for numerical precision and vectorization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..engine.results import BacktestResult


@dataclass
class PerformanceMetrics:
    """Compute comprehensive performance metrics from backtest results.

    Parameters
    ----------
    result:
        The :class:`BacktestResult` from a completed backtest run.
    risk_free_rate:
        Annualized risk-free rate used for Sharpe and Sortino calculations.
        Default is 6.5% (typical Indian government bond yield).
    """

    result: BacktestResult
    risk_free_rate: float = 0.065

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _equity_series(self) -> np.ndarray:
        """Return equity values as a numpy array."""
        if not self.result.daily_equity:
            return np.array([self.result.initial_capital])
        return np.array([e.equity for e in self.result.daily_equity])

    def _daily_returns(self) -> np.ndarray:
        """Compute daily returns from the equity curve.

        Returns percentage daily returns (e.g. 0.01 for 1%).
        """
        equity = self._equity_series()
        if len(equity) < 2:
            return np.array([])
        # Avoid division by zero
        prev = equity[:-1]
        safe_prev = np.where(prev != 0, prev, 1.0)
        return (equity[1:] - prev) / safe_prev

    def _daily_pnl_array(self) -> np.ndarray:
        """Return daily P&L values as a numpy array."""
        if not self.result.daily_equity:
            return np.array([])
        return np.array([e.daily_pnl for e in self.result.daily_equity])

    def _trade_pnls(self) -> np.ndarray:
        """Return per-trade P&L (INR) as a numpy array."""
        if not self.result.trades:
            return np.array([])
        return np.array([t.total_pnl_inr for t in self.result.trades])

    def _num_calendar_days(self) -> int:
        """Return the number of calendar days in the backtest period."""
        delta = self.result.to_date - self.result.from_date
        return max(delta.days, 1)

    def _num_years(self) -> float:
        """Return the backtest duration in years (calendar basis)."""
        return self._num_calendar_days() / 365.25

    # ------------------------------------------------------------------
    # Return metrics
    # ------------------------------------------------------------------

    def total_pnl(self) -> float:
        """Total P&L in INR."""
        return float(self.result.total_pnl)

    def total_return_pct(self) -> float:
        """Total return as a percentage of initial capital."""
        if self.result.initial_capital == 0:
            return 0.0
        return (self.result.total_pnl / self.result.initial_capital) * 100.0

    def cagr(self) -> float:
        """Compound Annual Growth Rate.

        CAGR = (final_equity / initial_capital)^(1/years) - 1
        Returned as a percentage.
        """
        years = self._num_years()
        if years <= 0 or self.result.initial_capital <= 0:
            return 0.0
        ratio = self.result.final_equity / self.result.initial_capital
        if ratio <= 0:
            return -100.0
        return (np.power(ratio, 1.0 / years) - 1.0) * 100.0

    # ------------------------------------------------------------------
    # Risk-adjusted metrics
    # ------------------------------------------------------------------

    def sharpe_ratio(self) -> float:
        """Annualized Sharpe Ratio using daily returns.

        Sharpe = (mean_daily_return - rf_daily) / std_daily * sqrt(252)
        """
        daily_ret = self._daily_returns()
        if len(daily_ret) < 2:
            return 0.0
        rf_daily = self.risk_free_rate / 252.0
        excess = daily_ret - rf_daily
        std = np.std(excess, ddof=1)
        if std == 0:
            return 0.0
        return float(np.mean(excess) / std * np.sqrt(252))

    def sortino_ratio(self) -> float:
        """Annualized Sortino Ratio (only downside deviation).

        Sortino = (mean_daily_return - rf_daily) / downside_std * sqrt(252)
        """
        daily_ret = self._daily_returns()
        if len(daily_ret) < 2:
            return 0.0
        rf_daily = self.risk_free_rate / 252.0
        excess = daily_ret - rf_daily
        downside = excess[excess < 0]
        if len(downside) == 0:
            return float('inf') if np.mean(excess) > 0 else 0.0
        downside_std = np.sqrt(np.mean(downside ** 2))
        if downside_std == 0:
            return 0.0
        return float(np.mean(excess) / downside_std * np.sqrt(252))

    def calmar_ratio(self) -> float:
        """Calmar Ratio: CAGR / |Max Drawdown %|.

        A higher ratio indicates better risk-adjusted returns relative
        to the worst drawdown experienced.
        """
        mdd = abs(self.max_drawdown_pct())
        if mdd == 0:
            return 0.0
        return self.cagr() / mdd

    # ------------------------------------------------------------------
    # Drawdown metrics
    # ------------------------------------------------------------------

    def max_drawdown(self) -> float:
        """Maximum drawdown in absolute INR terms.

        The largest peak-to-trough decline in equity.
        """
        equity = self._equity_series()
        if len(equity) < 2:
            return 0.0
        running_max = np.maximum.accumulate(equity)
        drawdowns = equity - running_max  # negative values
        return float(np.min(drawdowns))

    def max_drawdown_pct(self) -> float:
        """Maximum drawdown as a percentage of peak equity.

        Returns a negative value (e.g. -15.0 for a 15% drawdown).
        """
        equity = self._equity_series()
        if len(equity) < 2:
            return 0.0
        running_max = np.maximum.accumulate(equity)
        safe_max = np.where(running_max != 0, running_max, 1.0)
        dd_pct = (equity - running_max) / safe_max * 100.0
        return float(np.min(dd_pct))

    # ------------------------------------------------------------------
    # Trade statistics
    # ------------------------------------------------------------------

    def win_rate(self) -> float:
        """Percentage of winning trades (P&L > 0)."""
        if self.result.num_trades == 0:
            return 0.0
        return (len(self.result.winners) / self.result.num_trades) * 100.0

    def profit_factor(self) -> float:
        """Gross profit divided by gross loss.

        Returns inf if there are no losing trades, 0 if no winning trades.
        """
        winners_pnl = sum(t.total_pnl_inr for t in self.result.winners)
        losers_pnl = sum(abs(t.total_pnl_inr) for t in self.result.losers)
        if losers_pnl == 0:
            return float('inf') if winners_pnl > 0 else 0.0
        return winners_pnl / losers_pnl

    def avg_winner(self) -> float:
        """Average P&L of winning trades (INR)."""
        if not self.result.winners:
            return 0.0
        return float(np.mean([t.total_pnl_inr for t in self.result.winners]))

    def avg_loser(self) -> float:
        """Average P&L of losing trades (INR, will be negative)."""
        if not self.result.losers:
            return 0.0
        return float(np.mean([t.total_pnl_inr for t in self.result.losers]))

    def avg_holding_days(self) -> float:
        """Average number of days trades are held."""
        if not self.result.trades:
            return 0.0
        return float(np.mean([t.holding_days for t in self.result.trades]))

    def expectancy(self) -> float:
        """Expected P&L per trade (INR).

        expectancy = (win_rate * avg_winner) + ((1 - win_rate) * avg_loser)
        """
        if self.result.num_trades == 0:
            return 0.0
        return float(np.mean(self._trade_pnls()))

    def return_on_margin(self) -> float:
        """Total P&L as a percentage of average margin used.

        Provides a measure of capital efficiency.
        """
        margins = [t.margin_used for t in self.result.trades if t.margin_used > 0]
        if not margins:
            return 0.0
        avg_margin = float(np.mean(margins))
        if avg_margin == 0:
            return 0.0
        return (self.total_pnl() / avg_margin) * 100.0

    # ------------------------------------------------------------------
    # Streak analysis
    # ------------------------------------------------------------------

    def _consecutive_count(self, condition_fn) -> int:
        """Return the max consecutive count of trades satisfying condition_fn."""
        if not self.result.trades:
            return 0
        max_streak = 0
        current_streak = 0
        for t in self.result.trades:
            if condition_fn(t):
                current_streak += 1
                max_streak = max(max_streak, current_streak)
            else:
                current_streak = 0
        return max_streak

    def max_consecutive_wins(self) -> int:
        """Maximum number of consecutive winning trades."""
        return self._consecutive_count(lambda t: t.is_winner)

    def max_consecutive_losses(self) -> int:
        """Maximum number of consecutive losing trades."""
        return self._consecutive_count(lambda t: not t.is_winner)

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def compute_all(self) -> dict:
        """Compute all metrics and return as a dictionary.

        Returns
        -------
        dict
            A flat dictionary of metric_name -> value.
        """
        return {
            "total_pnl": self.total_pnl(),
            "total_return_pct": self.total_return_pct(),
            "cagr": self.cagr(),
            "sharpe_ratio": self.sharpe_ratio(),
            "sortino_ratio": self.sortino_ratio(),
            "max_drawdown": self.max_drawdown(),
            "max_drawdown_pct": self.max_drawdown_pct(),
            "win_rate": self.win_rate(),
            "profit_factor": self.profit_factor(),
            "avg_winner": self.avg_winner(),
            "avg_loser": self.avg_loser(),
            "avg_holding_days": self.avg_holding_days(),
            "expectancy": self.expectancy(),
            "num_trades": self.result.num_trades,
            "num_winners": len(self.result.winners),
            "num_losers": len(self.result.losers),
            "return_on_margin": self.return_on_margin(),
            "calmar_ratio": self.calmar_ratio(),
            "max_consecutive_wins": self.max_consecutive_wins(),
            "max_consecutive_losses": self.max_consecutive_losses(),
        }

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def summary_text(self) -> str:
        """Return a pretty-printed text summary of all metrics.

        Suitable for console output or logging.
        """
        m = self.compute_all()
        separator = "=" * 55
        lines = [
            separator,
            f"  PERFORMANCE SUMMARY: {self.result.strategy_name}",
            f"  {self.result.symbol} | {self.result.from_date} to {self.result.to_date}",
            separator,
            "",
            "  RETURNS",
            f"    Total P&L              : INR {m['total_pnl']:>14,.2f}",
            f"    Total Return           : {m['total_return_pct']:>10.2f}%",
            f"    CAGR                   : {m['cagr']:>10.2f}%",
            f"    Return on Margin       : {m['return_on_margin']:>10.2f}%",
            "",
            "  RISK-ADJUSTED",
            f"    Sharpe Ratio           : {m['sharpe_ratio']:>10.3f}",
            f"    Sortino Ratio          : {m['sortino_ratio']:>10.3f}",
            f"    Calmar Ratio           : {m['calmar_ratio']:>10.3f}",
            "",
            "  DRAWDOWN",
            f"    Max Drawdown           : INR {m['max_drawdown']:>14,.2f}",
            f"    Max Drawdown %         : {m['max_drawdown_pct']:>10.2f}%",
            "",
            "  TRADE STATISTICS",
            f"    Total Trades           : {m['num_trades']:>10d}",
            f"    Winners                : {m['num_winners']:>10d}",
            f"    Losers                 : {m['num_losers']:>10d}",
            f"    Win Rate               : {m['win_rate']:>10.2f}%",
            f"    Profit Factor          : {m['profit_factor']:>10.3f}",
            f"    Avg Winner             : INR {m['avg_winner']:>14,.2f}",
            f"    Avg Loser              : INR {m['avg_loser']:>14,.2f}",
            f"    Expectancy / Trade     : INR {m['expectancy']:>14,.2f}",
            f"    Avg Holding Days       : {m['avg_holding_days']:>10.1f}",
            f"    Max Consec Wins        : {m['max_consecutive_wins']:>10d}",
            f"    Max Consec Losses      : {m['max_consecutive_losses']:>10d}",
            "",
            separator,
        ]
        return "\n".join(lines)
