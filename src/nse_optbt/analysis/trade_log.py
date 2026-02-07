"""Detailed trade log with per-leg breakdown and summary views.

Provides :class:`TradeLog` which wraps a :class:`BacktestResult` and
offers DataFrame exports, CSV output, and grouped summaries by month
or exit reason.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from ..engine.results import BacktestResult, TradeRecord


class TradeLog:
    """Detailed trade log with per-leg breakdown.

    Parameters
    ----------
    result:
        The :class:`BacktestResult` containing all completed trades.
    """

    def __init__(self, result: BacktestResult) -> None:
        self._result = result

    # ------------------------------------------------------------------
    # Full trade log
    # ------------------------------------------------------------------

    def to_dataframe(self) -> pd.DataFrame:
        """Return the full trade log as a DataFrame.

        Each row represents one complete trade with aggregated leg
        information.

        Returns
        -------
        pd.DataFrame
            Columns: trade_id, strategy, symbol, entry_date, exit_date,
            exit_reason, num_legs, entry_premium, exit_premium,
            pnl_points, pnl_inr, margin_used, holding_days,
            max_drawdown, max_profit, pnl_per_lot, is_winner.
        """
        if not self._result.trades:
            return pd.DataFrame()

        records: list[dict] = []
        for t in self._result.trades:
            records.append({
                "trade_id": t.trade_id,
                "strategy": t.strategy_name,
                "symbol": t.symbol,
                "entry_date": t.entry_date,
                "exit_date": t.exit_date,
                "exit_reason": t.exit_reason,
                "num_legs": len(t.legs),
                "entry_premium": t.entry_premium,
                "exit_premium": t.exit_premium,
                "pnl_points": t.total_pnl,
                "pnl_inr": t.total_pnl_inr,
                "margin_used": t.margin_used,
                "holding_days": t.holding_days,
                "max_drawdown": t.max_drawdown,
                "max_profit": t.max_profit,
                "pnl_per_lot": t.pnl_per_lot,
                "is_winner": t.is_winner,
            })

        df = pd.DataFrame(records)
        df["entry_date"] = pd.to_datetime(df["entry_date"])
        df["exit_date"] = pd.to_datetime(df["exit_date"])
        return df

    # ------------------------------------------------------------------
    # Per-leg detail
    # ------------------------------------------------------------------

    def legs_dataframe(self) -> pd.DataFrame:
        """Return a per-leg breakdown DataFrame.

        Each row represents a single option leg within a trade,
        linked to the parent trade by trade_id.

        Returns
        -------
        pd.DataFrame
            Columns: trade_id, leg_label, option_type, direction,
            strike, expiry_date, lots, lot_size, quantity,
            entry_price, exit_price, entry_date, exit_date, pnl.
        """
        if not self._result.trades:
            return pd.DataFrame()

        records: list[dict] = []
        for t in self._result.trades:
            for leg in t.legs:
                records.append({
                    "trade_id": t.trade_id,
                    "leg_label": leg.label,
                    "option_type": leg.option_type,
                    "direction": leg.direction,
                    "strike": leg.strike,
                    "expiry_date": leg.expiry_date,
                    "lots": leg.lots,
                    "lot_size": leg.lot_size,
                    "quantity": leg.quantity,
                    "entry_price": leg.entry_price,
                    "exit_price": leg.exit_price,
                    "entry_date": leg.entry_date,
                    "exit_date": leg.exit_date,
                    "pnl": leg.pnl,
                })

        df = pd.DataFrame(records)
        if not df.empty:
            df["entry_date"] = pd.to_datetime(df["entry_date"])
            df["exit_date"] = pd.to_datetime(df["exit_date"])
            df["expiry_date"] = pd.to_datetime(df["expiry_date"])
        return df

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def to_csv(self, path: str) -> None:
        """Export the full trade log to a CSV file.

        Parameters
        ----------
        path:
            File path for the output CSV.
        """
        df = self.to_dataframe()
        df.to_csv(path, index=False)

    # ------------------------------------------------------------------
    # Grouped summaries
    # ------------------------------------------------------------------

    def summary_by_month(self) -> pd.DataFrame:
        """Compute monthly P&L summary.

        Groups trades by the month of their exit date.

        Returns
        -------
        pd.DataFrame
            Columns: year_month, num_trades, winners, losers,
            win_rate, total_pnl, avg_pnl, max_pnl, min_pnl.
        """
        df = self.to_dataframe()
        if df.empty:
            return pd.DataFrame(columns=[
                "year_month", "num_trades", "winners", "losers",
                "win_rate", "total_pnl", "avg_pnl", "max_pnl", "min_pnl",
            ])

        df["year_month"] = df["exit_date"].dt.to_period("M")

        grouped = df.groupby("year_month").agg(
            num_trades=("pnl_inr", "count"),
            winners=("is_winner", "sum"),
            total_pnl=("pnl_inr", "sum"),
            avg_pnl=("pnl_inr", "mean"),
            max_pnl=("pnl_inr", "max"),
            min_pnl=("pnl_inr", "min"),
        ).reset_index()

        grouped["losers"] = grouped["num_trades"] - grouped["winners"]
        grouped["win_rate"] = (
            grouped["winners"] / grouped["num_trades"] * 100.0
        ).round(2)

        # Reorder columns
        grouped = grouped[[
            "year_month", "num_trades", "winners", "losers",
            "win_rate", "total_pnl", "avg_pnl", "max_pnl", "min_pnl",
        ]]
        return grouped

    def summary_by_exit_reason(self) -> pd.DataFrame:
        """Compute P&L summary grouped by exit reason.

        Returns
        -------
        pd.DataFrame
            Columns: exit_reason, num_trades, winners, losers,
            win_rate, total_pnl, avg_pnl.
        """
        df = self.to_dataframe()
        if df.empty:
            return pd.DataFrame(columns=[
                "exit_reason", "num_trades", "winners", "losers",
                "win_rate", "total_pnl", "avg_pnl",
            ])

        grouped = df.groupby("exit_reason").agg(
            num_trades=("pnl_inr", "count"),
            winners=("is_winner", "sum"),
            total_pnl=("pnl_inr", "sum"),
            avg_pnl=("pnl_inr", "mean"),
        ).reset_index()

        grouped["losers"] = grouped["num_trades"] - grouped["winners"]
        grouped["win_rate"] = (
            grouped["winners"] / grouped["num_trades"] * 100.0
        ).round(2)

        grouped = grouped[[
            "exit_reason", "num_trades", "winners", "losers",
            "win_rate", "total_pnl", "avg_pnl",
        ]]
        return grouped
