"""Compare multiple backtest results side-by-side.

Provides :class:`BacktestComparison` which accepts a list of
:class:`BacktestResult` objects and produces comparative metric tables,
combined equity curve DataFrames, and best-of lookups.
"""

from __future__ import annotations

import pandas as pd

from ..engine.results import BacktestResult
from .metrics import PerformanceMetrics


class BacktestComparison:
    """Compare multiple backtest results.

    Parameters
    ----------
    results:
        A list of :class:`BacktestResult` objects to compare.
        Each must have a unique ``strategy_name`` for clarity.
    risk_free_rate:
        Annualized risk-free rate for Sharpe/Sortino calculations.
    """

    def __init__(
        self,
        results: list[BacktestResult],
        risk_free_rate: float = 0.065,
    ) -> None:
        if not results:
            raise ValueError("At least one BacktestResult is required")
        self._results = results
        self._risk_free_rate = risk_free_rate

        # Pre-compute metrics for every result
        self._metrics: list[dict] = []
        self._perf_objs: list[PerformanceMetrics] = []
        for r in self._results:
            pm = PerformanceMetrics(result=r, risk_free_rate=risk_free_rate)
            self._perf_objs.append(pm)
            self._metrics.append(pm.compute_all())

    @property
    def results(self) -> list[BacktestResult]:
        return self._results

    # ------------------------------------------------------------------
    # Side-by-side metrics
    # ------------------------------------------------------------------

    def metrics_table(self) -> pd.DataFrame:
        """Return a side-by-side metrics comparison table.

        Each column is a strategy; each row is a metric.

        Returns
        -------
        pd.DataFrame
            Index = metric names, columns = strategy names.
        """
        data: dict[str, dict] = {}
        for result, m in zip(self._results, self._metrics):
            label = f"{result.strategy_name} ({result.symbol})"
            data[label] = m

        df = pd.DataFrame(data)
        return df

    # ------------------------------------------------------------------
    # Combined equity curves
    # ------------------------------------------------------------------

    def equity_comparison_df(self) -> pd.DataFrame:
        """Return combined equity curves for all results.

        The DataFrame is indexed by date with one column per strategy
        containing the equity value.

        Returns
        -------
        pd.DataFrame
            Index = date, columns = strategy names with equity values.
        """
        frames: list[pd.DataFrame] = []
        for result in self._results:
            eq_df = result.to_equity_df()
            if eq_df.empty:
                continue
            label = f"{result.strategy_name} ({result.symbol})"
            eq_df = eq_df[["date", "equity"]].copy()
            eq_df = eq_df.rename(columns={"equity": label})
            eq_df["date"] = pd.to_datetime(eq_df["date"])
            eq_df = eq_df.set_index("date")
            frames.append(eq_df)

        if not frames:
            return pd.DataFrame()

        # Outer join so all dates are included; forward-fill gaps
        combined = frames[0]
        for f in frames[1:]:
            combined = combined.join(f, how="outer")
        combined = combined.sort_index().ffill()
        return combined

    # ------------------------------------------------------------------
    # Best-of lookup
    # ------------------------------------------------------------------

    def best_by(self, metric: str) -> BacktestResult:
        """Find the best result by a given metric.

        For most metrics, "best" means the highest value.  For
        ``max_drawdown`` and ``max_drawdown_pct`` (which are negative),
        "best" means the value closest to zero (least negative).

        Parameters
        ----------
        metric:
            The metric name (must be a key in the dict returned by
            :meth:`PerformanceMetrics.compute_all`).

        Returns
        -------
        BacktestResult
            The result with the best value for the requested metric.

        Raises
        ------
        KeyError
            If the metric name is not recognized.
        """
        # Validate metric name
        if metric not in self._metrics[0]:
            available = sorted(self._metrics[0].keys())
            raise KeyError(
                f"Unknown metric '{metric}'. "
                f"Available: {available}"
            )

        # For drawdown metrics, closer to zero is better
        minimize_metrics = {"max_drawdown", "max_drawdown_pct", "avg_loser"}
        # For these, the "best" is the one with the highest (least negative) value
        # For max_consecutive_losses, the best is the lowest
        lower_is_better = {"max_consecutive_losses"}

        values = [m[metric] for m in self._metrics]

        if metric in minimize_metrics:
            # Best = highest value (closest to 0 since these are negative)
            best_idx = int(max(range(len(values)), key=lambda i: values[i]))
        elif metric in lower_is_better:
            best_idx = int(min(range(len(values)), key=lambda i: values[i]))
        else:
            best_idx = int(max(range(len(values)), key=lambda i: values[i]))

        return self._results[best_idx]

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary_text(self) -> str:
        """Return a text summary comparing all strategies.

        Returns
        -------
        str
            A formatted comparison table.
        """
        table = self.metrics_table()
        # Format key metrics for quick comparison
        key_metrics = [
            "total_pnl", "total_return_pct", "cagr",
            "sharpe_ratio", "sortino_ratio", "max_drawdown_pct",
            "win_rate", "profit_factor", "num_trades",
        ]
        filtered = table.loc[table.index.isin(key_metrics)]
        return filtered.to_string()
