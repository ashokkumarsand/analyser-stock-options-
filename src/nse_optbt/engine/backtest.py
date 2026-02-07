"""Main backtesting engine.

The ``Backtester`` class drives the core simulation loop: iterating over
trading days, loading option chain data, resolving strikes, managing
positions, and collecting results.

Typical usage::

    from nse_optbt.engine.backtest import Backtester
    from nse_optbt.data.storage import ParquetStore
    from nse_optbt.strategy.strategy import Strategy

    store = ParquetStore()
    strategy = build_my_strategy()

    bt = Backtester(
        strategy=strategy,
        symbol="NIFTY",
        from_date=date(2023, 1, 1),
        to_date=date(2023, 12, 31),
        store=store,
        capital=1_000_000,
    )
    result = bt.run()
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Optional

import pandas as pd

from ..config import get_config
from ..data.storage import ParquetStore
from ..strategy.leg import Direction, OptionLeg, OptionType
from ..strategy.selector import resolve_strategy_strikes
from ..strategy.signals import EntryCondition, EntryTiming, ExitCondition
from ..strategy.strategy import Strategy
from .execution import NoSlippage, SlippageModel, get_slippage_model
from .margin import estimate_margin
from .portfolio import Portfolio
from .position import Position, ResolvedLeg
from .results import BacktestResult, DailyEquity, TradeRecord

logger = logging.getLogger(__name__)

# Try to import tqdm for progress bars; fall back to a no-op wrapper
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return iterable


class Backtester:
    """Core backtesting engine with daily simulation loop.

    Parameters
    ----------
    strategy:
        The options strategy to backtest.
    symbol:
        Underlying symbol (e.g. ``"NIFTY"``, ``"BANKNIFTY"``).
    from_date:
        Start date of the backtest (inclusive).
    to_date:
        End date of the backtest (inclusive).
    store:
        Parquet data store for reading option chain data.
    capital:
        Initial capital in INR.
    slippage:
        Slippage model to apply to trade prices.  If ``None``, the
        default from config is used.
    commission_per_lot:
        Commission per lot per leg (entry + exit).
    """

    def __init__(
        self,
        strategy: Strategy,
        symbol: str,
        from_date: date,
        to_date: date,
        store: ParquetStore,
        capital: float = 1_000_000,
        slippage: Optional[SlippageModel] = None,
        commission_per_lot: float = 20.0,
    ) -> None:
        # Validate strategy
        errors = strategy.validate()
        if errors:
            raise ValueError(
                f"Invalid strategy '{strategy.name}': {'; '.join(errors)}"
            )

        self._strategy = strategy
        self._symbol = symbol.upper()
        self._from_date = from_date
        self._to_date = to_date
        self._store = store
        self._capital = capital
        self._commission_per_lot = commission_per_lot

        # Resolve slippage model
        if slippage is not None:
            self._slippage = slippage
        else:
            try:
                cfg = get_config()
                self._slippage = get_slippage_model(
                    cfg.backtest.slippage_model,
                    bps=cfg.backtest.slippage_bps,
                )
            except Exception:
                self._slippage = NoSlippage()

        # Internal state
        self._next_position_id = 1
        self._lot_size: Optional[int] = None
        self._strike_interval: float = 50.0

        # Try to load symbol-specific config
        try:
            cfg = get_config()
            sym_cfg = cfg.get_symbol(self._symbol)
            self._strike_interval = float(sym_cfg.strike_interval)
        except (KeyError, Exception):
            pass

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self) -> BacktestResult:
        """Execute the backtest.

        Main daily loop:

        1. Load option chain for the day from store
        2. Get underlying close price
        3. Update MTM on all open positions
        4. Check exit conditions on all open positions; close if triggered
        5. Check entry conditions; open new position if triggered
           a. Resolve strategy strikes from current option chain
           b. Get entry prices (with slippage)
           c. Estimate margin
           d. Open position if sufficient capital
        6. Record daily equity snapshot

        Returns
        -------
        BacktestResult
            Complete backtest results with all trades and equity curve.
        """
        logger.info(
            "Starting backtest: %s on %s from %s to %s, capital=%.0f",
            self._strategy.name, self._symbol,
            self._from_date, self._to_date, self._capital,
        )

        portfolio = Portfolio(
            initial_capital=self._capital,
            commission_per_lot=self._commission_per_lot,
        )

        # Get trading days from the underlying data
        trading_days = self._get_trading_days()
        if not trading_days:
            logger.warning("No trading days found for %s in range", self._symbol)
            return self._build_result(portfolio)

        logger.info("Found %d trading days", len(trading_days))

        # Resolve lot size for the backtest period
        self._lot_size = self._resolve_lot_size()
        if self._lot_size is None:
            logger.warning(
                "Could not resolve lot size for %s, using default 50",
                self._symbol,
            )
            self._lot_size = 50

        # Track previous day's equity for daily P&L calculation
        prev_equity = self._capital
        daily_snapshots: list[DailyEquity] = []

        # Main daily loop
        for d in tqdm(trading_days, desc=f"Backtesting {self._strategy.name}"):
            # Step 1: Load option chain
            chain_df = self._store.get_option_chain(self._symbol, d)
            if chain_df.empty:
                logger.debug("No option data for %s on %s, skipping", self._symbol, d)
                continue

            # Step 2: Get underlying close price
            spot = self._get_spot_price(chain_df, d)
            if spot is None:
                logger.debug("No spot price for %s on %s, skipping", self._symbol, d)
                continue

            # Step 3: Update MTM on all open positions
            portfolio.update_all_mtm(chain_df)

            # Step 4: Check exit conditions
            dte_map = self._get_dte_for_positions(d, portfolio)
            closed_trades = portfolio.check_exits(
                self._strategy.exit, dte_map, d,
            )
            for trade in closed_trades:
                logger.debug(
                    "Closed trade %d on %s: %s, pnl=%.0f",
                    trade.trade_id, d, trade.exit_reason, trade.total_pnl_inr,
                )

            # Step 5: Check entry conditions and open new positions
            if self._should_enter(d, chain_df, portfolio):
                position = self._resolve_and_enter(d, chain_df, spot, portfolio)
                if position is not None:
                    logger.debug(
                        "Opened position %d on %s: %s",
                        position.position_id, d, position,
                    )

            # Step 6: Record daily equity snapshot
            snapshot = portfolio.daily_snapshot(d)
            # Calculate actual daily P&L
            current_equity = portfolio.current_equity
            snapshot.daily_pnl = current_equity - prev_equity
            prev_equity = current_equity

            # Update cumulative P&L on the snapshot
            snapshot.cumulative_pnl = current_equity - self._capital
            daily_snapshots.append(snapshot)

        # Close any remaining open positions at the end of the backtest
        self._close_remaining_positions(portfolio, trading_days[-1] if trading_days else self._to_date)

        result = self._build_result(portfolio, daily_snapshots)
        logger.info(
            "Backtest complete: %d trades, total P&L=%.0f INR, "
            "final equity=%.0f",
            result.num_trades, result.total_pnl, result.final_equity,
        )
        return result

    # ------------------------------------------------------------------
    # Entry logic
    # ------------------------------------------------------------------

    def _should_enter(
        self,
        d: date,
        chain_df: pd.DataFrame,
        portfolio: Portfolio,
    ) -> bool:
        """Determine whether to enter a new position on this day.

        Checks:
        - Maximum concurrent positions not exceeded
        - Entry timing conditions met (DTE range, expiry cycle, daily)
        - Sufficient capital available

        Parameters
        ----------
        d:
            Current trading date.
        chain_df:
            Option chain for the day.
        portfolio:
            Current portfolio state.

        Returns
        -------
        bool
            ``True`` if a new entry should be attempted.
        """
        entry = self._strategy.entry

        # Check max positions
        if portfolio.num_open_positions >= entry.max_positions:
            return False

        # Check entry timing
        timing = entry.timing

        if timing == EntryTiming.DAILY:
            return True

        if timing == EntryTiming.DTE_RANGE:
            # Find any expiry with DTE in the target range
            expiries = self._get_sorted_expiries(chain_df, d)
            for expiry in expiries:
                dte = (expiry - d).days
                if entry.dte_min <= dte <= entry.dte_max:
                    return True
            return False

        if timing == EntryTiming.EVERY_EXPIRY:
            # Find any expiry in range that we don't already have a position for
            expiries = self._get_sorted_expiries(chain_df, d)
            for expiry in expiries:
                dte = (expiry - d).days
                if not (entry.dte_min <= dte <= entry.dte_max):
                    continue
                # Check that we don't already have a position for this expiry
                already_open = False
                for pos in portfolio.open_positions.values():
                    for leg in pos.legs:
                        if leg.expiry_date == expiry:
                            already_open = True
                            break
                    if already_open:
                        break
                if not already_open:
                    return True
            return False

        if timing == EntryTiming.SIGNAL:
            # Custom signal -- not implemented yet
            return False

        return False

    def _resolve_and_enter(
        self,
        d: date,
        chain_df: pd.DataFrame,
        spot: float,
        portfolio: Portfolio,
    ) -> Optional[Position]:
        """Resolve strategy strikes and open a new position.

        Parameters
        ----------
        d:
            Current trading date.
        chain_df:
            Option chain for the day.
        spot:
            Current underlying spot price.
        portfolio:
            Current portfolio.

        Returns
        -------
        Position | None
            The opened position, or ``None`` if the entry failed
            (e.g. missing data, insufficient capital).
        """
        # Resolve strikes for each leg
        try:
            resolved_pairs = resolve_strategy_strikes(
                strategy=self._strategy,
                spot=spot,
                chain_df=chain_df,
                strike_interval=self._strike_interval,
            )
        except (ValueError, KeyError) as exc:
            logger.debug("Strike resolution failed on %s: %s", d, exc)
            return None

        # Find the target expiry for each leg
        expiry_dates = self._get_sorted_expiries(chain_df, d)
        if not expiry_dates:
            logger.debug("No valid expiry dates found on %s", d)
            return None

        # Find the base expiry that falls within the DTE entry range
        entry = self._strategy.entry
        base_expiry_idx = 0
        for i, exp in enumerate(expiry_dates):
            dte = (exp - d).days
            if entry.dte_min <= dte <= entry.dte_max:
                base_expiry_idx = i
                break

        # Build resolved legs
        resolved_legs: list[ResolvedLeg] = []
        for leg, strike in resolved_pairs:
            # Select expiry: base_expiry_idx + expiry_offset for calendar spreads etc.
            expiry_idx = min(base_expiry_idx + leg.expiry_offset, len(expiry_dates) - 1)
            expiry = expiry_dates[expiry_idx]

            # Get entry price from chain
            entry_price = self._get_option_price(
                chain_df, strike, leg.option_type.value, expiry,
                self._strategy.entry.entry_time,
            )
            if entry_price is None or entry_price <= 0:
                logger.debug(
                    "No valid price for %s %s %.0f exp=%s on %s",
                    leg.option_type.value, leg.direction.value,
                    strike, expiry, d,
                )
                return None

            # Apply slippage
            entry_price = self._slippage.apply(entry_price, leg.direction.value)

            resolved_leg = ResolvedLeg(
                option_type=leg.option_type.value,
                direction=leg.direction.value,
                strike=strike,
                expiry_date=expiry,
                lots=leg.lots,
                lot_size=self._lot_size,
                entry_price=entry_price,
                current_price=entry_price,
                label=leg.label,
            )
            resolved_legs.append(resolved_leg)

        if not resolved_legs:
            return None

        # Create position
        position = Position(
            position_id=self._next_position_id,
            strategy_name=self._strategy.name,
            symbol=self._symbol,
            entry_date=d,
            legs=resolved_legs,
            lot_size=self._lot_size,
        )
        self._next_position_id += 1

        # Estimate margin
        margin = estimate_margin(
            legs=resolved_legs,
            spot=spot,
            lot_size=self._lot_size,
            symbol=self._symbol,
        )

        # Open position in portfolio
        success = portfolio.open_position(position, margin)
        if not success:
            self._next_position_id -= 1  # Revert ID
            return None

        return position

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _get_trading_days(self) -> list[date]:
        """Get the list of trading days from underlying data.

        Falls back to option chain dates if underlying data is not
        available.

        Returns
        -------
        list[date]
            Sorted list of trading dates in the backtest range.
        """
        # Try underlying data first
        underlying_df = self._store.read_underlying(
            self._symbol, self._from_date, self._to_date,
        )
        if not underlying_df.empty:
            dates = pd.to_datetime(underlying_df["date"]).dt.date.unique().tolist()
            return sorted(d for d in dates if self._from_date <= d <= self._to_date)

        # Fall back to option chain dates
        options_df = self._store.read_options(
            self._symbol, self._from_date, self._to_date,
        )
        if not options_df.empty:
            dates = pd.to_datetime(options_df["date"]).dt.date.unique().tolist()
            return sorted(d for d in dates if self._from_date <= d <= self._to_date)

        return []

    def _resolve_lot_size(self) -> Optional[int]:
        """Resolve the lot size for the symbol during the backtest period.

        Tries the config first, then the metadata store.

        Returns
        -------
        int | None
            The lot size, or ``None`` if it could not be determined.
        """
        try:
            cfg = get_config()
            return cfg.resolve_lot_size(self._symbol, self._from_date)
        except (ValueError, KeyError):
            pass

        # Try metadata store
        try:
            from ..data.metadata import MetadataStore
            meta = MetadataStore()
            lot_size = meta.get_lot_size(self._symbol, self._from_date)
            meta.close()
            return lot_size
        except Exception:
            pass

        return None

    def _get_spot_price(
        self,
        chain_df: pd.DataFrame,
        d: date,
    ) -> Optional[float]:
        """Get the underlying spot/close price for a given date.

        First checks the ``underlying_close`` column in the option chain.
        Falls back to reading from the underlying data store.

        Parameters
        ----------
        chain_df:
            Option chain for the day.
        d:
            Trading date.

        Returns
        -------
        float | None
            The spot price, or ``None`` if unavailable.
        """
        # Try underlying_close column from option chain
        if "underlying_close" in chain_df.columns:
            close_vals = chain_df["underlying_close"].dropna()
            if not close_vals.empty:
                spot = float(close_vals.iloc[0])
                if spot > 0:
                    return spot

        # Fall back to underlying data
        try:
            und_df = self._store.read_underlying(self._symbol, d, d)
            if not und_df.empty:
                return float(und_df.iloc[0]["close"])
        except Exception:
            pass

        return None

    def _get_nearest_expiry(
        self,
        chain_df: pd.DataFrame,
        d: date,
    ) -> Optional[date]:
        """Get the nearest future expiry date from the option chain.

        Parameters
        ----------
        chain_df:
            Option chain for the day.
        d:
            Current trading date.

        Returns
        -------
        date | None
            The nearest expiry date that is >= d, or ``None`` if none found.
        """
        expiries = self._get_sorted_expiries(chain_df, d)
        return expiries[0] if expiries else None

    def _get_sorted_expiries(
        self,
        chain_df: pd.DataFrame,
        d: date,
    ) -> list[date]:
        """Get all future expiry dates from the chain, sorted ascending.

        Parameters
        ----------
        chain_df:
            Option chain for the day.
        d:
            Current trading date.

        Returns
        -------
        list[date]
            Sorted list of expiry dates >= d.
        """
        if "expiry_date" not in chain_df.columns:
            return []

        raw_expiries = pd.to_datetime(chain_df["expiry_date"]).dt.date.unique()
        future_expiries = sorted(e for e in raw_expiries if e >= d)
        return future_expiries

    def _get_option_price(
        self,
        chain_df: pd.DataFrame,
        strike: float,
        option_type: str,
        expiry: date,
        price_field: str = "open",
    ) -> Optional[float]:
        """Look up an option price from the chain.

        Parameters
        ----------
        chain_df:
            Option chain for the day.
        strike:
            Strike price.
        option_type:
            ``"CE"`` or ``"PE"``.
        expiry:
            Expiry date.
        price_field:
            Which price column to use: ``"open"`` or ``"close"``.

        Returns
        -------
        float | None
            The option price, or ``None`` if not found.
        """
        mask = (
            (chain_df["strike"] == strike)
            & (chain_df["option_type"] == option_type)
        )

        # Match expiry
        if "expiry_date" in chain_df.columns:
            expiry_col = pd.to_datetime(chain_df["expiry_date"]).dt.date
            mask = mask & (expiry_col == expiry)

        matched = chain_df.loc[mask]
        if matched.empty:
            return None

        # Use the requested price field, falling back to close
        col = price_field if price_field in matched.columns else "close"
        price = float(matched.iloc[0][col])
        return price if price > 0 else None

    def _get_dte_for_positions(
        self,
        d: date,
        portfolio: Portfolio,
    ) -> dict[int, int]:
        """Calculate days-to-expiry for each open position.

        Uses the minimum expiry across all legs of each position
        (the nearest expiry determines exit timing).

        Parameters
        ----------
        d:
            Current trading date.
        portfolio:
            Current portfolio state.

        Returns
        -------
        dict[int, int]
            Mapping from position_id to minimum DTE across its legs.
        """
        dte_map: dict[int, int] = {}
        for pid, position in portfolio.open_positions.items():
            if position.legs:
                min_expiry = min(leg.expiry_date for leg in position.legs)
                dte = (min_expiry - d).days
                dte_map[pid] = dte
            else:
                dte_map[pid] = 0
        return dte_map

    def _close_remaining_positions(
        self,
        portfolio: Portfolio,
        last_date: date,
    ) -> None:
        """Close all remaining open positions at the end of the backtest.

        Parameters
        ----------
        portfolio:
            Current portfolio state.
        last_date:
            The last trading date of the backtest.
        """
        open_ids = list(portfolio.open_positions.keys())
        for pid in open_ids:
            trade = portfolio.close_position(pid, last_date, "backtest_end")
            if trade is not None:
                logger.debug(
                    "Force-closed position %d at backtest end: pnl=%.0f",
                    trade.trade_id, trade.total_pnl_inr,
                )

    def _build_result(
        self,
        portfolio: Portfolio,
        daily_snapshots: Optional[list[DailyEquity]] = None,
    ) -> BacktestResult:
        """Build the final ``BacktestResult`` from portfolio state.

        Parameters
        ----------
        portfolio:
            The portfolio after the backtest has completed.
        daily_snapshots:
            The collected daily equity snapshots from the simulation loop.

        Returns
        -------
        BacktestResult
            Complete backtest results.
        """
        return BacktestResult(
            strategy_name=self._strategy.name,
            symbol=self._symbol,
            from_date=self._from_date,
            to_date=self._to_date,
            initial_capital=self._capital,
            trades=portfolio.closed_trades,
            daily_equity=daily_snapshots or [],
        )

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"Backtester(strategy={self._strategy.name!r}, "
            f"symbol={self._symbol!r}, "
            f"from={self._from_date}, to={self._to_date}, "
            f"capital={self._capital:,.0f})"
        )
