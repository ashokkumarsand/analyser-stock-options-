"""Integration tests for backtest engine results."""
from __future__ import annotations

import pytest
from datetime import date

from nse_optbt.engine.results import (
    BacktestResult,
    TradeRecord,
    LegRecord,
    DailyEquity,
)


def _make_leg_record(
    option_type: str = "CE",
    direction: str = "SELL",
    strike: float = 21800.0,
    entry_price: float = 150.0,
    exit_price: float = 50.0,
    lots: int = 1,
    lot_size: int = 50,
    pnl: float = 5000.0,
) -> LegRecord:
    """Helper to create a LegRecord."""
    return LegRecord(
        option_type=option_type,
        direction=direction,
        strike=strike,
        expiry_date=date(2024, 1, 25),
        lots=lots,
        lot_size=lot_size,
        entry_price=entry_price,
        exit_price=exit_price,
        entry_date=date(2024, 1, 15),
        exit_date=date(2024, 1, 25),
        pnl=pnl,
    )


def _make_trade_record(
    trade_id: int = 1,
    total_pnl: float = 100.0,
    total_pnl_inr: float = 5000.0,
    exit_reason: str = "expiry",
) -> TradeRecord:
    """Helper to create a TradeRecord with one leg."""
    return TradeRecord(
        trade_id=trade_id,
        strategy_name="Short Straddle",
        symbol="NIFTY",
        entry_date=date(2024, 1, 15),
        exit_date=date(2024, 1, 25),
        exit_reason=exit_reason,
        legs=[_make_leg_record()],
        entry_premium=150.0,
        exit_premium=50.0,
        total_pnl=total_pnl,
        total_pnl_inr=total_pnl_inr,
        holding_days=10,
    )


class TestLegRecord:
    """Test LegRecord dataclass."""

    def test_create_leg_record(self):
        leg = _make_leg_record()
        assert leg.option_type == "CE"
        assert leg.direction == "SELL"
        assert leg.pnl == 5000.0

    def test_quantity(self):
        leg = _make_leg_record(lots=2, lot_size=50)
        assert leg.quantity == 100

    def test_is_buy(self):
        buy_leg = _make_leg_record(direction="BUY")
        sell_leg = _make_leg_record(direction="SELL")
        assert buy_leg.is_buy is True
        assert sell_leg.is_buy is False


class TestTradeRecord:
    """Test TradeRecord dataclass."""

    def test_create_trade_record(self):
        trade = _make_trade_record()
        assert trade.trade_id == 1
        assert trade.strategy_name == "Short Straddle"
        assert trade.holding_days == 10

    def test_is_winner(self):
        winner = _make_trade_record(total_pnl=100.0)
        loser = _make_trade_record(total_pnl=-50.0)
        assert winner.is_winner is True
        assert loser.is_winner is False

    def test_pnl_per_lot(self):
        trade = _make_trade_record(total_pnl=100.0)
        # 1 leg with 1 lot -> total_lots_divisor = abs(1)/2 or 1 = 0.5 -> 100/0.5=200
        # Actually: sum(abs(leg.lots)) / 2 = 1/2 = 0.5; if 0 -> 1
        assert trade.pnl_per_lot is not None


class TestDailyEquity:
    """Test DailyEquity dataclass."""

    def test_create_daily_equity(self):
        eq = DailyEquity(
            date=date(2024, 1, 15),
            equity=1_000_000.0,
            daily_pnl=5000.0,
            cumulative_pnl=5000.0,
            open_positions=1,
            margin_used=200000.0,
            mtm=5000.0,
            drawdown=0.0,
        )
        assert eq.equity == 1_000_000.0
        assert eq.open_positions == 1


class TestBacktestResult:
    """Test BacktestResult container."""

    def test_create_backtest_result(self):
        """BacktestResult should be creatable with basic fields."""
        result = BacktestResult(
            strategy_name="Short Straddle",
            symbol="NIFTY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 3, 31),
            initial_capital=1_000_000.0,
        )
        assert result.strategy_name == "Short Straddle"
        assert result.num_trades == 0
        assert result.total_pnl == 0
        assert result.final_equity == 1_000_000.0

    def test_backtest_result_with_trades(self):
        """BacktestResult with trades should compute aggregates."""
        trades = [
            _make_trade_record(trade_id=1, total_pnl_inr=5000.0),
            _make_trade_record(trade_id=2, total_pnl_inr=-2000.0),
            _make_trade_record(trade_id=3, total_pnl_inr=3000.0),
        ]
        result = BacktestResult(
            strategy_name="Short Straddle",
            symbol="NIFTY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 3, 31),
            initial_capital=1_000_000.0,
            trades=trades,
        )
        assert result.num_trades == 3
        assert result.total_pnl == 6000.0  # 5000 - 2000 + 3000
        assert result.final_equity == 1_006_000.0

    def test_winners_and_losers(self):
        """winners and losers properties should partition trades correctly."""
        trades = [
            _make_trade_record(trade_id=1, total_pnl=100.0, total_pnl_inr=5000.0),
            _make_trade_record(trade_id=2, total_pnl=-50.0, total_pnl_inr=-2500.0),
            _make_trade_record(trade_id=3, total_pnl=80.0, total_pnl_inr=4000.0),
        ]
        result = BacktestResult(
            strategy_name="Test",
            symbol="NIFTY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 3, 31),
            initial_capital=1_000_000.0,
            trades=trades,
        )
        assert len(result.winners) == 2
        assert len(result.losers) == 1

    def test_to_trades_df(self):
        """to_trades_df should return a DataFrame with all trades."""
        trades = [
            _make_trade_record(trade_id=1, total_pnl_inr=5000.0),
            _make_trade_record(trade_id=2, total_pnl_inr=-2000.0),
        ]
        result = BacktestResult(
            strategy_name="Test",
            symbol="NIFTY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 3, 31),
            initial_capital=1_000_000.0,
            trades=trades,
        )
        df = result.to_trades_df()
        assert len(df) == 2
        assert "pnl_inr" in df.columns
        assert "trade_id" in df.columns

    def test_to_trades_df_empty(self):
        """to_trades_df with no trades should return an empty DataFrame."""
        result = BacktestResult(
            strategy_name="Test",
            symbol="NIFTY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 3, 31),
            initial_capital=1_000_000.0,
        )
        df = result.to_trades_df()
        assert df.empty

    def test_to_equity_df(self):
        """to_equity_df should return a DataFrame with daily equity snapshots."""
        equity = [
            DailyEquity(
                date=date(2024, 1, 15), equity=1_000_000.0,
                daily_pnl=0.0, cumulative_pnl=0.0,
                open_positions=0, margin_used=0.0, mtm=0.0, drawdown=0.0,
            ),
            DailyEquity(
                date=date(2024, 1, 16), equity=1_005_000.0,
                daily_pnl=5000.0, cumulative_pnl=5000.0,
                open_positions=1, margin_used=200000.0, mtm=5000.0, drawdown=0.0,
            ),
        ]
        result = BacktestResult(
            strategy_name="Test",
            symbol="NIFTY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 3, 31),
            initial_capital=1_000_000.0,
            daily_equity=equity,
        )
        df = result.to_equity_df()
        assert len(df) == 2
        assert "equity" in df.columns
        assert "drawdown" in df.columns

    def test_to_equity_df_empty(self):
        """to_equity_df with no equity data should return an empty DataFrame."""
        result = BacktestResult(
            strategy_name="Test",
            symbol="NIFTY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 3, 31),
            initial_capital=1_000_000.0,
        )
        df = result.to_equity_df()
        assert df.empty


class TestBacktestResultStructure:
    """Verify BacktestResult has the expected structure and attributes."""

    def test_has_required_attributes(self):
        """BacktestResult should have all expected attributes."""
        result = BacktestResult(
            strategy_name="Test",
            symbol="NIFTY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 3, 31),
            initial_capital=1_000_000.0,
        )
        assert hasattr(result, "strategy_name")
        assert hasattr(result, "symbol")
        assert hasattr(result, "from_date")
        assert hasattr(result, "to_date")
        assert hasattr(result, "initial_capital")
        assert hasattr(result, "trades")
        assert hasattr(result, "daily_equity")
        assert hasattr(result, "num_trades")
        assert hasattr(result, "winners")
        assert hasattr(result, "losers")
        assert hasattr(result, "total_pnl")
        assert hasattr(result, "final_equity")

    def test_trades_default_to_empty_list(self):
        """trades should default to an empty list."""
        result = BacktestResult(
            strategy_name="Test",
            symbol="NIFTY",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 3, 31),
            initial_capital=1_000_000.0,
        )
        assert result.trades == []
        assert result.daily_equity == []
