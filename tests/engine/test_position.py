"""Tests for Position and ResolvedLeg tracking."""
from __future__ import annotations

import pytest
import pandas as pd
from datetime import date

from nse_optbt.engine.position import Position, ResolvedLeg
from nse_optbt.strategy.signals import ExitCondition


def _make_position(
    legs: list[ResolvedLeg],
    position_id: int = 1,
    strategy_name: str = "Test Strategy",
    symbol: str = "NIFTY",
    entry_date: date = date(2024, 1, 15),
    lot_size: int = 50,
) -> Position:
    """Helper to create a Position for testing."""
    return Position(
        position_id=position_id,
        strategy_name=strategy_name,
        symbol=symbol,
        entry_date=entry_date,
        legs=legs,
        lot_size=lot_size,
    )


class TestResolvedLeg:
    """Test ResolvedLeg properties and P&L calculation."""

    def test_buy_leg_pnl_positive_when_price_rises(self):
        """BUY leg P&L should be positive when current_price > entry_price."""
        leg = ResolvedLeg(
            option_type="CE", direction="BUY", strike=21800.0,
            expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
            entry_price=150.0, current_price=200.0
        )
        assert leg.mtm_pnl() == 50.0  # 200 - 150

    def test_sell_leg_pnl_positive_when_price_falls(self):
        """SELL leg P&L should be positive when current_price < entry_price."""
        leg = ResolvedLeg(
            option_type="CE", direction="SELL", strike=21800.0,
            expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
            entry_price=150.0, current_price=100.0
        )
        assert leg.mtm_pnl() == 50.0  # 150 - 100

    def test_sell_leg_pnl_negative_when_price_rises(self):
        """SELL leg P&L should be negative when current_price > entry_price."""
        leg = ResolvedLeg(
            option_type="PE", direction="SELL", strike=21800.0,
            expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
            entry_price=100.0, current_price=150.0
        )
        assert leg.mtm_pnl() == -50.0  # 100 - 150

    def test_quantity_calculation(self):
        """quantity should be lots * lot_size."""
        leg = ResolvedLeg(
            option_type="CE", direction="BUY", strike=21800.0,
            expiry_date=date(2024, 1, 25), lots=2, lot_size=50,
            entry_price=150.0
        )
        assert leg.quantity == 100

    def test_mtm_pnl_total_multiplied_by_lots(self):
        """mtm_pnl_total should multiply per-lot P&L by number of lots."""
        leg = ResolvedLeg(
            option_type="CE", direction="BUY", strike=21800.0,
            expiry_date=date(2024, 1, 25), lots=3, lot_size=50,
            entry_price=100.0, current_price=120.0
        )
        assert leg.mtm_pnl() == 20.0        # per lot
        assert leg.mtm_pnl_total() == 60.0   # 20 * 3 lots

    def test_mtm_pnl_inr(self):
        """mtm_pnl_inr should be mtm_pnl * lots * lot_size."""
        leg = ResolvedLeg(
            option_type="CE", direction="BUY", strike=21800.0,
            expiry_date=date(2024, 1, 25), lots=2, lot_size=50,
            entry_price=100.0, current_price=120.0
        )
        # 20 points * 2 lots * 50 lot_size = 2000 INR
        assert leg.mtm_pnl_inr() == 2000.0

    def test_sign_buy_is_positive(self):
        """BUY leg sign should be +1."""
        leg = ResolvedLeg(
            option_type="CE", direction="BUY", strike=21800.0,
            expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
            entry_price=100.0
        )
        assert leg.sign == 1

    def test_sign_sell_is_negative(self):
        """SELL leg sign should be -1."""
        leg = ResolvedLeg(
            option_type="CE", direction="SELL", strike=21800.0,
            expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
            entry_price=100.0
        )
        assert leg.sign == -1


class TestPositionMultiLeg:
    """Test Position with multiple legs (like a straddle)."""

    def test_create_position_with_two_legs(self):
        """Should be able to create a position with multiple legs."""
        legs = [
            ResolvedLeg(
                option_type="CE", direction="SELL", strike=21800.0,
                expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
                entry_price=150.0, current_price=150.0
            ),
            ResolvedLeg(
                option_type="PE", direction="SELL", strike=21800.0,
                expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
                entry_price=120.0, current_price=120.0
            ),
        ]
        pos = _make_position(legs)
        assert len(pos.legs) == 2
        assert pos.position_id == 1
        assert pos.symbol == "NIFTY"

    def test_mtm_pnl_aggregates_all_legs(self):
        """Position MTM P&L should be the sum of all leg P&Ls."""
        legs = [
            ResolvedLeg(
                option_type="CE", direction="SELL", strike=21800.0,
                expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
                entry_price=150.0, current_price=100.0  # +50 points
            ),
            ResolvedLeg(
                option_type="PE", direction="SELL", strike=21800.0,
                expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
                entry_price=120.0, current_price=180.0  # -60 points
            ),
        ]
        pos = _make_position(legs)
        # Total = +50 + (-60) = -10
        assert pos.mtm_pnl() == pytest.approx(-10.0)

    def test_net_premium_for_credit_strategy(self):
        """Net premium for a short straddle (credit) should be positive."""
        legs = [
            ResolvedLeg(
                option_type="CE", direction="SELL", strike=21800.0,
                expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
                entry_price=150.0
            ),
            ResolvedLeg(
                option_type="PE", direction="SELL", strike=21800.0,
                expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
                entry_price=120.0
            ),
        ]
        pos = _make_position(legs)
        # SELL legs contribute positive premium: 150 + 120 = 270
        assert pos.net_premium() == 270.0


class TestPositionExitConditions:
    """Test Position should_exit method."""

    def test_stop_loss_triggered(self):
        """Position should exit when P&L breaches stop loss threshold."""
        legs = [
            ResolvedLeg(
                option_type="CE", direction="SELL", strike=21800.0,
                expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
                entry_price=150.0, current_price=400.0  # -250 points
            ),
        ]
        pos = _make_position(legs)

        exit_cond = ExitCondition(
            stop_loss_pct=100,  # loss = 1x premium
            exit_at_expiry=True,
        )
        # Net premium for 1 SELL leg @ 150 = 150 points
        # stop threshold = -(150 * 100/100) = -150
        # current P&L = 150 - 400 = -250, which is below -150
        should, reason = pos.should_exit(exit_cond, current_dte=10)
        assert should is True
        assert reason == "stop_loss"

    def test_stop_loss_not_triggered(self):
        """Position should not exit when P&L is above stop loss threshold."""
        legs = [
            ResolvedLeg(
                option_type="CE", direction="SELL", strike=21800.0,
                expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
                entry_price=150.0, current_price=160.0  # -10 points
            ),
        ]
        pos = _make_position(legs)
        exit_cond = ExitCondition(
            stop_loss_pct=100,
            exit_at_expiry=True,
        )
        should, reason = pos.should_exit(exit_cond, current_dte=10)
        assert should is False

    def test_stop_loss_points_triggered(self):
        """Absolute points-based stop loss should trigger."""
        legs = [
            ResolvedLeg(
                option_type="CE", direction="BUY", strike=21800.0,
                expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
                entry_price=150.0, current_price=50.0  # -100 points
            ),
        ]
        pos = _make_position(legs)
        exit_cond = ExitCondition(
            stop_loss_points=80,
            exit_at_expiry=True,
        )
        should, reason = pos.should_exit(exit_cond, current_dte=10)
        assert should is True
        assert reason == "stop_loss"

    def test_expiry_exit(self):
        """Position should exit at expiry (DTE <= 0)."""
        legs = [
            ResolvedLeg(
                option_type="CE", direction="SELL", strike=21800.0,
                expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
                entry_price=150.0, current_price=5.0
            ),
        ]
        pos = _make_position(legs)
        exit_cond = ExitCondition(exit_at_expiry=True, exit_dte=None)
        should, reason = pos.should_exit(exit_cond, current_dte=0)
        assert should is True
        assert reason == "expiry"

    def test_dte_based_exit(self):
        """Position should exit when DTE reaches exit_dte threshold."""
        legs = [
            ResolvedLeg(
                option_type="CE", direction="SELL", strike=21800.0,
                expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
                entry_price=150.0, current_price=140.0
            ),
        ]
        pos = _make_position(legs)
        exit_cond = ExitCondition(exit_dte=3, exit_at_expiry=True)
        should, reason = pos.should_exit(exit_cond, current_dte=2)
        assert should is True
        assert reason == "dte"

    def test_no_exit_when_conditions_not_met(self):
        """Position should not exit when no exit conditions are met."""
        legs = [
            ResolvedLeg(
                option_type="CE", direction="SELL", strike=21800.0,
                expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
                entry_price=150.0, current_price=145.0
            ),
        ]
        pos = _make_position(legs)
        exit_cond = ExitCondition(
            exit_at_expiry=True,
            exit_dte=None,
            stop_loss_pct=None,
            stop_loss_points=None,
        )
        should, reason = pos.should_exit(exit_cond, current_dte=10)
        assert should is False
        assert reason == ""


class TestPositionClose:
    """Test Position.close() generates a TradeRecord."""

    def test_close_generates_trade_record(self):
        """close() should return a TradeRecord with all the trade details."""
        legs = [
            ResolvedLeg(
                option_type="CE", direction="SELL", strike=21800.0,
                expiry_date=date(2024, 1, 25), lots=1, lot_size=50,
                entry_price=150.0, current_price=50.0
            ),
        ]
        pos = _make_position(legs, entry_date=date(2024, 1, 15))
        record = pos.close(exit_date=date(2024, 1, 25), exit_reason="expiry")

        assert record.trade_id == 1
        assert record.strategy_name == "Test Strategy"
        assert record.symbol == "NIFTY"
        assert record.entry_date == date(2024, 1, 15)
        assert record.exit_date == date(2024, 1, 25)
        assert record.exit_reason == "expiry"
        assert len(record.legs) == 1
        assert record.holding_days == 10
        assert record.total_pnl > 0  # SELL at 150, closed at 50 -> profit
