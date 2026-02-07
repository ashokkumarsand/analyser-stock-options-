"""Tests for StrategyBuilder fluent API."""
from __future__ import annotations

import pytest

from nse_optbt.strategy.builder import StrategyBuilder
from nse_optbt.strategy.leg import Direction, OptionType, StrikeSelectionMethod
from nse_optbt.strategy.signals import EntryTiming, ExitCondition
from nse_optbt.strategy.strategy import Strategy


class TestShortStraddle:
    """Test building a short straddle via StrategyBuilder."""

    def test_short_straddle_has_two_legs(self):
        """A short straddle should have exactly 2 legs: sell CE + sell PE."""
        strategy = (
            StrategyBuilder("Short Straddle")
            .sell_call()
            .sell_put()
            .enter_at_dte(15, 35)
            .build()
        )
        assert strategy.num_legs == 2

    def test_short_straddle_legs_are_sells(self):
        """Both legs of a short straddle should be SELL."""
        strategy = (
            StrategyBuilder("Short Straddle")
            .sell_call()
            .sell_put()
            .enter_at_dte(15, 35)
            .build()
        )
        for leg in strategy.legs:
            assert leg.direction == Direction.SELL

    def test_short_straddle_has_ce_and_pe(self):
        """A short straddle should have one CE and one PE leg."""
        strategy = (
            StrategyBuilder("Short Straddle")
            .sell_call()
            .sell_put()
            .enter_at_dte(15, 35)
            .build()
        )
        option_types = {leg.option_type for leg in strategy.legs}
        assert option_types == {OptionType.CE, OptionType.PE}

    def test_short_straddle_legs_are_atm(self):
        """Both legs of a short straddle (default) should be ATM selection."""
        strategy = (
            StrategyBuilder("Short Straddle")
            .sell_call()
            .sell_put()
            .enter_at_dte(15, 35)
            .build()
        )
        for leg in strategy.legs:
            assert leg.strike_selection.method == StrikeSelectionMethod.ATM


class TestIronCondor:
    """Test building an iron condor via StrategyBuilder."""

    def test_iron_condor_has_four_legs(self):
        """An iron condor should have exactly 4 legs."""
        strategy = (
            StrategyBuilder("Iron Condor")
            .sell_put(otm_pct=0.03)
            .buy_put(otm_pct=0.06)
            .sell_call(otm_pct=0.03)
            .buy_call(otm_pct=0.06)
            .enter_at_dte(15, 35)
            .build()
        )
        assert strategy.num_legs == 4

    def test_iron_condor_directions(self):
        """An iron condor should have 2 sells and 2 buys."""
        strategy = (
            StrategyBuilder("Iron Condor")
            .sell_put(otm_pct=0.03)
            .buy_put(otm_pct=0.06)
            .sell_call(otm_pct=0.03)
            .buy_call(otm_pct=0.06)
            .enter_at_dte(15, 35)
            .build()
        )
        sells = [leg for leg in strategy.legs if leg.direction == Direction.SELL]
        buys = [leg for leg in strategy.legs if leg.direction == Direction.BUY]
        assert len(sells) == 2
        assert len(buys) == 2

    def test_iron_condor_otm_selections(self):
        """Sold legs should be closer OTM; bought legs should be further OTM."""
        strategy = (
            StrategyBuilder("Iron Condor")
            .sell_put(otm_pct=0.03)
            .buy_put(otm_pct=0.06)
            .sell_call(otm_pct=0.03)
            .buy_call(otm_pct=0.06)
            .enter_at_dte(15, 35)
            .build()
        )
        for leg in strategy.legs:
            assert leg.strike_selection.method == StrikeSelectionMethod.OTM_PCT
        sells = [leg for leg in strategy.legs if leg.direction == Direction.SELL]
        buys = [leg for leg in strategy.legs if leg.direction == Direction.BUY]
        for sell_leg in sells:
            assert sell_leg.strike_selection.value == 0.03
        for buy_leg in buys:
            assert buy_leg.strike_selection.value == 0.06


class TestEntryAndExitConditions:
    """Test building strategies with entry/exit conditions."""

    def test_dte_entry_condition(self):
        """enter_at_dte should set DTE_RANGE timing with correct min/max."""
        strategy = (
            StrategyBuilder("Test")
            .sell_call()
            .enter_at_dte(10, 20)
            .build()
        )
        assert strategy.entry.timing == EntryTiming.DTE_RANGE
        assert strategy.entry.dte_min == 10
        assert strategy.entry.dte_max == 20

    def test_stop_loss_configuration(self):
        """stop_loss(pct=50) should configure the exit condition."""
        strategy = (
            StrategyBuilder("Test")
            .sell_call()
            .enter_at_dte(15, 35)
            .stop_loss(pct=50)
            .build()
        )
        assert strategy.exit.stop_loss_pct == 50

    def test_stop_loss_points_configuration(self):
        """stop_loss(points=200) should configure the exit condition."""
        strategy = (
            StrategyBuilder("Test")
            .sell_call()
            .enter_at_dte(15, 35)
            .stop_loss(points=200)
            .build()
        )
        assert strategy.exit.stop_loss_points == 200

    def test_take_profit_configuration(self):
        """take_profit(pct=50) should configure the exit condition."""
        strategy = (
            StrategyBuilder("Test")
            .sell_call()
            .enter_at_dte(15, 35)
            .take_profit(pct=50)
            .build()
        )
        assert strategy.exit.take_profit_pct == 50

    def test_trailing_stop_configuration(self):
        """trailing_stop(pct=30) should configure the exit condition."""
        strategy = (
            StrategyBuilder("Test")
            .sell_call()
            .enter_at_dte(15, 35)
            .trailing_stop(30)
            .build()
        )
        assert strategy.exit.trailing_stop_pct == 30

    def test_max_holding_configuration(self):
        """max_holding(days=10) should configure the exit condition."""
        strategy = (
            StrategyBuilder("Test")
            .sell_call()
            .enter_at_dte(15, 35)
            .max_holding(10)
            .build()
        )
        assert strategy.exit.max_holding_days == 10


class TestBuildReturnsValidStrategy:
    """Test that build() returns a valid Strategy object."""

    def test_build_returns_strategy_instance(self):
        """build() should return a Strategy dataclass instance."""
        strategy = (
            StrategyBuilder("Test Strategy")
            .sell_call()
            .enter_at_dte(15, 35)
            .build()
        )
        assert isinstance(strategy, Strategy)

    def test_build_sets_name(self):
        """build() should set the strategy name."""
        strategy = (
            StrategyBuilder("My Strategy")
            .sell_call()
            .enter_at_dte(15, 35)
            .build()
        )
        assert strategy.name == "My Strategy"

    def test_build_no_legs_raises(self):
        """build() with no legs should raise ValueError (validation fails)."""
        with pytest.raises(ValueError, match="at least one leg"):
            StrategyBuilder("Empty").build()

    def test_build_no_name_raises(self):
        """build() with empty name should raise ValueError (validation fails)."""
        with pytest.raises(ValueError, match="name"):
            StrategyBuilder("").sell_call().build()

    def test_description_is_set(self):
        """description() should set the strategy description."""
        strategy = (
            StrategyBuilder("Test")
            .sell_call()
            .enter_at_dte(15, 35)
            .description("A test strategy")
            .build()
        )
        assert strategy.description == "A test strategy"

    def test_fluent_api_chaining(self):
        """All fluent methods should return self for chaining."""
        builder = StrategyBuilder("Chain Test")
        result = (
            builder
            .sell_call(lots=2)
            .sell_put(lots=2)
            .enter_at_dte(15, 35)
            .stop_loss(pct=50)
            .take_profit(pct=80)
            .trailing_stop(25)
            .max_holding(20)
            .exit_at_expiry()
            .description("Fully configured")
        )
        assert result is builder
        strategy = result.build()
        assert strategy.num_legs == 2
