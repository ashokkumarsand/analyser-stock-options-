"""Tests for pre-built strategy presets."""
from __future__ import annotations

import pytest

from nse_optbt.strategy.presets import (
    short_straddle,
    long_straddle,
    short_strangle,
    long_strangle,
    iron_condor,
    iron_butterfly,
    bull_call_spread,
    bull_put_spread,
    bear_put_spread,
    bear_call_spread,
    jade_lizard,
    calendar_spread,
)
from nse_optbt.strategy.strategy import Strategy
from nse_optbt.strategy.leg import Direction, OptionType


class TestShortStraddle:
    """Test short_straddle preset."""

    def test_has_two_legs(self):
        s = short_straddle()
        assert s.num_legs == 2

    def test_both_legs_are_sells(self):
        s = short_straddle()
        for leg in s.legs:
            assert leg.direction == Direction.SELL

    def test_has_ce_and_pe(self):
        s = short_straddle()
        types = {leg.option_type for leg in s.legs}
        assert types == {OptionType.CE, OptionType.PE}

    def test_returns_strategy_instance(self):
        s = short_straddle()
        assert isinstance(s, Strategy)

    def test_custom_lots(self):
        s = short_straddle(lots=3)
        for leg in s.legs:
            assert leg.lots == 3


class TestLongStraddle:
    """Test long_straddle preset."""

    def test_has_two_legs(self):
        s = long_straddle()
        assert s.num_legs == 2

    def test_both_legs_are_buys(self):
        s = long_straddle()
        for leg in s.legs:
            assert leg.direction == Direction.BUY


class TestIronCondor:
    """Test iron_condor preset."""

    def test_has_four_legs(self):
        s = iron_condor()
        assert s.num_legs == 4

    def test_two_sells_two_buys(self):
        s = iron_condor()
        sells = [leg for leg in s.legs if leg.direction == Direction.SELL]
        buys = [leg for leg in s.legs if leg.direction == Direction.BUY]
        assert len(sells) == 2
        assert len(buys) == 2

    def test_has_ce_and_pe_legs(self):
        s = iron_condor()
        types = {leg.option_type for leg in s.legs}
        assert types == {OptionType.CE, OptionType.PE}

    def test_returns_strategy_instance(self):
        s = iron_condor()
        assert isinstance(s, Strategy)


class TestIronButterfly:
    """Test iron_butterfly preset."""

    def test_has_four_legs(self):
        s = iron_butterfly()
        assert s.num_legs == 4

    def test_two_sells_two_buys(self):
        s = iron_butterfly()
        sells = [leg for leg in s.legs if leg.direction == Direction.SELL]
        buys = [leg for leg in s.legs if leg.direction == Direction.BUY]
        assert len(sells) == 2
        assert len(buys) == 2


class TestShortStrangle:
    """Test short_strangle preset."""

    def test_has_two_legs(self):
        s = short_strangle()
        assert s.num_legs == 2

    def test_both_are_sells(self):
        s = short_strangle()
        for leg in s.legs:
            assert leg.direction == Direction.SELL


class TestLongStrangle:
    """Test long_strangle preset."""

    def test_has_two_legs(self):
        s = long_strangle()
        assert s.num_legs == 2

    def test_both_are_buys(self):
        s = long_strangle()
        for leg in s.legs:
            assert leg.direction == Direction.BUY


class TestVerticalSpreads:
    """Test vertical spread presets."""

    def test_bull_call_spread_has_two_legs(self):
        s = bull_call_spread()
        assert s.num_legs == 2

    def test_bull_call_spread_one_buy_one_sell(self):
        s = bull_call_spread()
        buys = [leg for leg in s.legs if leg.direction == Direction.BUY]
        sells = [leg for leg in s.legs if leg.direction == Direction.SELL]
        assert len(buys) == 1
        assert len(sells) == 1

    def test_bull_put_spread_has_two_legs(self):
        s = bull_put_spread()
        assert s.num_legs == 2

    def test_bear_put_spread_has_two_legs(self):
        s = bear_put_spread()
        assert s.num_legs == 2

    def test_bear_call_spread_has_two_legs(self):
        s = bear_call_spread()
        assert s.num_legs == 2


class TestComplexPresets:
    """Test complex multi-leg presets."""

    def test_jade_lizard_has_three_legs(self):
        s = jade_lizard()
        assert s.num_legs == 3

    def test_jade_lizard_two_sells_one_buy(self):
        s = jade_lizard()
        sells = [leg for leg in s.legs if leg.direction == Direction.SELL]
        buys = [leg for leg in s.legs if leg.direction == Direction.BUY]
        assert len(sells) == 2
        assert len(buys) == 1

    def test_calendar_spread_has_two_legs(self):
        s = calendar_spread()
        assert s.num_legs == 2

    def test_calendar_spread_different_expiry_offsets(self):
        s = calendar_spread()
        offsets = {leg.expiry_offset for leg in s.legs}
        assert offsets == {0, 1}


class TestAllPresetsReturnValidStrategies:
    """Ensure every preset returns a valid Strategy with no validation errors."""

    @pytest.mark.parametrize("preset_fn", [
        short_straddle,
        long_straddle,
        short_strangle,
        long_strangle,
        iron_condor,
        iron_butterfly,
        bull_call_spread,
        bull_put_spread,
        bear_put_spread,
        bear_call_spread,
        jade_lizard,
        calendar_spread,
    ])
    def test_preset_is_valid_strategy(self, preset_fn):
        """Each preset should return a valid Strategy with no validation errors."""
        strategy = preset_fn()
        assert isinstance(strategy, Strategy)
        errors = strategy.validate()
        assert errors == [], f"{preset_fn.__name__} has validation errors: {errors}"
