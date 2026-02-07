"""Tests for strike selection and resolution logic."""
from __future__ import annotations

import pytest

from nse_optbt.strategy.selector import snap_to_strike, resolve_strike
from nse_optbt.strategy.leg import (
    OptionType,
    StrikeSelection,
    StrikeSelectionMethod,
)


# Standard available strikes for NIFTY (50-point intervals around 21800)
AVAILABLE_STRIKES = [float(s) for s in range(21000, 22600, 50)]


class TestSnapToStrike:
    """Test snap_to_strike finds the nearest available strike."""

    def test_exact_match(self):
        """When target is exactly an available strike, return that strike."""
        result = snap_to_strike(21800.0, AVAILABLE_STRIKES)
        assert result == 21800.0

    def test_snap_to_nearest(self):
        """When target is between strikes, snap to the closest one."""
        result = snap_to_strike(21813.0, AVAILABLE_STRIKES)
        assert result == 21800.0

    def test_snap_up(self):
        """When target is closer to the higher strike, snap up."""
        result = snap_to_strike(21830.0, AVAILABLE_STRIKES)
        assert result == 21850.0

    def test_snap_with_single_strike(self):
        """With only one available strike, always return that one."""
        result = snap_to_strike(21800.0, [22000.0])
        assert result == 22000.0

    def test_empty_strikes_raises(self):
        """Empty available_strikes list should raise ValueError."""
        with pytest.raises(ValueError, match="must not be empty"):
            snap_to_strike(21800.0, [])


class TestResolveStrikeATM:
    """Test ATM strike selection snaps to nearest strike."""

    def test_atm_selects_nearest_strike(self):
        """ATM with spot=21810 should snap to 21800 (nearest available)."""
        selection = StrikeSelection(StrikeSelectionMethod.ATM)
        result = resolve_strike(
            selection=selection,
            option_type=OptionType.CE,
            spot=21810.0,
            available_strikes=AVAILABLE_STRIKES,
        )
        assert result == 21800.0

    def test_atm_exact_spot(self):
        """ATM with spot exactly on a strike should return that strike."""
        selection = StrikeSelection(StrikeSelectionMethod.ATM)
        result = resolve_strike(
            selection=selection,
            option_type=OptionType.PE,
            spot=21800.0,
            available_strikes=AVAILABLE_STRIKES,
        )
        assert result == 21800.0


class TestResolveStrikeOTM:
    """Test OTM_PCT selection."""

    def test_otm_pct_call_selects_higher_strike(self):
        """OTM_PCT for CE should select a strike ABOVE spot."""
        selection = StrikeSelection(StrikeSelectionMethod.OTM_PCT, 0.03)
        # spot * (1 + 0.03) = 21800 * 1.03 = 22454
        result = resolve_strike(
            selection=selection,
            option_type=OptionType.CE,
            spot=21800.0,
            available_strikes=AVAILABLE_STRIKES,
        )
        assert result > 21800.0, "OTM call strike should be above spot"
        expected_target = 21800.0 * 1.03  # 22454
        assert result == snap_to_strike(expected_target, AVAILABLE_STRIKES)

    def test_otm_pct_put_selects_lower_strike(self):
        """OTM_PCT for PE should select a strike BELOW spot."""
        selection = StrikeSelection(StrikeSelectionMethod.OTM_PCT, 0.03)
        # spot * (1 - 0.03) = 21800 * 0.97 = 21146
        result = resolve_strike(
            selection=selection,
            option_type=OptionType.PE,
            spot=21800.0,
            available_strikes=AVAILABLE_STRIKES,
        )
        assert result < 21800.0, "OTM put strike should be below spot"
        expected_target = 21800.0 * 0.97  # 21146
        assert result == snap_to_strike(expected_target, AVAILABLE_STRIKES)


class TestResolveStrikeOTMPoints:
    """Test OTM_POINTS selection."""

    def test_otm_points_call(self):
        """OTM_POINTS for CE should add points to spot."""
        selection = StrikeSelection(StrikeSelectionMethod.OTM_POINTS, 200)
        result = resolve_strike(
            selection=selection,
            option_type=OptionType.CE,
            spot=21800.0,
            available_strikes=AVAILABLE_STRIKES,
        )
        assert result == 22000.0  # 21800 + 200

    def test_otm_points_put(self):
        """OTM_POINTS for PE should subtract points from spot."""
        selection = StrikeSelection(StrikeSelectionMethod.OTM_POINTS, 200)
        result = resolve_strike(
            selection=selection,
            option_type=OptionType.PE,
            spot=21800.0,
            available_strikes=AVAILABLE_STRIKES,
        )
        assert result == 21600.0  # 21800 - 200


class TestResolveStrikeITM:
    """Test ITM_PCT selection (reverse of OTM)."""

    def test_itm_pct_call_selects_lower_strike(self):
        """ITM_PCT for CE should select a strike BELOW spot (ITM)."""
        selection = StrikeSelection(StrikeSelectionMethod.ITM_PCT, 0.03)
        result = resolve_strike(
            selection=selection,
            option_type=OptionType.CE,
            spot=21800.0,
            available_strikes=AVAILABLE_STRIKES,
        )
        assert result < 21800.0

    def test_itm_pct_put_selects_higher_strike(self):
        """ITM_PCT for PE should select a strike ABOVE spot (ITM)."""
        selection = StrikeSelection(StrikeSelectionMethod.ITM_PCT, 0.03)
        result = resolve_strike(
            selection=selection,
            option_type=OptionType.PE,
            spot=21800.0,
            available_strikes=AVAILABLE_STRIKES,
        )
        assert result > 21800.0


class TestResolveStrikeFixed:
    """Test FIXED_STRIKE selection."""

    def test_fixed_strike_snaps_to_available(self):
        """FIXED_STRIKE should snap to the nearest available strike."""
        selection = StrikeSelection(StrikeSelectionMethod.FIXED_STRIKE, 22000.0)
        result = resolve_strike(
            selection=selection,
            option_type=OptionType.CE,
            spot=21800.0,
            available_strikes=AVAILABLE_STRIKES,
        )
        assert result == 22000.0

    def test_fixed_strike_non_exact(self):
        """FIXED_STRIKE with a non-exact value should snap to nearest."""
        selection = StrikeSelection(StrikeSelectionMethod.FIXED_STRIKE, 22010.0)
        result = resolve_strike(
            selection=selection,
            option_type=OptionType.CE,
            spot=21800.0,
            available_strikes=AVAILABLE_STRIKES,
        )
        assert result == 22000.0
