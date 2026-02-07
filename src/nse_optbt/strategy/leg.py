from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class OptionType(str, Enum):
    CE = "CE"
    PE = "PE"


class Direction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class StrikeSelectionMethod(str, Enum):
    ATM = "atm"                    # At the money
    OTM_PCT = "otm_pct"           # X% OTM from spot
    ITM_PCT = "itm_pct"           # X% ITM from spot
    OTM_POINTS = "otm_points"     # X points OTM
    ITM_POINTS = "itm_points"     # X points ITM
    DELTA = "delta"               # By delta value
    FIXED_STRIKE = "fixed_strike" # Exact strike price
    NEAREST = "nearest"           # Nearest to a given value


@dataclass(frozen=True)
class StrikeSelection:
    method: StrikeSelectionMethod
    value: float = 0.0  # The parameter for the method (pct, points, delta value, etc.)


@dataclass
class OptionLeg:
    option_type: OptionType
    direction: Direction
    lots: int = 1
    strike_selection: StrikeSelection = field(
        default_factory=lambda: StrikeSelection(StrikeSelectionMethod.ATM)
    )
    expiry_offset: int = 0  # 0 = nearest expiry, 1 = next, etc. For calendar spreads
    label: str = ""  # Optional label for identification

    @property
    def is_buy(self) -> bool:
        return self.direction == Direction.BUY

    @property
    def is_sell(self) -> bool:
        return self.direction == Direction.SELL

    @property
    def sign(self) -> int:
        return 1 if self.is_buy else -1
