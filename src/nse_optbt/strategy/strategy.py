from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

from .leg import OptionLeg
from .signals import EntryCondition, ExitCondition


@dataclass
class Strategy:
    name: str
    legs: list[OptionLeg] = field(default_factory=list)
    entry: EntryCondition = field(default_factory=EntryCondition)
    exit: ExitCondition = field(default_factory=ExitCondition)
    description: str = ""

    @property
    def is_credit(self) -> bool:
        """True if strategy collects net premium (more sells than buys by value)."""
        return sum(leg.sign for leg in self.legs) < 0

    @property
    def num_legs(self) -> int:
        return len(self.legs)

    @property
    def total_lots_long(self) -> int:
        return sum(leg.lots for leg in self.legs if leg.is_buy)

    @property
    def total_lots_short(self) -> int:
        return sum(leg.lots for leg in self.legs if leg.is_sell)

    def validate(self) -> list[str]:
        """Validate strategy configuration. Returns list of errors."""
        errors = []
        if not self.legs:
            errors.append("Strategy must have at least one leg")
        if not self.name:
            errors.append("Strategy must have a name")
        return errors
