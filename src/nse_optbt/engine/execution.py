"""Slippage models for backtesting execution simulation.

Slippage models adjust trade prices to approximate real-world execution
costs beyond commissions.  A BUY order gets a worse (higher) fill price,
and a SELL order gets a worse (lower) fill price.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class SlippageModel(ABC):
    """Abstract base class for slippage models."""

    @abstractmethod
    def apply(self, price: float, direction: str) -> float:
        """Apply slippage to a price.

        Parameters
        ----------
        price:
            The theoretical fill price (e.g. close price from chain).
        direction:
            ``"BUY"`` or ``"SELL"``.

        Returns
        -------
        float
            The adjusted price after slippage.  Always worse than the
            input price for the trader:
            - BUY: adjusted >= price
            - SELL: adjusted <= price
        """
        ...


# ---------------------------------------------------------------------------
# Concrete implementations
# ---------------------------------------------------------------------------

class NoSlippage(SlippageModel):
    """No slippage -- theoretical fills at exact prices."""

    def apply(self, price: float, direction: str) -> float:
        return price

    def __repr__(self) -> str:
        return "NoSlippage()"


class FixedBpsSlippage(SlippageModel):
    """Fixed basis-points slippage.

    Adjusts the price by a fixed number of basis points (1 bp = 0.01%).
    For example, 5 bps on a price of 100 adds 0.05 for a BUY.

    Parameters
    ----------
    bps:
        Number of basis points of slippage.  Default is 5 bps.
    """

    def __init__(self, bps: float = 5.0) -> None:
        if bps < 0:
            raise ValueError(f"bps must be non-negative, got {bps}")
        self._bps = bps
        self._factor = bps / 10_000.0

    @property
    def bps(self) -> float:
        return self._bps

    def apply(self, price: float, direction: str) -> float:
        slip = price * self._factor
        if direction.upper() == "BUY":
            return price + slip
        else:
            return max(0.0, price - slip)

    def __repr__(self) -> str:
        return f"FixedBpsSlippage(bps={self._bps})"


class FixedPointsSlippage(SlippageModel):
    """Fixed absolute-points slippage.

    Adds (BUY) or subtracts (SELL) a fixed number of points from the
    price regardless of the price level.

    Parameters
    ----------
    points:
        Number of points of slippage.  Default is 0.5 points.
    """

    def __init__(self, points: float = 0.5) -> None:
        if points < 0:
            raise ValueError(f"points must be non-negative, got {points}")
        self._points = points

    @property
    def points(self) -> float:
        return self._points

    def apply(self, price: float, direction: str) -> float:
        if direction.upper() == "BUY":
            return price + self._points
        else:
            return max(0.0, price - self._points)

    def __repr__(self) -> str:
        return f"FixedPointsSlippage(points={self._points})"


class PercentageSlippage(SlippageModel):
    """Percentage-based slippage.

    Similar to BPS but specified as a percentage (e.g. 0.05 for 0.05%).

    Parameters
    ----------
    pct:
        Slippage as a percentage of price.  Default is 0.05 (i.e. 0.05%).
    """

    def __init__(self, pct: float = 0.05) -> None:
        if pct < 0:
            raise ValueError(f"pct must be non-negative, got {pct}")
        self._pct = pct
        self._factor = pct / 100.0

    @property
    def pct(self) -> float:
        return self._pct

    def apply(self, price: float, direction: str) -> float:
        slip = price * self._factor
        if direction.upper() == "BUY":
            return price + slip
        else:
            return max(0.0, price - slip)

    def __repr__(self) -> str:
        return f"PercentageSlippage(pct={self._pct})"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_SLIPPAGE_REGISTRY: dict[str, type[SlippageModel]] = {
    "none": NoSlippage,
    "fixed_bps": FixedBpsSlippage,
    "fixed_points": FixedPointsSlippage,
    "percentage": PercentageSlippage,
}


def get_slippage_model(model_name: str, **kwargs) -> SlippageModel:
    """Factory function to create a slippage model by name.

    Parameters
    ----------
    model_name:
        Name of the slippage model.  One of: ``"none"``,
        ``"fixed_bps"``, ``"fixed_points"``, ``"percentage"``.
    **kwargs:
        Keyword arguments passed to the model constructor
        (e.g. ``bps=10`` for ``FixedBpsSlippage``).

    Returns
    -------
    SlippageModel
        An instance of the requested slippage model.

    Raises
    ------
    ValueError
        If *model_name* is not recognized.
    """
    key = model_name.lower().strip()
    cls = _SLIPPAGE_REGISTRY.get(key)
    if cls is None:
        available = ", ".join(sorted(_SLIPPAGE_REGISTRY.keys()))
        raise ValueError(
            f"Unknown slippage model '{model_name}'. "
            f"Available: {available}"
        )
    return cls(**kwargs)
