"""Pydantic data models for NSE Options Backtesting.

Defines the canonical shapes for option quotes, enriched (Greeks-bearing)
quotes, lot-size entries, expiry metadata, fetch-log entries, and
option-chain snapshots.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class OptionType(str, Enum):
    """Call or Put."""

    CE = "CE"
    PE = "PE"


class ExpiryType(str, Enum):
    """Weekly or monthly expiry."""

    WEEKLY = "weekly"
    MONTHLY = "monthly"


class FetchStatus(str, Enum):
    """Outcome of a data-fetch attempt."""

    SUCCESS = "success"
    FAILURE = "failure"
    PARTIAL = "partial"


# ---------------------------------------------------------------------------
# Core models
# ---------------------------------------------------------------------------

class OptionQuote(BaseModel):
    """A single option-contract observation for one trading day."""

    date: date
    symbol: str
    expiry_date: date
    strike: float
    option_type: OptionType
    open: float
    high: float
    low: float
    close: float
    settle_price: float
    volume: int
    oi: int = Field(description="Open interest")
    contracts: int
    underlying_close: float


class EnrichedOptionQuote(OptionQuote):
    """An ``OptionQuote`` augmented with implied volatility and Greeks."""

    iv: Optional[float] = Field(None, description="Implied volatility")
    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None
    vega: Optional[float] = None
    rho: Optional[float] = None


# ---------------------------------------------------------------------------
# Auxiliary models
# ---------------------------------------------------------------------------

class LotSizeEntry(BaseModel):
    """One effective lot-size record for a symbol."""

    effective_date: date
    lot_size: int


class ExpiryInfo(BaseModel):
    """Metadata about an expiry date."""

    expiry_date: date
    symbol: str
    expiry_type: ExpiryType


class FetchLogEntry(BaseModel):
    """Audit record for a single data-fetch operation."""

    date: date
    symbol: str
    source: str
    rows_fetched: int
    status: FetchStatus
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class OptionChainSnapshot(BaseModel):
    """A full option chain for a symbol on a single trading day."""

    date: date
    symbol: str
    underlying_close: float
    quotes: list[OptionQuote] = Field(default_factory=list)
