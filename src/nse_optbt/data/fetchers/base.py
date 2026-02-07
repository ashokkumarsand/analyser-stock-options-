from __future__ import annotations
from abc import ABC, abstractmethod
from datetime import date
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

class DataFetcher(ABC):
    """Abstract interface for NSE data fetchers."""

    @abstractmethod
    def fetch_option_chain(self, symbol: str, trade_date: date) -> pd.DataFrame:
        """Fetch option chain data for a symbol on a given date.

        Returns DataFrame with columns: date, symbol, expiry_date, strike, option_type,
        open, high, low, close, settle_price, volume, oi, contracts, underlying_close
        """
        ...

    @abstractmethod
    def fetch_underlying(self, symbol: str, from_date: date, to_date: date) -> pd.DataFrame:
        """Fetch underlying (spot/futures) price data."""
        ...

    @abstractmethod
    def fetch_date_range(self, symbol: str, from_date: date, to_date: date) -> pd.DataFrame:
        """Fetch option chain data for a date range."""
        ...
