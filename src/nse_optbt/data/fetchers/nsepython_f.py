"""nsepython adapter for NSE option chain data.

Alternative data source, best suited for **live / recent** data.
The ``nsepython`` library fetches the current option chain snapshot
from the NSE website; it is *not* designed for deep historical lookups.

Install with::

    pip install nsepython
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Optional

import pandas as pd

from nse_optbt.data.fetchers.base import DataFetcher

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_OUT_COLUMNS = [
    "date", "symbol", "expiry_date", "strike", "option_type",
    "open", "high", "low", "close", "settle_price",
    "volume", "oi", "contracts", "underlying_close",
]


# ---------------------------------------------------------------------------
# NsePythonFetcher
# ---------------------------------------------------------------------------

class NsePythonFetcher(DataFetcher):
    """Thin wrapper around ``nsepython.option_chain`` for live/recent data.

    .. warning::
        ``nsepython`` is designed for the *current* option chain snapshot.
        Requesting historical dates will raise ``NotImplementedError``.
    """

    def __init__(self) -> None:
        self._nsepython: Optional[object] = None  # lazy import

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_module(self):
        """Lazily import and return the ``nsepython`` module."""
        if self._nsepython is None:
            try:
                import nsepython as nsp  # type: ignore[import-untyped]
            except ImportError as exc:
                raise ImportError(
                    "nsepython is not installed. "
                    "Install it with: pip install nsepython"
                ) from exc
            self._nsepython = nsp
        return self._nsepython

    @staticmethod
    def _parse_chain(raw: dict, symbol: str, trade_date: date) -> pd.DataFrame:
        """Convert the nested dict returned by ``option_chain()`` into a flat DataFrame.

        ``nsepython.option_chain`` returns a dict with structure::

            {
                "records": {
                    "underlyingValue": 22450.5,
                    "expiryDates": [...],
                    "data": [
                        {
                            "strikePrice": 22000,
                            "expiryDate": "27-Feb-2025",
                            "CE": {"openInterest": ..., "lastPrice": ..., ...},
                            "PE": {"openInterest": ..., "lastPrice": ..., ...},
                        },
                        ...
                    ]
                }
            }
        """
        records_section = raw.get("records", {})
        underlying_close = records_section.get("underlyingValue")
        data_rows = records_section.get("data", [])

        if not data_rows:
            return pd.DataFrame(columns=_OUT_COLUMNS)

        rows: list[dict] = []

        for entry in data_rows:
            strike = entry.get("strikePrice", 0.0)
            expiry_str = entry.get("expiryDate", "")

            try:
                expiry_date = pd.to_datetime(expiry_str, dayfirst=True)
            except Exception:  # noqa: BLE001
                expiry_date = pd.NaT

            for opt_type in ("CE", "PE"):
                opt = entry.get(opt_type)
                if opt is None:
                    continue

                rows.append({
                    "date": trade_date,
                    "symbol": symbol,
                    "expiry_date": expiry_date,
                    "strike": float(strike),
                    "option_type": opt_type,
                    "open": float(opt.get("openPrice", 0.0) or 0.0),
                    "high": float(opt.get("highPrice", 0.0) or 0.0),
                    "low": float(opt.get("lowPrice", 0.0) or 0.0),
                    "close": float(opt.get("lastPrice", 0.0) or 0.0),
                    "settle_price": float(opt.get("lastPrice", 0.0) or 0.0),
                    "volume": int(opt.get("totalTradedVolume", 0) or 0),
                    "oi": int(opt.get("openInterest", 0) or 0),
                    "contracts": int(opt.get("totalTradedVolume", 0) or 0),
                    "underlying_close": underlying_close,
                })

        if not rows:
            return pd.DataFrame(columns=_OUT_COLUMNS)

        return pd.DataFrame(rows, columns=_OUT_COLUMNS)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch_option_chain(self, symbol: str, trade_date: date) -> pd.DataFrame:
        """Fetch the option chain for *symbol*.

        Only today's date (or very recent) is reliably supported.
        Passing an older ``trade_date`` will log a warning and attempt
        the call anyway; ``nsepython`` may return current data regardless
        of the date passed.

        Raises ``NotImplementedError`` for clearly historical dates
        (more than 5 days in the past).
        """
        today = date.today()
        days_ago = (today - trade_date).days

        if days_ago > 5:
            raise NotImplementedError(
                f"nsepython does not support historical data. "
                f"Requested date {trade_date} is {days_ago} days in the past. "
                f"Use BhavCopyFetcher or JugaadFetcher for historical lookups."
            )

        if days_ago > 0:
            logger.warning(
                "nsepython is best for live data; requested date %s may "
                "return current-day data instead.",
                trade_date,
            )

        nsp = self._get_module()

        try:
            raw = nsp.option_chain(symbol)  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001
            logger.error("nsepython option_chain(%s) failed: %s", symbol, exc)
            return pd.DataFrame(columns=_OUT_COLUMNS)

        if not isinstance(raw, dict):
            logger.error(
                "Unexpected return type from nsepython.option_chain: %s",
                type(raw).__name__,
            )
            return pd.DataFrame(columns=_OUT_COLUMNS)

        return self._parse_chain(raw, symbol, trade_date)

    def fetch_underlying(self, symbol: str, from_date: date, to_date: date) -> pd.DataFrame:
        """Fetch underlying price — only current snapshot is available.

        Raises ``NotImplementedError`` for historical ranges.
        """
        today = date.today()
        if (today - from_date).days > 5:
            raise NotImplementedError(
                "nsepython does not support historical underlying data. "
                "Use BhavCopyFetcher or JugaadFetcher."
            )

        nsp = self._get_module()

        try:
            raw = nsp.option_chain(symbol)  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001
            logger.error("nsepython option_chain(%s) failed: %s", symbol, exc)
            return pd.DataFrame(columns=["date", "symbol", "close"])

        if not isinstance(raw, dict):
            return pd.DataFrame(columns=["date", "symbol", "close"])

        underlying = raw.get("records", {}).get("underlyingValue")
        if underlying is None:
            return pd.DataFrame(columns=["date", "symbol", "close"])

        return pd.DataFrame([{
            "date": today,
            "symbol": symbol,
            "close": float(underlying),
        }])

    def fetch_date_range(self, symbol: str, from_date: date, to_date: date) -> pd.DataFrame:
        """Fetch option chain data for a date range.

        Since ``nsepython`` only provides a current snapshot, this method
        raises ``NotImplementedError`` for any range that extends more
        than 5 days into the past.
        """
        today = date.today()
        if (today - from_date).days > 5:
            raise NotImplementedError(
                "nsepython does not support historical date ranges. "
                "Use BhavCopyFetcher or JugaadFetcher for backtesting."
            )

        # For a very recent range, just return today's snapshot
        logger.info(
            "nsepython: returning current snapshot for date range %s -> %s",
            from_date, to_date,
        )
        return self.fetch_option_chain(symbol, today)
