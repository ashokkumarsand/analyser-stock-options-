"""jugaad-data adapter for NSE derivatives data.

Secondary / fallback data source. Uses the ``jugaad_data`` package
(https://github.com/jugaad-py/jugaad-data) which scrapes the NSE website
behind the scenes.

Install with::

    pip install jugaad-data
"""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from typing import Optional

import pandas as pd

from nse_optbt.data.fetchers.base import DataFetcher

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_RATE_LIMIT_SLEEP = 1.5  # seconds between consecutive requests

_OUT_COLUMNS = [
    "date", "symbol", "expiry_date", "strike", "option_type",
    "open", "high", "low", "close", "settle_price",
    "volume", "oi", "contracts", "underlying_close",
]


def _trading_days(from_date: date, to_date: date) -> list[date]:
    """Generate weekday dates between *from_date* and *to_date* inclusive."""
    days: list[date] = []
    current = from_date
    while current <= to_date:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


# ---------------------------------------------------------------------------
# JugaadFetcher
# ---------------------------------------------------------------------------

class JugaadFetcher(DataFetcher):
    """Fetch NSE derivatives data via the ``jugaad-data`` library.

    Parameters
    ----------
    rate_limit : float, optional
        Minimum seconds between requests.  Default 1.5.
    """

    def __init__(self, rate_limit: float = _RATE_LIMIT_SLEEP) -> None:
        self._rate_limit = rate_limit
        self._last_request_ts: float = 0.0
        self._nse: Optional[object] = None  # lazy import

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_nse(self):
        """Lazily import and return a ``jugaad_data.nse.NSEHistory`` instance."""
        if self._nse is None:
            try:
                from jugaad_data.nse import NSEHistory  # type: ignore[import-untyped]
            except ImportError as exc:
                raise ImportError(
                    "jugaad-data is not installed. "
                    "Install it with: pip install jugaad-data"
                ) from exc
            self._nse = NSEHistory()
        return self._nse

    def _throttle(self) -> None:
        """Enforce minimum gap between requests."""
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self._rate_limit:
            time.sleep(self._rate_limit - elapsed)

    def _fetch_raw(self, symbol: str, from_date: date, to_date: date) -> pd.DataFrame:
        """Call ``NSEHistory.derivatives_data`` with throttling."""
        nse = self._get_nse()
        self._throttle()
        try:
            df = nse.derivatives_data(symbol, from_date, to_date)  # type: ignore[union-attr]
            self._last_request_ts = time.monotonic()
            return df
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "jugaad-data request failed for %s [%s -> %s]: %s",
                symbol, from_date, to_date, exc,
            )
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # Column mapping
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_underlying_close(df: pd.DataFrame, symbol: str, trade_date: date) -> float | None:
        """Try to pull the underlying close from FUTIDX rows in the same batch."""
        fut = df[
            (df.get("INSTRUMENT", pd.Series(dtype=str)) == "FUTIDX")
            & (df.get("SYMBOL", pd.Series(dtype=str)) == symbol)
        ]
        if fut.empty:
            return None

        if "EXPIRY_DT" in fut.columns:
            fut = fut.copy()
            fut["_expiry"] = pd.to_datetime(fut["EXPIRY_DT"], dayfirst=True, errors="coerce")
            fut = fut.sort_values("_expiry")

        close_col = "CLOSE" if "CLOSE" in fut.columns else "close"
        if close_col in fut.columns:
            return float(fut.iloc[0][close_col])
        return None

    @staticmethod
    def _map_columns(df: pd.DataFrame, underlying_close_map: dict[date, float | None]) -> pd.DataFrame:
        """Map jugaad-data columns to our standard schema."""
        if df.empty:
            return pd.DataFrame(columns=_OUT_COLUMNS)

        # jugaad-data returns columns with varying casing; normalise
        col_map: dict[str, str] = {}
        for c in df.columns:
            col_map[c.strip().upper()] = c

        def _col(name: str):
            """Resolve a column name case-insensitively."""
            return col_map.get(name.upper(), name)

        out = pd.DataFrame()

        # Date
        if "TIMESTAMP" in col_map:
            out["date"] = pd.to_datetime(df[_col("TIMESTAMP")], dayfirst=True, errors="coerce").dt.date
        elif "DATE" in col_map:
            out["date"] = pd.to_datetime(df[_col("DATE")], dayfirst=True, errors="coerce").dt.date
        else:
            out["date"] = pd.NaT

        out["symbol"] = df[_col("SYMBOL")].values if "SYMBOL" in col_map else ""

        # Expiry
        if "EXPIRY_DT" in col_map:
            out["expiry_date"] = pd.to_datetime(df[_col("EXPIRY_DT")], dayfirst=True, errors="coerce")
        elif "EXPIRY" in col_map:
            out["expiry_date"] = pd.to_datetime(df[_col("EXPIRY")], dayfirst=True, errors="coerce")
        else:
            out["expiry_date"] = pd.NaT

        out["strike"] = pd.to_numeric(df[_col("STRIKE_PR")], errors="coerce") if "STRIKE_PR" in col_map else 0.0
        out["option_type"] = df[_col("OPTION_TYP")].str.strip().values if "OPTION_TYP" in col_map else ""
        out["open"] = pd.to_numeric(df[_col("OPEN")], errors="coerce") if "OPEN" in col_map else 0.0
        out["high"] = pd.to_numeric(df[_col("HIGH")], errors="coerce") if "HIGH" in col_map else 0.0
        out["low"] = pd.to_numeric(df[_col("LOW")], errors="coerce") if "LOW" in col_map else 0.0
        out["close"] = pd.to_numeric(df[_col("CLOSE")], errors="coerce") if "CLOSE" in col_map else 0.0
        out["settle_price"] = pd.to_numeric(df[_col("SETTLE_PR")], errors="coerce") if "SETTLE_PR" in col_map else 0.0

        # Volume — jugaad-data may return VAL_INLACS (in lakhs)
        if "VAL_INLACS" in col_map:
            out["volume"] = (pd.to_numeric(df[_col("VAL_INLACS")], errors="coerce") * 100_000).astype("Int64")
        elif "VOLUME" in col_map:
            out["volume"] = pd.to_numeric(df[_col("VOLUME")], errors="coerce").astype("Int64")
        else:
            out["volume"] = 0

        out["oi"] = pd.to_numeric(df[_col("OPEN_INT")], errors="coerce").astype("Int64") if "OPEN_INT" in col_map else 0
        out["contracts"] = pd.to_numeric(df[_col("CONTRACTS")], errors="coerce").astype("Int64") if "CONTRACTS" in col_map else 0

        # Underlying close lookup
        out["underlying_close"] = out["date"].map(underlying_close_map)

        return out[_OUT_COLUMNS]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch_option_chain(self, symbol: str, trade_date: date) -> pd.DataFrame:
        """Fetch option chain for a single date."""
        raw = self._fetch_raw(symbol, trade_date, trade_date)
        if raw.empty:
            return pd.DataFrame(columns=_OUT_COLUMNS)

        uc = self._extract_underlying_close(raw, symbol, trade_date)
        uc_map: dict[date, float | None] = {trade_date: uc}

        # Filter for OPTIDX only
        col_upper = {c.strip().upper(): c for c in raw.columns}
        if "INSTRUMENT" in col_upper:
            raw = raw[raw[col_upper["INSTRUMENT"]].str.strip() == "OPTIDX"]

        return self._map_columns(raw, uc_map)

    def fetch_underlying(self, symbol: str, from_date: date, to_date: date) -> pd.DataFrame:
        """Fetch underlying close from FUTIDX rows."""
        raw = self._fetch_raw(symbol, from_date, to_date)
        if raw.empty:
            return pd.DataFrame(columns=["date", "symbol", "close"])

        col_upper = {c.strip().upper(): c for c in raw.columns}
        if "INSTRUMENT" not in col_upper:
            return pd.DataFrame(columns=["date", "symbol", "close"])

        fut = raw[raw[col_upper["INSTRUMENT"]].str.strip() == "FUTIDX"].copy()
        if fut.empty:
            return pd.DataFrame(columns=["date", "symbol", "close"])

        date_col = col_upper.get("TIMESTAMP", col_upper.get("DATE", ""))
        close_col = col_upper.get("CLOSE", "")
        expiry_col = col_upper.get("EXPIRY_DT", col_upper.get("EXPIRY", ""))

        fut["_date"] = pd.to_datetime(fut[date_col], dayfirst=True, errors="coerce").dt.date
        if expiry_col:
            fut["_expiry"] = pd.to_datetime(fut[expiry_col], dayfirst=True, errors="coerce")
            fut = fut.sort_values(["_date", "_expiry"]).drop_duplicates(subset=["_date"], keep="first")

        records = [
            {"date": row["_date"], "symbol": symbol, "close": float(row[close_col])}
            for _, row in fut.iterrows()
            if pd.notna(row.get(close_col))
        ]
        return pd.DataFrame(records) if records else pd.DataFrame(columns=["date", "symbol", "close"])

    def fetch_date_range(self, symbol: str, from_date: date, to_date: date) -> pd.DataFrame:
        """Fetch option chain data for a date range.

        Fetches data in weekly chunks to stay within jugaad-data's
        comfort zone and avoid timeouts.
        """
        chunk_size = timedelta(days=7)
        frames: list[pd.DataFrame] = []

        chunk_start = from_date
        while chunk_start <= to_date:
            chunk_end = min(chunk_start + chunk_size - timedelta(days=1), to_date)
            raw = self._fetch_raw(symbol, chunk_start, chunk_end)

            if not raw.empty:
                col_upper = {c.strip().upper(): c for c in raw.columns}

                # Extract underlying close per date
                uc_map: dict[date, float | None] = {}
                for td in _trading_days(chunk_start, chunk_end):
                    uc_map[td] = self._extract_underlying_close(raw, symbol, td)

                # Filter for OPTIDX
                if "INSTRUMENT" in col_upper:
                    opts = raw[raw[col_upper["INSTRUMENT"]].str.strip() == "OPTIDX"]
                else:
                    opts = raw

                mapped = self._map_columns(opts, uc_map)
                if not mapped.empty:
                    frames.append(mapped)

            chunk_start = chunk_end + timedelta(days=1)

        if not frames:
            return pd.DataFrame(columns=_OUT_COLUMNS)

        return pd.concat(frames, ignore_index=True)
