"""NSE Bhav Copy downloader and parser.

Primary data source for historical NSE derivatives data.
Downloads daily bhav copy ZIP files from NSE archives, parses the CSV inside,
and returns standardised DataFrames.
"""

from __future__ import annotations

import io
import logging
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import httpx
import pandas as pd

from nse_optbt.data.fetchers.base import DataFetcher

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MONTH_MAP = {
    1: "JAN", 2: "FEB", 3: "MAR", 4: "APR",
    5: "MAY", 6: "JUN", 7: "JUL", 8: "AUG",
    9: "SEP", 10: "OCT", 11: "NOV", 12: "DEC",
}

_NSE_BHAV_URL = (
    "https://nsearchives.nseindia.com/content/historical/DERIVATIVES"
    "/{year}/{month}/fo{dd}{mon}{yyyy}bhav.csv.zip"
)

_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer": "https://www.nseindia.com/",
    "Connection": "keep-alive",
}

_MAX_RETRIES = 3
_RETRY_BACKOFF = 2.0        # seconds; doubles on each retry
_RATE_LIMIT_SLEEP = 2.5     # seconds between consecutive downloads

# Standard output columns (order matters)
_OUT_COLUMNS = [
    "date", "symbol", "expiry_date", "strike", "option_type",
    "open", "high", "low", "close", "settle_price",
    "volume", "oi", "contracts", "underlying_close",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_url(trade_date: date) -> str:
    """Build the NSE bhav copy URL for a given date."""
    dd = f"{trade_date.day:02d}"
    mon = _MONTH_MAP[trade_date.month]
    yyyy = str(trade_date.year)
    return _NSE_BHAV_URL.format(year=yyyy, month=mon, dd=dd, mon=mon, yyyy=yyyy)


def _cache_path(cache_dir: Path, trade_date: date) -> Path:
    """Return the local cache path for a bhav copy ZIP."""
    dd = f"{trade_date.day:02d}"
    mon = _MONTH_MAP[trade_date.month]
    yyyy = str(trade_date.year)
    return cache_dir / f"fo{dd}{mon}{yyyy}bhav.csv.zip"


def _trading_days(from_date: date, to_date: date) -> list[date]:
    """Generate weekday dates between *from_date* and *to_date* inclusive."""
    days: list[date] = []
    current = from_date
    while current <= to_date:
        if current.weekday() < 5:  # Mon–Fri
            days.append(current)
        current += timedelta(days=1)
    return days


def _parse_bhav_csv(raw_csv: bytes) -> pd.DataFrame:
    """Read the CSV that lives inside the bhav copy ZIP."""
    df = pd.read_csv(
        io.BytesIO(raw_csv),
        dtype={
            "INSTRUMENT": str,
            "SYMBOL": str,
            "OPTION_TYP": str,
        },
    )
    # Strip whitespace from column names (NSE sometimes pads them)
    df.columns = df.columns.str.strip()
    return df


# ---------------------------------------------------------------------------
# BhavCopyFetcher
# ---------------------------------------------------------------------------

class BhavCopyFetcher(DataFetcher):
    """Download and parse NSE daily derivative bhav copies.

    Parameters
    ----------
    cache_dir : str or Path, optional
        Directory to store downloaded ZIP files. Defaults to ``data/raw/``.
    timeout : float, optional
        HTTP request timeout in seconds.  Default 30.
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._cache_dir = Path(cache_dir) if cache_dir else Path("data/raw")
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._timeout = timeout
        self._last_request_ts: float = 0.0
        self._client: Optional[httpx.Client] = None

    # ------------------------------------------------------------------
    # Internal download helpers
    # ------------------------------------------------------------------

    def _rate_limit(self) -> None:
        """Enforce a minimum gap between successive HTTP requests."""
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < _RATE_LIMIT_SLEEP:
            time.sleep(_RATE_LIMIT_SLEEP - elapsed)

    def _get_client(self) -> httpx.Client:
        """Return a persistent HTTP client with NSE session cookies."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.Client(
                headers=_NSE_HEADERS,
                timeout=self._timeout,
                follow_redirects=True,
            )
            # Establish session cookies by visiting NSE homepage
            try:
                self._client.get("https://www.nseindia.com/")
                time.sleep(1.5)
            except Exception:
                pass  # Continue even if homepage fails
        return self._client

    def _refresh_session(self) -> None:
        """Close and re-create the HTTP session (e.g. after 403)."""
        if self._client and not self._client.is_closed:
            self._client.close()
        self._client = None

    def _download_zip(self, trade_date: date) -> bytes:
        """Download the bhav copy ZIP (with retries), return raw bytes."""
        url = _build_url(trade_date)
        logger.info("Downloading bhav copy: %s", url)

        backoff = _RETRY_BACKOFF
        last_exc: Optional[Exception] = None

        for attempt in range(1, _MAX_RETRIES + 1):
            self._rate_limit()
            try:
                client = self._get_client()
                resp = client.get(url)
                resp.raise_for_status()
                self._last_request_ts = time.monotonic()
                return resp.content

            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                logger.warning(
                    "HTTP %d for %s (attempt %d/%d)",
                    status, url, attempt, _MAX_RETRIES,
                )
                if status == 403:
                    # Session expired — refresh and retry
                    self._refresh_session()
                    last_exc = exc
                elif status == 404:
                    raise FileNotFoundError(
                        f"Bhav copy not available for {trade_date} "
                        f"(HTTP {status})"
                    ) from exc
                else:
                    last_exc = exc

            except (httpx.ConnectError, httpx.ReadTimeout, httpx.PoolTimeout) as exc:
                logger.warning(
                    "Connection error for %s (attempt %d/%d): %s",
                    url, attempt, _MAX_RETRIES, exc,
                )
                self._refresh_session()
                last_exc = exc

            time.sleep(backoff)
            backoff *= 2

        raise ConnectionError(
            f"Failed to download bhav copy for {trade_date} "
            f"after {_MAX_RETRIES} retries"
        ) from last_exc

    def _get_bhav_csv(self, trade_date: date) -> pd.DataFrame:
        """Return the full bhav copy DataFrame for *trade_date*.

        Uses a local file cache so repeated requests are free.
        """
        cached = _cache_path(self._cache_dir, trade_date)

        if cached.exists():
            logger.debug("Using cached bhav copy: %s", cached)
            zip_bytes = cached.read_bytes()
        else:
            zip_bytes = self._download_zip(trade_date)
            cached.write_bytes(zip_bytes)
            logger.debug("Cached bhav copy to %s", cached)

        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(
                    f"No CSV file found inside bhav copy ZIP for {trade_date}"
                )
            csv_bytes = zf.read(csv_names[0])

        return _parse_bhav_csv(csv_bytes)

    # ------------------------------------------------------------------
    # Underlying (FUTIDX) close extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _get_underlying_close(bhav_df: pd.DataFrame, symbol: str) -> float | None:
        """Extract the underlying close from the nearest-expiry FUTIDX row."""
        fut = bhav_df[
            (bhav_df["INSTRUMENT"] == "FUTIDX")
            & (bhav_df["SYMBOL"] == symbol)
        ].copy()

        if fut.empty:
            return None

        fut["_expiry"] = pd.to_datetime(fut["EXPIRY_DT"], format="%d-%b-%Y")
        fut = fut.sort_values("_expiry")
        return float(fut.iloc[0]["CLOSE"])

    # ------------------------------------------------------------------
    # Column mapping
    # ------------------------------------------------------------------

    @staticmethod
    def _map_columns(df: pd.DataFrame, trade_date: date, underlying_close: float | None) -> pd.DataFrame:
        """Map raw bhav copy columns to the standard output schema."""
        n = len(df)
        val_col = "VAL_INLAKH" if "VAL_INLAKH" in df.columns else "VAL_INLACS"
        out = pd.DataFrame({
            "date": [trade_date] * n,
            "symbol": df["SYMBOL"].values,
            "expiry_date": pd.to_datetime(df["EXPIRY_DT"], format="%d-%b-%Y").values,
            "strike": df["STRIKE_PR"].astype(float).values,
            "option_type": df["OPTION_TYP"].str.strip().values,
            "open": df["OPEN"].astype(float).values,
            "high": df["HIGH"].astype(float).values,
            "low": df["LOW"].astype(float).values,
            "close": df["CLOSE"].astype(float).values,
            "settle_price": df["SETTLE_PR"].astype(float).values,
            "volume": (df[val_col].astype(float) * 100_000).astype(int).values,
            "oi": df["OPEN_INT"].astype(int).values,
            "contracts": df["CONTRACTS"].astype(int).values,
            "underlying_close": [underlying_close] * n,
        })
        return out[_OUT_COLUMNS]

    # ------------------------------------------------------------------
    # Public API — DataFetcher interface
    # ------------------------------------------------------------------

    def fetch_option_chain(self, symbol: str, trade_date: date) -> pd.DataFrame:
        """Fetch option chain data for *symbol* on *trade_date*.

        Raises ``FileNotFoundError`` when the bhav copy is not available
        (e.g. market holiday or weekend).
        """
        bhav = self._get_bhav_csv(trade_date)

        underlying_close = self._get_underlying_close(bhav, symbol)

        options = bhav[
            (bhav["INSTRUMENT"] == "OPTIDX")
            & (bhav["SYMBOL"] == symbol)
        ].copy()

        if options.empty:
            logger.warning(
                "No OPTIDX data for %s on %s", symbol, trade_date,
            )
            return pd.DataFrame(columns=_OUT_COLUMNS)

        return self._map_columns(options, trade_date, underlying_close)

    def fetch_underlying(self, symbol: str, from_date: date, to_date: date) -> pd.DataFrame:
        """Fetch underlying close prices from FUTIDX data for a date range."""
        records: list[dict] = []

        for td in _trading_days(from_date, to_date):
            try:
                bhav = self._get_bhav_csv(td)
            except (FileNotFoundError, ConnectionError) as exc:
                logger.debug("Skipping %s: %s", td, exc)
                continue

            close = self._get_underlying_close(bhav, symbol)
            if close is not None:
                records.append({"date": td, "symbol": symbol, "close": close})

        if not records:
            return pd.DataFrame(columns=["date", "symbol", "close"])

        return pd.DataFrame(records)

    def fetch_date_range(self, symbol: str, from_date: date, to_date: date) -> pd.DataFrame:
        """Fetch option chain data for every trading day in [from_date, to_date]."""
        frames: list[pd.DataFrame] = []

        for td in _trading_days(from_date, to_date):
            try:
                df = self.fetch_option_chain(symbol, td)
            except (FileNotFoundError, ConnectionError) as exc:
                logger.info("Skipping %s: %s", td, exc)
                continue

            if not df.empty:
                frames.append(df)

        if not frames:
            return pd.DataFrame(columns=_OUT_COLUMNS)

        return pd.concat(frames, ignore_index=True)
