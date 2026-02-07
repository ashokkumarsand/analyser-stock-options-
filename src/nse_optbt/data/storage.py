"""Parquet storage layer with DuckDB-powered queries.

Manages reading/writing of partitioned Parquet files for option quotes and
underlying price data.  Uses PyArrow for writing (with schemas from
``schema.py``) and DuckDB for analytical queries with predicate pushdown.

Directory layout::

    <base_dir>/parquet/options/<SYMBOL>/year=YYYY/month=MM/data.parquet
    <base_dir>/parquet/underlying/<SYMBOL>/year=YYYY/data.parquet
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from nse_optbt.config import get_config
from nse_optbt.data.schema import OPTION_QUOTE_SCHEMA, UNDERLYING_SCHEMA

logger = logging.getLogger(__name__)


class ParquetStore:
    """Read/write Parquet files and query them via DuckDB.

    Parameters
    ----------
    base_dir:
        Root data directory.  When *None* the value from
        ``config.data.parquet_dir`` is used.
    """

    def __init__(self, base_dir: str | Path | None = None) -> None:
        if base_dir is None:
            cfg = get_config()
            base_dir = cfg.data.parquet_dir
        self._base_dir = Path(base_dir).resolve()
        self._options_dir = self._base_dir / "options"
        self._underlying_dir = self._base_dir / "underlying"
        # Ensure top-level directories exist
        self._options_dir.mkdir(parents=True, exist_ok=True)
        self._underlying_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @property
    def base_dir(self) -> Path:
        """Return the resolved base directory."""
        return self._base_dir

    def _options_path(self, symbol: str, year: int, month: int) -> Path:
        """Return the Parquet path for a given symbol/year/month partition."""
        return (
            self._options_dir
            / symbol.upper()
            / f"year={year}"
            / f"month={month:02d}"
            / "data.parquet"
        )

    def _underlying_path(self, symbol: str, year: int) -> Path:
        """Return the Parquet path for underlying data for a symbol/year."""
        return (
            self._underlying_dir
            / symbol.upper()
            / f"year={year}"
            / "data.parquet"
        )

    def _options_glob(self, symbol: str) -> str:
        """Return a glob pattern covering all option partitions for *symbol*."""
        return str(
            self._options_dir / symbol.upper() / "year=*" / "month=*" / "data.parquet"
        )

    def _underlying_glob(self, symbol: str) -> str:
        """Return a glob pattern covering all underlying files for *symbol*."""
        return str(
            self._underlying_dir / symbol.upper() / "year=*" / "data.parquet"
        )

    @staticmethod
    def _ensure_parent(path: Path) -> None:
        """Create parent directories for *path* if they do not exist."""
        path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _get_duckdb_conn() -> duckdb.DuckDBPyConnection:
        """Return a fresh in-memory DuckDB connection."""
        return duckdb.connect(database=":memory:")

    # ------------------------------------------------------------------
    # Write methods
    # ------------------------------------------------------------------

    def write_options(self, df: pd.DataFrame, symbol: str) -> None:
        """Append / merge option data into partitioned Parquet files.

        Data is partitioned by ``(year, month)`` derived from the ``date``
        column.  Within each partition the new data is merged (upsert) with
        any existing records using the natural key
        ``(date, symbol, expiry_date, strike, option_type)``.

        Parameters
        ----------
        df:
            DataFrame containing option quote data.  Must have at least the
            columns defined in ``OPTION_QUOTE_SCHEMA``.
        symbol:
            Trading symbol (e.g. ``"NIFTY"``).
        """
        if df.empty:
            logger.warning("write_options called with empty DataFrame for %s", symbol)
            return

        df = df.copy()
        # Normalise date columns
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
        df["symbol"] = symbol.upper()

        # Derive partition keys
        df["_year"] = df["date"].apply(lambda d: d.year)
        df["_month"] = df["date"].apply(lambda d: d.month)

        merge_keys = ["date", "symbol", "expiry_date", "strike", "option_type"]

        for (year, month), part_df in df.groupby(["_year", "_month"]):
            part_df = part_df.drop(columns=["_year", "_month"])
            path = self._options_path(symbol, int(year), int(month))

            if path.exists():
                existing = pd.read_parquet(path)
                # Upsert: drop matching rows from existing, then concatenate
                merged = existing.merge(
                    part_df[merge_keys].drop_duplicates(),
                    on=merge_keys,
                    how="left",
                    indicator=True,
                )
                keep_mask = merged["_merge"] == "left_only"
                existing_kept = existing.loc[keep_mask.values].reset_index(drop=True)
                part_df = pd.concat(
                    [existing_kept, part_df], ignore_index=True
                )

            # Sort for better compression / predicate pushdown
            part_df = part_df.sort_values(
                ["date", "expiry_date", "strike", "option_type"]
            ).reset_index(drop=True)

            table = pa.Table.from_pandas(part_df, schema=OPTION_QUOTE_SCHEMA)
            self._ensure_parent(path)
            pq.write_table(table, path, compression="snappy")
            logger.info(
                "Wrote %d rows to %s", len(part_df), path,
            )

    def write_underlying(self, df: pd.DataFrame, symbol: str) -> None:
        """Write underlying (spot/index) price data to partitioned Parquet.

        Data is partitioned by ``year`` derived from the ``date`` column.
        Existing data is merged (upsert) on ``(date, symbol)``.

        Parameters
        ----------
        df:
            DataFrame with underlying OHLCV data matching ``UNDERLYING_SCHEMA``.
        symbol:
            Trading symbol (e.g. ``"NIFTY"``).
        """
        if df.empty:
            logger.warning("write_underlying called with empty DataFrame for %s", symbol)
            return

        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df["symbol"] = symbol.upper()
        df["_year"] = df["date"].apply(lambda d: d.year)

        merge_keys = ["date", "symbol"]

        for year, part_df in df.groupby("_year"):
            part_df = part_df.drop(columns=["_year"])
            path = self._underlying_path(symbol, int(year))

            if path.exists():
                existing = pd.read_parquet(path)
                merged = existing.merge(
                    part_df[merge_keys].drop_duplicates(),
                    on=merge_keys,
                    how="left",
                    indicator=True,
                )
                keep_mask = merged["_merge"] == "left_only"
                existing_kept = existing.loc[keep_mask.values].reset_index(drop=True)
                part_df = pd.concat(
                    [existing_kept, part_df], ignore_index=True
                )

            part_df = part_df.sort_values("date").reset_index(drop=True)

            table = pa.Table.from_pandas(part_df, schema=UNDERLYING_SCHEMA)
            self._ensure_parent(path)
            pq.write_table(table, path, compression="snappy")
            logger.info("Wrote %d underlying rows to %s", len(part_df), path)

    # ------------------------------------------------------------------
    # Read / query methods  (DuckDB)
    # ------------------------------------------------------------------

    def read_options(
        self,
        symbol: str,
        from_date: date,
        to_date: date,
        expiry: Optional[date] = None,
        strike_range: Optional[tuple[float, float]] = None,
        option_type: Optional[str] = None,
    ) -> pd.DataFrame:
        """Query option data with filters via DuckDB.

        Parameters
        ----------
        symbol:
            Trading symbol.
        from_date, to_date:
            Inclusive date range for the ``date`` column.
        expiry:
            If provided, restrict to this single expiry date.
        strike_range:
            ``(min_strike, max_strike)`` inclusive tuple.
        option_type:
            ``"CE"`` or ``"PE"``.

        Returns
        -------
        pd.DataFrame
            Filtered option data sorted by date, expiry_date, strike,
            option_type.
        """
        glob_pattern = self._options_glob(symbol)
        con = self._get_duckdb_conn()

        conditions = [
            f"date >= '{from_date.isoformat()}'",
            f"date <= '{to_date.isoformat()}'",
        ]
        if expiry is not None:
            conditions.append(f"expiry_date = '{expiry.isoformat()}'")
        if strike_range is not None:
            lo, hi = strike_range
            conditions.append(f"strike >= {lo}")
            conditions.append(f"strike <= {hi}")
        if option_type is not None:
            conditions.append(f"option_type = '{option_type.upper()}'")

        where = " AND ".join(conditions)

        query = f"""
            SELECT *
            FROM read_parquet('{glob_pattern}', hive_partitioning=true)
            WHERE {where}
            ORDER BY date, expiry_date, strike, option_type
        """
        try:
            result = con.execute(query).fetchdf()
        except duckdb.IOException:
            logger.warning("No option data found for %s", symbol)
            result = pd.DataFrame(columns=OPTION_QUOTE_SCHEMA.names)
        finally:
            con.close()

        return result

    def read_underlying(
        self,
        symbol: str,
        from_date: date,
        to_date: date,
    ) -> pd.DataFrame:
        """Query underlying price data via DuckDB.

        Parameters
        ----------
        symbol:
            Trading symbol.
        from_date, to_date:
            Inclusive date range.

        Returns
        -------
        pd.DataFrame
            Underlying OHLCV data sorted by date.
        """
        glob_pattern = self._underlying_glob(symbol)
        con = self._get_duckdb_conn()

        query = f"""
            SELECT *
            FROM read_parquet('{glob_pattern}', hive_partitioning=true)
            WHERE date >= '{from_date.isoformat()}'
              AND date <= '{to_date.isoformat()}'
            ORDER BY date
        """
        try:
            result = con.execute(query).fetchdf()
        except duckdb.IOException:
            logger.warning("No underlying data found for %s", symbol)
            result = pd.DataFrame(columns=UNDERLYING_SCHEMA.names)
        finally:
            con.close()

        return result

    def get_option_chain(self, symbol: str, trade_date: date) -> pd.DataFrame:
        """Return the full option chain for *symbol* on a single *trade_date*.

        All strikes and expiry dates available for that date are returned.

        Parameters
        ----------
        symbol:
            Trading symbol.
        trade_date:
            The specific trading date.

        Returns
        -------
        pd.DataFrame
            Option chain sorted by expiry_date, strike, option_type.
        """
        glob_pattern = self._options_glob(symbol)
        con = self._get_duckdb_conn()

        query = f"""
            SELECT *
            FROM read_parquet('{glob_pattern}', hive_partitioning=true)
            WHERE date = '{trade_date.isoformat()}'
            ORDER BY expiry_date, strike, option_type
        """
        try:
            result = con.execute(query).fetchdf()
        except duckdb.IOException:
            logger.warning("No option chain found for %s on %s", symbol, trade_date)
            result = pd.DataFrame(columns=OPTION_QUOTE_SCHEMA.names)
        finally:
            con.close()

        return result

    def get_expiry_dates(
        self,
        symbol: str,
        from_date: date,
        to_date: date,
    ) -> list[date]:
        """Return distinct expiry dates within the given date range.

        Parameters
        ----------
        symbol:
            Trading symbol.
        from_date, to_date:
            Inclusive date range for the ``date`` column (i.e. trading dates
            in which these expiries were quoted).

        Returns
        -------
        list[date]
            Sorted list of unique expiry dates.
        """
        glob_pattern = self._options_glob(symbol)
        con = self._get_duckdb_conn()

        query = f"""
            SELECT DISTINCT expiry_date
            FROM read_parquet('{glob_pattern}', hive_partitioning=true)
            WHERE date >= '{from_date.isoformat()}'
              AND date <= '{to_date.isoformat()}'
            ORDER BY expiry_date
        """
        try:
            result = con.execute(query).fetchdf()
        except duckdb.IOException:
            logger.warning("No expiry data found for %s", symbol)
            return []
        finally:
            con.close()

        # Convert to Python date objects
        return [
            d.date() if hasattr(d, "date") else d
            for d in pd.to_datetime(result["expiry_date"]).tolist()
        ]

    def get_available_range(self, symbol: str) -> tuple[date, date] | None:
        """Return the earliest and latest trading date available for *symbol*.

        Returns
        -------
        tuple[date, date] | None
            ``(min_date, max_date)`` or *None* if no data exists.
        """
        glob_pattern = self._options_glob(symbol)
        con = self._get_duckdb_conn()

        query = f"""
            SELECT
                MIN(date) AS min_date,
                MAX(date) AS max_date
            FROM read_parquet('{glob_pattern}', hive_partitioning=true)
        """
        try:
            result = con.execute(query).fetchdf()
        except duckdb.IOException:
            logger.warning("No data found for %s", symbol)
            return None
        finally:
            con.close()

        if result.empty or result["min_date"].iloc[0] is None:
            return None

        min_date = pd.Timestamp(result["min_date"].iloc[0]).date()
        max_date = pd.Timestamp(result["max_date"].iloc[0]).date()
        return (min_date, max_date)

    def data_status(self, symbol: str) -> dict:
        """Return summary statistics about stored data for *symbol*.

        Returns
        -------
        dict
            Keys: ``symbol``, ``options_rows``, ``underlying_rows``,
            ``options_date_range``, ``underlying_date_range``,
            ``num_expiry_dates``, ``num_trading_days``.
        """
        symbol = symbol.upper()
        status: dict = {"symbol": symbol}

        # --- options ---
        opt_glob = self._options_glob(symbol)
        con = self._get_duckdb_conn()
        try:
            opt_result = con.execute(f"""
                SELECT
                    COUNT(*) AS row_count,
                    MIN(date) AS min_date,
                    MAX(date) AS max_date,
                    COUNT(DISTINCT expiry_date) AS num_expiries,
                    COUNT(DISTINCT date) AS num_trading_days
                FROM read_parquet('{opt_glob}', hive_partitioning=true)
            """).fetchdf()
            status["options_rows"] = int(opt_result["row_count"].iloc[0])
            min_d = opt_result["min_date"].iloc[0]
            max_d = opt_result["max_date"].iloc[0]
            if min_d is not None:
                status["options_date_range"] = (
                    pd.Timestamp(min_d).date(),
                    pd.Timestamp(max_d).date(),
                )
            else:
                status["options_date_range"] = None
            status["num_expiry_dates"] = int(opt_result["num_expiries"].iloc[0])
            status["num_trading_days"] = int(opt_result["num_trading_days"].iloc[0])
        except duckdb.IOException:
            status["options_rows"] = 0
            status["options_date_range"] = None
            status["num_expiry_dates"] = 0
            status["num_trading_days"] = 0
        finally:
            con.close()

        # --- underlying ---
        und_glob = self._underlying_glob(symbol)
        con = self._get_duckdb_conn()
        try:
            und_result = con.execute(f"""
                SELECT
                    COUNT(*) AS row_count,
                    MIN(date) AS min_date,
                    MAX(date) AS max_date
                FROM read_parquet('{und_glob}', hive_partitioning=true)
            """).fetchdf()
            status["underlying_rows"] = int(und_result["row_count"].iloc[0])
            min_d = und_result["min_date"].iloc[0]
            max_d = und_result["max_date"].iloc[0]
            if min_d is not None:
                status["underlying_date_range"] = (
                    pd.Timestamp(min_d).date(),
                    pd.Timestamp(max_d).date(),
                )
            else:
                status["underlying_date_range"] = None
        except duckdb.IOException:
            status["underlying_rows"] = 0
            status["underlying_date_range"] = None
        finally:
            con.close()

        return status
