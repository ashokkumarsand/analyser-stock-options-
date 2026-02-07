"""SQLite metadata store for NSE Options Backtesting.

Manages auxiliary metadata that does not fit naturally into Parquet files:

- **fetch_log** -- audit trail of every data-fetch attempt
- **expiry_calendar** -- weekly/monthly expiry dates per symbol
- **lot_sizes** -- historical lot-size changes per symbol

The database file is created automatically on first access.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from nse_optbt.config import get_config

logger = logging.getLogger(__name__)


class MetadataStore:
    """SQLite-backed metadata store.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  When *None* the value from
        ``config.data.metadata_db`` is used.
    """

    # ------------------------------------------------------------------
    # DDL
    # ------------------------------------------------------------------

    _CREATE_FETCH_LOG = """
        CREATE TABLE IF NOT EXISTS fetch_log (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            date         TEXT    NOT NULL,
            symbol       TEXT    NOT NULL,
            source       TEXT    NOT NULL,
            rows_fetched INTEGER NOT NULL DEFAULT 0,
            status       TEXT    NOT NULL,
            created_at   TEXT    NOT NULL DEFAULT (datetime('now'))
        );
    """

    _CREATE_EXPIRY_CALENDAR = """
        CREATE TABLE IF NOT EXISTS expiry_calendar (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol      TEXT NOT NULL,
            expiry_date TEXT NOT NULL,
            expiry_type TEXT NOT NULL,
            UNIQUE(symbol, expiry_date)
        );
    """

    _CREATE_LOT_SIZES = """
        CREATE TABLE IF NOT EXISTS lot_sizes (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol         TEXT    NOT NULL,
            effective_date TEXT    NOT NULL,
            lot_size       INTEGER NOT NULL,
            UNIQUE(symbol, effective_date)
        );
    """

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            cfg = get_config()
            db_path = cfg.data.metadata_db
        self._db_path = Path(db_path).resolve()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self._db_path),
            detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
        )
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        """Auto-create all required tables if they do not already exist."""
        cur = self._conn.cursor()
        cur.execute(self._CREATE_FETCH_LOG)
        cur.execute(self._CREATE_EXPIRY_CALENDAR)
        cur.execute(self._CREATE_LOT_SIZES)
        self._conn.commit()

    def close(self) -> None:
        """Close the underlying database connection."""
        self._conn.close()

    # ------------------------------------------------------------------
    # Fetch log
    # ------------------------------------------------------------------

    def log_fetch(
        self,
        trade_date: date,
        symbol: str,
        source: str,
        rows_fetched: int,
        status: str,
    ) -> None:
        """Record a data-fetch attempt.

        Parameters
        ----------
        trade_date:
            The trading date that was fetched.
        symbol:
            Trading symbol (e.g. ``"NIFTY"``).
        source:
            Data source identifier (e.g. ``"bhavcopy"``, ``"jugaad"``).
        rows_fetched:
            Number of rows successfully retrieved.
        status:
            One of ``"success"``, ``"failure"``, ``"partial"``.
        """
        self._conn.execute(
            """
            INSERT INTO fetch_log (date, symbol, source, rows_fetched, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                trade_date.isoformat(),
                symbol.upper(),
                source,
                rows_fetched,
                status,
                datetime.utcnow().isoformat(),
            ),
        )
        self._conn.commit()

    def get_fetch_log(
        self,
        symbol: str,
        from_date: date,
        to_date: date,
    ) -> list[dict]:
        """Return fetch-log entries for *symbol* within a date range.

        Parameters
        ----------
        symbol:
            Trading symbol.
        from_date, to_date:
            Inclusive date range.

        Returns
        -------
        list[dict]
            Each dict has keys: ``id``, ``date``, ``symbol``, ``source``,
            ``rows_fetched``, ``status``, ``created_at``.
        """
        cur = self._conn.execute(
            """
            SELECT id, date, symbol, source, rows_fetched, status, created_at
            FROM fetch_log
            WHERE symbol = ?
              AND date >= ?
              AND date <= ?
            ORDER BY date, created_at
            """,
            (symbol.upper(), from_date.isoformat(), to_date.isoformat()),
        )
        return [dict(row) for row in cur.fetchall()]

    def is_date_fetched(self, symbol: str, trade_date: date) -> bool:
        """Check whether *trade_date* was successfully fetched for *symbol*.

        A date is considered fetched if there is at least one ``fetch_log``
        entry with ``status = 'success'`` for that date/symbol combination.

        Parameters
        ----------
        symbol:
            Trading symbol.
        trade_date:
            The date to check.

        Returns
        -------
        bool
        """
        cur = self._conn.execute(
            """
            SELECT 1
            FROM fetch_log
            WHERE symbol = ?
              AND date = ?
              AND status = 'success'
            LIMIT 1
            """,
            (symbol.upper(), trade_date.isoformat()),
        )
        return cur.fetchone() is not None

    def get_unfetched_dates(
        self,
        symbol: str,
        from_date: date,
        to_date: date,
        trading_calendar: list[date],
    ) -> list[date]:
        """Return trading days that have not yet been successfully fetched.

        Parameters
        ----------
        symbol:
            Trading symbol.
        from_date, to_date:
            Inclusive date range (used only to scope *trading_calendar*).
        trading_calendar:
            Pre-computed list of trading days in the range.  Only dates in
            this list that are **not** in ``fetch_log`` with
            ``status='success'`` are returned.

        Returns
        -------
        list[date]
            Sorted list of dates still needing to be fetched.
        """
        cur = self._conn.execute(
            """
            SELECT DISTINCT date
            FROM fetch_log
            WHERE symbol = ?
              AND date >= ?
              AND date <= ?
              AND status = 'success'
            """,
            (symbol.upper(), from_date.isoformat(), to_date.isoformat()),
        )
        fetched = {row["date"] for row in cur.fetchall()}
        return sorted(
            d for d in trading_calendar
            if from_date <= d <= to_date and d.isoformat() not in fetched
        )

    # ------------------------------------------------------------------
    # Expiry calendar
    # ------------------------------------------------------------------

    def add_expiry(
        self,
        symbol: str,
        expiry_date: date,
        expiry_type: str,
    ) -> None:
        """Insert an expiry date into the calendar.

        If the entry already exists (same symbol + expiry_date) the call is
        silently ignored (``INSERT OR IGNORE``).

        Parameters
        ----------
        symbol:
            Trading symbol.
        expiry_date:
            The expiry date.
        expiry_type:
            ``"weekly"`` or ``"monthly"``.
        """
        self._conn.execute(
            """
            INSERT OR IGNORE INTO expiry_calendar (symbol, expiry_date, expiry_type)
            VALUES (?, ?, ?)
            """,
            (symbol.upper(), expiry_date.isoformat(), expiry_type.lower()),
        )
        self._conn.commit()

    def get_expiries(
        self,
        symbol: str,
        from_date: date,
        to_date: date,
    ) -> list[dict]:
        """Return expiry calendar entries for *symbol* in a date range.

        Parameters
        ----------
        symbol:
            Trading symbol.
        from_date, to_date:
            Inclusive range on ``expiry_date``.

        Returns
        -------
        list[dict]
            Each dict has keys: ``id``, ``symbol``, ``expiry_date``,
            ``expiry_type``.
        """
        cur = self._conn.execute(
            """
            SELECT id, symbol, expiry_date, expiry_type
            FROM expiry_calendar
            WHERE symbol = ?
              AND expiry_date >= ?
              AND expiry_date <= ?
            ORDER BY expiry_date
            """,
            (symbol.upper(), from_date.isoformat(), to_date.isoformat()),
        )
        return [dict(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Lot sizes
    # ------------------------------------------------------------------

    def load_lot_sizes_from_config(self) -> int:
        """Populate the ``lot_sizes`` table from ``config/lot_sizes.toml``.

        Existing rows are preserved (``INSERT OR IGNORE``).

        Returns
        -------
        int
            Number of new rows inserted.
        """
        cfg = get_config()
        inserted = 0
        for symbol, changes in cfg.lot_sizes.items():
            for entry in changes:
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO lot_sizes (symbol, effective_date, lot_size)
                    VALUES (?, ?, ?)
                    """,
                    (
                        symbol.upper(),
                        entry.effective_date.isoformat(),
                        entry.lot_size,
                    ),
                )
                inserted += cur.rowcount
        self._conn.commit()
        logger.info("Loaded %d new lot-size entries from config", inserted)
        return inserted

    def get_lot_size(self, symbol: str, as_of: date) -> Optional[int]:
        """Return the effective lot size for *symbol* on *as_of*.

        Picks the most recent ``lot_sizes`` entry whose
        ``effective_date <= as_of``.

        Parameters
        ----------
        symbol:
            Trading symbol.
        as_of:
            Reference date.

        Returns
        -------
        int | None
            The lot size, or *None* if no applicable entry exists.
        """
        cur = self._conn.execute(
            """
            SELECT lot_size
            FROM lot_sizes
            WHERE symbol = ?
              AND effective_date <= ?
            ORDER BY effective_date DESC
            LIMIT 1
            """,
            (symbol.upper(), as_of.isoformat()),
        )
        row = cur.fetchone()
        return int(row["lot_size"]) if row is not None else None
