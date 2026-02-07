"""Data validation, cleaning, and deduplication for option quote DataFrames.

Every DataFrame flowing into the storage layer should pass through the
functions in this module to guarantee consistent, high-quality data.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Required columns for an option-quote DataFrame (matches OPTION_QUOTE_SCHEMA)
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS: list[str] = [
    "date",
    "symbol",
    "expiry_date",
    "strike",
    "option_type",
    "open",
    "high",
    "low",
    "close",
    "settle_price",
    "volume",
    "oi",
    "contracts",
    "underlying_close",
]

# Natural key used for deduplication / merge
DEDUP_KEY: list[str] = [
    "date",
    "symbol",
    "expiry_date",
    "strike",
    "option_type",
]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_option_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate and clean an option-quote DataFrame.

    Applies the following checks (in order):

    1. **Required columns** -- raise ``ValueError`` if any are missing.
    2. **Null critical fields** -- drop rows where ``strike``, ``expiry_date``,
       or ``option_type`` are null.
    3. **Valid option_type** -- keep only rows where ``option_type`` is
       ``"CE"`` or ``"PE"``.
    4. **Positive strike** -- drop rows with ``strike <= 0``.
    5. **Non-negative prices** -- drop rows where any price field
       (``open``, ``high``, ``low``, ``close``, ``settle_price``) is
       negative.
    6. **Exact duplicates** -- remove fully duplicated rows.

    Parameters
    ----------
    df:
        Raw option-quote DataFrame.

    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        ``(clean_df, warnings)`` where *warnings* is a list of human-readable
        messages describing the rows / issues that were removed.

    Raises
    ------
    ValueError
        If required columns are missing from *df*.
    """
    warnings: list[str] = []
    original_len = len(df)

    # 1. Required columns check
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df = df.copy()

    # 2. Null critical fields
    null_mask = df[["strike", "expiry_date", "option_type"]].isnull().any(axis=1)
    null_count = null_mask.sum()
    if null_count > 0:
        warnings.append(
            f"Dropped {null_count} rows with null strike/expiry_date/option_type"
        )
        df = df[~null_mask].reset_index(drop=True)

    # 3. Valid option_type
    valid_types = {"CE", "PE"}
    invalid_type_mask = ~df["option_type"].isin(valid_types)
    invalid_type_count = invalid_type_mask.sum()
    if invalid_type_count > 0:
        bad_types = df.loc[invalid_type_mask, "option_type"].unique().tolist()
        warnings.append(
            f"Dropped {invalid_type_count} rows with invalid option_type: {bad_types}"
        )
        df = df[~invalid_type_mask].reset_index(drop=True)

    # 4. Positive strike
    bad_strike_mask = df["strike"] <= 0
    bad_strike_count = bad_strike_mask.sum()
    if bad_strike_count > 0:
        warnings.append(f"Dropped {bad_strike_count} rows with strike <= 0")
        df = df[~bad_strike_mask].reset_index(drop=True)

    # 5. Non-negative prices
    price_cols = ["open", "high", "low", "close", "settle_price"]
    negative_mask = (df[price_cols] < 0).any(axis=1)
    negative_count = negative_mask.sum()
    if negative_count > 0:
        warnings.append(
            f"Dropped {negative_count} rows with negative price values"
        )
        df = df[~negative_mask].reset_index(drop=True)

    # 6. Exact duplicates
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    dup_count = before_dedup - len(df)
    if dup_count > 0:
        warnings.append(f"Dropped {dup_count} exact duplicate rows")

    total_dropped = original_len - len(df)
    if total_dropped > 0:
        logger.info(
            "Validation dropped %d of %d rows (%d warnings)",
            total_dropped,
            original_len,
            len(warnings),
        )
    return df, warnings


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate option quotes, keeping the last occurrence.

    Duplicates are identified by the natural key
    ``(date, symbol, expiry_date, strike, option_type)``.
    When multiple rows share the same key the **last** row (by DataFrame
    order) is retained -- this assumes newly fetched data is appended at the
    end and is more up-to-date.

    Parameters
    ----------
    df:
        Option-quote DataFrame.

    Returns
    -------
    pd.DataFrame
        De-duplicated DataFrame.
    """
    before = len(df)
    df = df.drop_duplicates(subset=DEDUP_KEY, keep="last").reset_index(drop=True)
    dropped = before - len(df)
    if dropped > 0:
        logger.info("Deduplicated: dropped %d rows (kept last)", dropped)
    return df


# ---------------------------------------------------------------------------
# Gap detection
# ---------------------------------------------------------------------------

def fill_gaps(
    df: pd.DataFrame,
    calendar: list[date],
) -> pd.DataFrame:
    """Mark missing trading days in the DataFrame.

    For each trading day present in *calendar* but absent in *df* (per unique
    ``symbol``), a sentinel row is inserted with the ``date`` set and all
    other numeric columns set to ``NaN``.  This makes it easy to spot gaps
    without interpolating values.

    Parameters
    ----------
    df:
        Option-quote DataFrame that already contains a ``date`` column.
    calendar:
        Ordered list of trading days that should be present.

    Returns
    -------
    pd.DataFrame
        Original rows plus gap-marker rows, sorted by date.
    """
    if df.empty:
        return df

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date

    calendar_set = set(calendar)
    present_dates = set(df["date"].unique())
    missing_dates = sorted(calendar_set - present_dates)

    if not missing_dates:
        return df

    symbols = df["symbol"].unique().tolist()
    gap_rows: list[dict] = []
    for d in missing_dates:
        for sym in symbols:
            gap_rows.append({"date": d, "symbol": sym, "_gap": True})

    gap_df = pd.DataFrame(gap_rows)

    # Reindex so the gap DataFrame has the same columns (fill missing with NaN)
    for col in df.columns:
        if col not in gap_df.columns:
            gap_df[col] = None

    if "_gap" not in df.columns:
        df["_gap"] = False

    result = pd.concat([df, gap_df], ignore_index=True)
    result = result.sort_values("date").reset_index(drop=True)

    logger.info(
        "fill_gaps: added %d gap-marker rows for %d missing dates",
        len(gap_rows),
        len(missing_dates),
    )
    return result


# ---------------------------------------------------------------------------
# Merge / upsert
# ---------------------------------------------------------------------------

def merge_with_existing(
    new_df: pd.DataFrame,
    existing_df: pd.DataFrame,
) -> pd.DataFrame:
    """Upsert *new_df* into *existing_df*.

    Rows from *new_df* replace rows in *existing_df* that share the same
    natural key ``(date, symbol, expiry_date, strike, option_type)``.
    Rows in *existing_df* that are **not** matched are preserved.

    Parameters
    ----------
    new_df:
        Newly fetched option-quote data.
    existing_df:
        Previously stored option-quote data.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame, sorted by the natural key columns.
    """
    if existing_df.empty:
        return new_df.copy()
    if new_df.empty:
        return existing_df.copy()

    # Tag new rows for the merge indicator
    merged = existing_df.merge(
        new_df[DEDUP_KEY].drop_duplicates(),
        on=DEDUP_KEY,
        how="left",
        indicator=True,
    )
    keep_mask = merged["_merge"] == "left_only"
    kept_existing = existing_df.loc[keep_mask.values].reset_index(drop=True)

    result = pd.concat([kept_existing, new_df], ignore_index=True)
    result = result.sort_values(DEDUP_KEY).reset_index(drop=True)

    logger.info(
        "merge_with_existing: %d existing + %d new -> %d merged rows",
        len(existing_df),
        len(new_df),
        len(result),
    )
    return result
