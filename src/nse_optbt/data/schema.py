"""PyArrow schema definitions for Parquet storage.

Each schema mirrors the corresponding Pydantic model from
``nse_optbt.data.models`` and defines the exact column types used when
writing and reading Parquet files.
"""

from __future__ import annotations

import pyarrow as pa

# ---------------------------------------------------------------------------
# Option quote schema (base)
# ---------------------------------------------------------------------------

OPTION_QUOTE_SCHEMA = pa.schema([
    pa.field("date", pa.date32()),
    pa.field("symbol", pa.string()),
    pa.field("expiry_date", pa.date32()),
    pa.field("strike", pa.float64()),
    pa.field("option_type", pa.string()),      # "CE" or "PE"
    pa.field("open", pa.float64()),
    pa.field("high", pa.float64()),
    pa.field("low", pa.float64()),
    pa.field("close", pa.float64()),
    pa.field("settle_price", pa.float64()),
    pa.field("volume", pa.int64()),
    pa.field("oi", pa.int64()),                # open interest
    pa.field("contracts", pa.int64()),
    pa.field("underlying_close", pa.float64()),
])

# ---------------------------------------------------------------------------
# Enriched option quote schema (base + Greeks)
# ---------------------------------------------------------------------------

ENRICHED_OPTION_SCHEMA = pa.schema([
    # -- carry over every field from the base schema --
    pa.field("date", pa.date32()),
    pa.field("symbol", pa.string()),
    pa.field("expiry_date", pa.date32()),
    pa.field("strike", pa.float64()),
    pa.field("option_type", pa.string()),
    pa.field("open", pa.float64()),
    pa.field("high", pa.float64()),
    pa.field("low", pa.float64()),
    pa.field("close", pa.float64()),
    pa.field("settle_price", pa.float64()),
    pa.field("volume", pa.int64()),
    pa.field("oi", pa.int64()),
    pa.field("contracts", pa.int64()),
    pa.field("underlying_close", pa.float64()),
    # -- Greeks columns --
    pa.field("iv", pa.float64()),
    pa.field("delta", pa.float64()),
    pa.field("gamma", pa.float64()),
    pa.field("theta", pa.float64()),
    pa.field("vega", pa.float64()),
    pa.field("rho", pa.float64()),
])

# ---------------------------------------------------------------------------
# Underlying (spot / index) OHLCV schema
# ---------------------------------------------------------------------------

UNDERLYING_SCHEMA = pa.schema([
    pa.field("date", pa.date32()),
    pa.field("symbol", pa.string()),
    pa.field("open", pa.float64()),
    pa.field("high", pa.float64()),
    pa.field("low", pa.float64()),
    pa.field("close", pa.float64()),
    pa.field("volume", pa.int64()),
])
