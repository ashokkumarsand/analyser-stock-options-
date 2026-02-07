"""TOML configuration loader for NSE Options Backtesting.

Loads configuration from three TOML files:
  - config/default.toml   -- data paths, fetch settings, pricing, backtest, display
  - config/symbols.toml   -- per-symbol metadata (strike interval, expiry, etc.)
  - config/lot_sizes.toml -- historical lot-size changes per symbol

Provides a singleton-like ``get_config()`` accessor and typed Pydantic models.
"""

from __future__ import annotations

import os
import tomllib
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Pydantic configuration models
# ---------------------------------------------------------------------------

class DataFetchConfig(BaseModel):
    """Settings that control how raw data is fetched."""

    primary_source: str = "bhavcopy"
    fallback_source: str = "jugaad"
    rate_limit_seconds: float = 1.5
    max_retries: int = 3
    retry_delay_seconds: float = 5


class DataConfig(BaseModel):
    """Paths and fetch settings for the data layer."""

    base_dir: str = "data"
    raw_dir: str = "data/raw"
    parquet_dir: str = "data/parquet"
    metadata_db: str = "data/metadata.db"
    fetch: DataFetchConfig = Field(default_factory=DataFetchConfig)


class PricingConfig(BaseModel):
    """Parameters for option-pricing calculations."""

    risk_free_rate: float = 0.065
    dividend_yield: float = 0.012
    iv_solver_max_iter: int = 100
    iv_solver_tolerance: float = 1e-6


class BacktestConfig(BaseModel):
    """Default backtest assumptions."""

    default_capital: int = 1_000_000
    slippage_model: str = "fixed_bps"
    slippage_bps: int = 5
    commission_per_lot: float = 20


class DisplayConfig(BaseModel):
    """Display / formatting preferences."""

    currency: str = "INR"
    date_format: str = "%Y-%m-%d"
    decimal_places: int = 2


class SymbolConfig(BaseModel):
    """Metadata for a single tradable symbol."""

    name: str
    exchange: str = "NSE"
    instrument_type: str = "OPTIDX"
    underlying_symbol: str
    strike_interval: int
    option_style: str = "european"
    settlement: str = "cash"
    weekly_expiry: bool = True


class LotSizeChange(BaseModel):
    """A single lot-size change record."""

    effective_date: date
    lot_size: int


class AppConfig(BaseModel):
    """Top-level application configuration assembled from all TOML files."""

    data: DataConfig = Field(default_factory=DataConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    display: DisplayConfig = Field(default_factory=DisplayConfig)

    symbols: dict[str, SymbolConfig] = Field(default_factory=dict)
    lot_sizes: dict[str, list[LotSizeChange]] = Field(default_factory=dict)

    # --- convenience helpers ------------------------------------------------

    def get_symbol(self, symbol: str) -> SymbolConfig:
        """Return the ``SymbolConfig`` for *symbol* or raise ``KeyError``."""
        key = symbol.upper()
        if key not in self.symbols:
            raise KeyError(f"Unknown symbol: {symbol!r}")
        return self.symbols[key]

    def resolve_lot_size(self, symbol: str, as_of: date) -> int:
        """Return the lot size for *symbol* effective on *as_of*.

        The lot-size list is assumed to be sorted by ``effective_date`` in
        ascending order (guaranteed by ``_load_lot_sizes``).  We pick the
        last entry whose ``effective_date <= as_of``.

        Raises ``ValueError`` if no applicable entry exists.
        """
        key = symbol.upper()
        changes = self.lot_sizes.get(key, [])
        result: int | None = None
        for entry in changes:
            if entry.effective_date <= as_of:
                result = entry.lot_size
            else:
                break
        if result is None:
            raise ValueError(
                f"No lot-size entry for {symbol!r} on or before {as_of}"
            )
        return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_config_dir() -> Path:
    """Return the configuration directory.

    Checks the ``NSE_OPTBT_CONFIG_DIR`` environment variable first; falls
    back to ``<project_root>/config``.
    """
    env = os.environ.get("NSE_OPTBT_CONFIG_DIR")
    if env:
        return Path(env).resolve()
    # Walk up from this file: src/nse_optbt/config.py -> project root
    return Path(__file__).resolve().parent.parent.parent / "config"


def _read_toml(path: Path) -> dict[str, Any]:
    """Read and parse a TOML file, returning the raw dict."""
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def _load_default(config_dir: Path) -> dict[str, Any]:
    """Load ``default.toml`` and return the raw dict."""
    return _read_toml(config_dir / "default.toml")


def _load_symbols(config_dir: Path) -> dict[str, SymbolConfig]:
    """Load ``symbols.toml`` into a mapping of symbol key -> SymbolConfig."""
    raw = _read_toml(config_dir / "symbols.toml")
    return {key.upper(): SymbolConfig(**value) for key, value in raw.items()}


def _load_lot_sizes(config_dir: Path) -> dict[str, list[LotSizeChange]]:
    """Load ``lot_sizes.toml`` into a mapping of symbol -> sorted list."""
    raw = _read_toml(config_dir / "lot_sizes.toml")
    result: dict[str, list[LotSizeChange]] = {}
    for symbol, data in raw.items():
        changes_raw = data.get("changes", [])
        changes = [LotSizeChange(**entry) for entry in changes_raw]
        changes.sort(key=lambda c: c.effective_date)
        result[symbol.upper()] = changes
    return result


def _build_config(config_dir: Path | None = None) -> AppConfig:
    """Assemble an ``AppConfig`` from all TOML files in *config_dir*."""
    if config_dir is None:
        config_dir = _resolve_config_dir()

    defaults = _load_default(config_dir)
    symbols = _load_symbols(config_dir)
    lot_sizes = _load_lot_sizes(config_dir)

    return AppConfig(
        data=DataConfig(**{
            **{k: v for k, v in defaults.get("data", {}).items() if k != "fetch"},
            "fetch": DataFetchConfig(**defaults.get("data", {}).get("fetch", {})),
        }),
        pricing=PricingConfig(**defaults.get("pricing", {})),
        backtest=BacktestConfig(**defaults.get("backtest", {})),
        display=DisplayConfig(**defaults.get("display", {})),
        symbols=symbols,
        lot_sizes=lot_sizes,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_config(config_dir: str | Path | None = None) -> AppConfig:
    """Return the application configuration (singleton).

    On the first call the configuration is loaded from disk and cached.
    Subsequent calls return the same ``AppConfig`` instance.

    Parameters
    ----------
    config_dir:
        Optional explicit path to the directory containing the TOML files.
        When *None* the ``NSE_OPTBT_CONFIG_DIR`` environment variable is
        checked, falling back to ``<project_root>/config``.
    """
    resolved: Path | None = Path(config_dir) if config_dir is not None else None
    return _build_config(resolved)


def reload_config(config_dir: str | Path | None = None) -> AppConfig:
    """Clear the cached config and reload from disk.

    Useful in tests or after editing TOML files at runtime.
    """
    get_config.cache_clear()
    return get_config(config_dir)
