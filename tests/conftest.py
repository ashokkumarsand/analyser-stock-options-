from __future__ import annotations
import pytest
import pandas as pd
import numpy as np
from datetime import date, timedelta
from pathlib import Path
import tempfile

@pytest.fixture
def sample_option_chain() -> pd.DataFrame:
    """Sample NIFTY option chain for one date with multiple strikes and expiries."""
    rows = []
    base_date = date(2024, 1, 15)
    expiry1 = date(2024, 1, 25)  # Weekly
    expiry2 = date(2024, 2, 29)  # Monthly
    spot = 21800.0

    for expiry in [expiry1, expiry2]:
        dte = (expiry - base_date).days
        for strike in range(21000, 22600, 50):
            for opt_type in ['CE', 'PE']:
                moneyness = (strike - spot) / spot
                if opt_type == 'CE':
                    intrinsic = max(spot - strike, 0)
                    premium = max(intrinsic, 50) + np.random.uniform(10, 100)
                else:
                    intrinsic = max(strike - spot, 0)
                    premium = max(intrinsic, 50) + np.random.uniform(10, 100)

                rows.append({
                    'date': base_date,
                    'symbol': 'NIFTY',
                    'expiry_date': expiry,
                    'strike': float(strike),
                    'option_type': opt_type,
                    'open': premium * 0.98,
                    'high': premium * 1.05,
                    'low': premium * 0.95,
                    'close': premium,
                    'settle_price': premium,
                    'volume': np.random.randint(1000, 100000),
                    'oi': np.random.randint(10000, 500000),
                    'contracts': np.random.randint(100, 10000),
                    'underlying_close': spot,
                })
    return pd.DataFrame(rows)

@pytest.fixture
def sample_multi_day_chain() -> pd.DataFrame:
    """Sample data spanning multiple days."""
    rows = []
    expiry = date(2024, 1, 25)
    spot_prices = {
        date(2024, 1, 15): 21800,
        date(2024, 1, 16): 21850,
        date(2024, 1, 17): 21750,
        date(2024, 1, 18): 21900,
        date(2024, 1, 19): 21820,
    }

    for d, spot in spot_prices.items():
        dte = (expiry - d).days
        for strike in range(21400, 22200, 100):
            for opt_type in ['CE', 'PE']:
                if opt_type == 'CE':
                    intrinsic = max(spot - strike, 0)
                else:
                    intrinsic = max(strike - spot, 0)
                premium = max(intrinsic + 80 * (dte/10)**0.5, 5)
                rows.append({
                    'date': d,
                    'symbol': 'NIFTY',
                    'expiry_date': expiry,
                    'strike': float(strike),
                    'option_type': opt_type,
                    'open': premium * 0.98,
                    'high': premium * 1.05,
                    'low': premium * 0.95,
                    'close': premium,
                    'settle_price': premium,
                    'volume': 50000,
                    'oi': 200000,
                    'contracts': 5000,
                    'underlying_close': float(spot),
                })
    return pd.DataFrame(rows)

@pytest.fixture
def tmp_data_dir(tmp_path):
    """Temporary data directory for tests."""
    (tmp_path / "raw").mkdir()
    (tmp_path / "parquet" / "options").mkdir(parents=True)
    (tmp_path / "parquet" / "underlying").mkdir(parents=True)
    return tmp_path

@pytest.fixture
def config_dir(tmp_path):
    """Temporary config directory."""
    cfg = tmp_path / "config"
    cfg.mkdir()
    # Write minimal config files
    (cfg / "default.toml").write_text('''
[data]
base_dir = "data"
[pricing]
risk_free_rate = 0.065
dividend_yield = 0.012
[backtest]
default_capital = 1000000
slippage_bps = 5
commission_per_lot = 20
''')
    return cfg
