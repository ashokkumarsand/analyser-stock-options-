"""CLI sub-package for NSE Options Backtesting.

Provides the Typer-based command-line interface with sub-commands
for data management, backtesting, and analysis.
"""

from .app import app

__all__ = ["app"]
