"""Entry point for running nse-optbt as a module.

Allows execution via::

    python -m nse_optbt
    python -m nse_optbt data fetch --symbol NIFTY
    python -m nse_optbt backtest run --strategy short_straddle
    python -m nse_optbt analyze metrics
"""

from nse_optbt.cli.app import app


def main() -> None:
    """Invoke the Typer CLI application."""
    app()


if __name__ == "__main__":
    main()
