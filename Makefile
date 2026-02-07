.PHONY: install dev test lint clean fetch enrich

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest tests/ -v --tb=short

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

format:
	ruff format src/ tests/

clean:
	rm -rf data/raw/*.csv data/raw/*.zip
	find . -type d -name __pycache__ -exec rm -rf {} +

fetch:
	nse-optbt data fetch --symbol NIFTY --months 6

enrich:
	nse-optbt data enrich --symbol NIFTY
