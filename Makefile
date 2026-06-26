.PHONY: install dev test lint format toy clean

install:
	python -m pip install -e .

dev:
	python -m pip install -e .[dev]

test:
	pytest

lint:
	ruff check src tests scripts

format:
	ruff format src tests scripts

toy:
	qsvc train --config configs/toy.yaml

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
