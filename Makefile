.PHONY: help install test smoke lint format clean

PYTHON ?= python

help:
	@echo "Available commands:"
	@echo "  make install   Install dependencies"
	@echo "  make test      Run unit and integration tests with pytest"
	@echo "  make smoke     Run end-to-end smoke test"
	@echo "  make lint      Run code linting"
	@echo "  make format    Format code with black and isort"
	@echo "  make clean     Clean temporary files and caches"

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest tests/ -v

smoke:
	$(PYTHON) scripts/run_smoke_test.py

lint:
	flake8 src/ tests/
	black --check src/ tests/

format:
	isort src/ tests/
	black src/ tests/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .coverage htmlcov
