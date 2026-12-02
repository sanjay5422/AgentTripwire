.PHONY: install test lint format run-demo run-evals report

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest --cov=tripwire.tools --cov-report=term-missing

lint:
	ruff check .
	ruff format --check .
	mypy src tests

format:
	ruff format .
	ruff check --fix .

run-demo:
	$(PYTHON) -m tripwire.demo

run-evals:
	@echo "Eval runner will be implemented in Phase 2."

report:
	@echo "Scoreboard report will be implemented in Phase 3."
