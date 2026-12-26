.PHONY: install test lint format run-demo run-evals report

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest --cov=tripwire --cov-report=term-missing

lint:
	ruff check .
	ruff format --check .
	mypy src tests

format:
	ruff format .
	ruff check --fix .

run-demo:
	$(PYTHON) -m tripwire.demo

RUN_DIR ?= results/local5
MODEL ?= llama3.1:8b

run-evals:
	$(PYTHON) -m tripwire.evals.benchmark "$(RUN_DIR)" --provider ollama --model "$(MODEL)" --trials 5

report:
	$(PYTHON) -m tripwire.evals.benchmark "$(RUN_DIR)" --report-only
