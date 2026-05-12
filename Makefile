# POSIX Makefile. Windows users without `make`: see make.ps1.
PYTHON ?= python
VENV   ?= .venv
BIN     = $(VENV)/bin

ifeq ($(OS),Windows_NT)
  BIN = $(VENV)/Scripts
endif

.PHONY: setup test lint format run clean

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt

test:
	$(BIN)/pytest -q

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff format .
	$(BIN)/ruff check --fix .

run:
	$(BIN)/streamlit run app.py

clean:
	rm -rf .pytest_cache .ruff_cache
