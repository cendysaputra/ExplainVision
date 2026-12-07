.PHONY: install dev lint format typecheck test app check

install:
	python -m pip install -r requirements.txt
	python -m pip install -e . --no-deps

dev:
	python -m pip install -e ".[app,dev]"

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff format src tests
	ruff check --fix src tests

typecheck:
	mypy

test:
	python -m pytest -m "not pretrained"

app:
	streamlit run app/streamlit_app.py

check: lint typecheck test
