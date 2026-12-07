.PHONY: install dev lint format typecheck test app check data eval manifest

install:
	python -m pip install -r requirements.txt
	python -m pip install -e . --no-deps

dev:
	python -m pip install -e ".[app,dev]"

lint:
	ruff check src tests eval app
	ruff format --check src tests eval app

format:
	ruff format src tests eval app
	ruff check --fix src tests eval app

typecheck:
	mypy

test:
	python -m pytest -m "not pretrained"

app:
	streamlit run app/streamlit_app.py

check: lint typecheck test

CONFIG ?= configs/resnet50.yaml

data:
	python eval/download_cifar10.py

eval:
	python eval/run_explanations.py --config $(CONFIG)

manifest:
	python eval/build_failure_manifest.py
