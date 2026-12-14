PY ?= python
export PYTHONPATH = src

.PHONY: install download validate train explain figures test lint all

install:
	$(PY) -m pip install -e ".[dev,notebook]"
download:
	$(PY) -m cervical_cancer_ml.cli download
validate:
	$(PY) -m cervical_cancer_ml.cli validate
train:
	$(PY) -m cervical_cancer_ml.cli train --config configs/models.yaml
explain:
	$(PY) -m cervical_cancer_ml.cli explain --model stacking
figures:
	$(PY) -m cervical_cancer_ml.cli figures
test:
	$(PY) -m compileall -q src app.py
	$(PY) -m pytest -q
lint:
	$(PY) -m ruff check .
all: download validate train explain figures test
