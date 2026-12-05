PY ?= .venv/bin/python

.PHONY: test leakage audit run

test:
	$(PY) -m pytest

leakage:
	$(PY) -m pytest -m leakage

audit:
	$(PY) -m bank_sota.cli audit

run:
	$(PY) -m bank_sota.cli run
