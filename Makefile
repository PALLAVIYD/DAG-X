.PHONY: smoke full tables figures test

PYTHON ?= python

test:
	$(PYTHON) -m pytest tests/ -v --tb=short

smoke:
	$(PYTHON) -m experiments.run_all --config experiments/configs/smoke.json
	$(PYTHON) -m experiments.make_tables
	$(PYTHON) -m experiments.make_figures

full:
	$(PYTHON) -m experiments.run_all --config experiments/configs/full.json
	$(PYTHON) -m experiments.make_tables
	$(PYTHON) -m experiments.make_figures

tables:
	$(PYTHON) -m experiments.make_tables

figures:
	$(PYTHON) -m experiments.make_figures
