PYTHON ?= python

.PHONY: test test-dataset test-analysis validate

test: test-dataset test-analysis

test-dataset:
	cd dataset && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest -q

test-analysis:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. $(PYTHON) -m pytest -q tests

validate:
	cd dataset && PYTHONPATH=src $(PYTHON) scripts/validate_release.py
	cd dataset && $(PYTHON) -m mypy src/dataset_pipeline
	cd dataset && sha256sum -c data/checksums.sha256
	$(PYTHON) -m ruff check dataset/src dataset/scripts dataset/tests dataset/tools analysis experiments tests
	$(MAKE) test
