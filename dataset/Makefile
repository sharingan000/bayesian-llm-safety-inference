PYTHON ?= python
PYTHONPATH := src:.

.PHONY: build validate test package

build:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/build_dataset.py

validate: build
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/validate_release.py --write-manifest
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest -q
	$(PYTHON) -m ruff check src scripts schemas tests tools
	$(PYTHON) -m mypy src/dataset_pipeline
	sha256sum -c data/checksums.sha256

test:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest -q

package: validate
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/build_huggingface_package.py
