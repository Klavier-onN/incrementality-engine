.PHONY: help data test report uplift app lint clean export dist

PY ?= python3

help:
	@echo "make data     fetch the raw Hillstrom experiment data"
	@echo "make test     run the test suite"
	@echo "make report   build reports/report.html"
	@echo "make uplift   fit the uplift learners and print the Qini table (fixed seed)"
	@echo "make export   build reports/results.json (machine-readable numbers)"
	@echo "make dist     build dist/incrementality-engine-<version>.zip"
	@echo "make app      open the budget decision panel"
	@echo "make lint     ruff check"
	@echo "make clean    remove generated output"

data:
	$(PY) scripts/fetch_data.py

test:
	$(PY) -m pytest

report:
	$(PY) -m src.main --out reports/report.html

uplift:
	$(PY) -m src.uplift

export:
	$(PY) -m src.export

dist:
	$(PY) scripts/package.py

app:
	$(PY) -m streamlit run app/streamlit_app.py

lint:
	$(PY) -m ruff check src tests app

clean:
	rm -rf reports/*.html reports/*.json .pytest_cache .ruff_cache