.PHONY: help data test report app lint clean export

PY ?= python3

help:
	@echo "make data     fetch the raw Hillstrom experiment data"
	@echo "make test     run the test suite"
	@echo "make report   build reports/report.html"
	@echo "make export   build reports/results.json (machine-readable numbers)"
	@echo "make app      open the budget decision panel"
	@echo "make lint     ruff check"
	@echo "make clean    remove generated output"

data:
	$(PY) scripts/fetch_data.py

test:
	$(PY) -m pytest

report:
	$(PY) -m src.main --out reports/report.html

export:
	$(PY) -m src.export

app:
	$(PY) -m streamlit run app/streamlit_app.py

lint:
	$(PY) -m ruff check src tests app

clean:
	rm -rf reports/*.html reports/*.json .pytest_cache .ruff_cache