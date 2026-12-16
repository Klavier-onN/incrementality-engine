FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first so the layer caches across source edits.
COPY pyproject.toml README.md ./
RUN pip install --upgrade pip && pip install pandas numpy scipy duckdb

COPY src ./src
COPY sql ./sql
COPY scripts ./scripts

# Fetch and verify the data at build time so the image is runnable with no network.
RUN python scripts/fetch_data.py

RUN mkdir -p reports

CMD ["python", "-m", "src.main", "--out", "reports/report.html"]