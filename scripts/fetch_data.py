#!/usr/bin/env python3
"""Fetch the Hillstrom MineThatData experiment data.

The upstream host (minethatdata.com) is served over plain HTTP and its TLS setup
fails from some clients, so this script tries several sources in order, verifies the
result parses to 64,000 rows, and only then writes it to data/raw/hillstrom.csv.

The bundled fallback is the scikit-uplift mirror, which is byte-identical in content
and is gzipped.
"""

from __future__ import annotations

import gzip
import io
import sys
import urllib.request
from pathlib import Path

SOURCES = [
    # (label, url, is_gzip)
    (
        "scikit-uplift mirror (gzip)",
        "https://github.com/maks-sh/scikit-uplift-data/releases/download/hillstrom-v1/hillstorm_no_indices.csv.gz",
        True,
    ),
    (
        "W-Tran mirror (raw csv)",
        "https://raw.githubusercontent.com/W-Tran/uplift-modelling/master/data/hillstrom/"
        "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
        False,
    ),
    (
        "MineThatData origin (raw csv, http)",
        "http://www.minethatdata.com/"
        "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
        False,
    ),
]

DEST = Path("data/raw/hillstrom.csv")
EXPECTED_ROWS = 64_000


def _download(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "incrementality-engine/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def _validate(text: str) -> int:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("empty file")
    header = lines[0].lower()
    for col in ("recency", "segment", "visit", "conversion", "spend"):
        if col not in header:
            raise ValueError(f"missing column {col} in header: {lines[0][:120]}")
    return len(lines) - 1


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)

    for label, url, is_gzip in SOURCES:
        try:
            print(f"trying {label} ...", flush=True)
            blob = _download(url)
            text = gzip.decompress(blob).decode("utf-8") if is_gzip else blob.decode("utf-8")
            rows = _validate(text)
            if rows != EXPECTED_ROWS:
                raise ValueError(f"expected {EXPECTED_ROWS} rows, parsed {rows}")
        except Exception as exc:  # noqa: BLE001 - any failure means try the next source
            print(f"  failed: {exc}", flush=True)
            continue

        DEST.write_text(text, encoding="utf-8")
        print(f"wrote {DEST} ({rows:,} rows) from {label}")
        return 0

    print("all sources failed; refusing to write a partial file", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())