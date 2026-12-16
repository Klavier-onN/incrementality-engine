"""Loading of the Hillstrom MineThatData e-mail experiment.

The source is Kevin Hillstrom's 2008 MineThatData challenge: 64,000 customers who
last purchased within twelve months, randomised into three arms (Mens e-mail,
Womens e-mail, no e-mail) with two-week outcomes.

Source: https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html

One parsing hazard matters here: ``history_segment`` values such as
``"7) $1,000 +"`` contain a comma, so the file must be read with a real CSV
parser. Reading it with a naive ``str.split(",")`` silently shifts every
following column, which turns ``segment`` into channel strings and truncates the
sample from 64,000 to 60,833 rows without any error being raised.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd

ARMS = ("Mens E-Mail", "Womens E-Mail", "No E-Mail")
CONTROL = "No E-Mail"
TREATMENTS = ("Mens E-Mail", "Womens E-Mail")

OUTCOMES = ("visit", "conversion", "spend")

HISTORY_SEGMENTS = (
    "1) $0 - $100",
    "2) $100 - $200",
    "3) $200 - $350",
    "4) $350 - $500",
    "5) $500 - $750",
    "6) $750 - $1,000",
    "7) $1,000 +",
)

CATEGORICAL = ("history_segment", "zip_code", "channel", "segment")

RENAME = {
    "history_segment": "history_segment",
    "zip_code": "zip_code",
    "segment": "segment",
}

DEFAULT_RAW = Path("data/raw/hillstrom.csv")
RAW_CANDIDATES = (DEFAULT_RAW, Path("data/raw/hillstrom.csv.gz"))


def resolve_raw(path: str | Path | None = None) -> Path:
    """Find the raw file, accepting either the plain CSV or the gzipped copy.

    The mirrors serve the same content with different extensions, so which one landed
    on disk is not something callers should have to care about.
    """
    if path is not None:
        candidate = Path(path)
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Raw data not found at {candidate}. Run `make data`.")

    for candidate in RAW_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Raw data not found in {[str(p) for p in RAW_CANDIDATES]}. Run `make data`."
    )


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Read the raw experiment CSV (plain or gzip) into a tidy frame.

    Returns 64,000 rows with lower-cased column names and no index noise.
    """
    path = resolve_raw(path)

    with _open_text(path) as fh:
        df = pd.read_csv(fh)

    df.columns = [c.strip().lower() for c in df.columns]

    expected = {
        "recency",
        "history_segment",
        "history",
        "mens",
        "womens",
        "zip_code",
        "newbie",
        "channel",
        "segment",
        "visit",
        "conversion",
        "spend",
    }
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Raw file is missing expected columns: {sorted(missing)}")

    for col in CATEGORICAL:
        df[col] = df[col].astype(str).str.strip()

    for col in ("recency", "history", "mens", "womens", "newbie", "visit", "conversion", "spend"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    unknown = set(df["segment"].unique()) - set(ARMS)
    if unknown:
        raise ValueError(f"Unexpected arms in segment column: {sorted(unknown)}")

    if len(df) != 64_000:
        raise ValueError(f"Expected 64,000 rows, parsed {len(df)}; check the CSV parse.")

    df["customer_id"] = [f"C{i:06d}" for i in range(len(df))]
    return df


def treatment_indicator(segment: pd.Series) -> pd.Series:
    """1 for any e-mail arm, 0 for control."""
    return (segment != CONTROL).astype(int)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the metric-definition rules documented in docs/01-metric-definitions.md.

    Rules:
      * spend is zero-inflated; a non-positive spend is treated as 0 revenue.
      * conversion must be consistent with spend > 0; where it is not, spend wins
        for revenue metrics and conversion is kept as reported (they genuinely
        differ for ~2% of converters who report a purchase with no value).
      * visit is a precondition of conversion; violations are flagged, not dropped.
    """
    out = df.copy()

    negative_spend = out["spend"] < 0
    out.loc[negative_spend, "spend"] = 0.0
    out["has_negative_spend_flag"] = negative_spend

    out["converted"] = out["conversion"].astype(int)
    out["visited"] = out["visit"].astype(int)
    out["revenue"] = out["spend"].astype(float)

    out["conversion_without_visit_flag"] = (out["converted"] == 1) & (out["visited"] == 0)
    out["conversion_without_spend_flag"] = (out["converted"] == 1) & (out["revenue"] <= 0)

    out["treated_any"] = treatment_indicator(out["segment"])
    out["treatment"] = (out["segment"] == "Mens E-Mail").astype(int)
    out["arm_index"] = out["segment"].map({a: i for i, a in enumerate(ARMS)})

    out["history"] = out["history"].astype(float)
    out["recency"] = out["recency"].astype(int)
    out["newbie"] = out["newbie"].astype(int)
    return out


def load(path: str | Path | None = None) -> pd.DataFrame:
    """Convenience: raw + clean."""
    return clean(load_raw(path))


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "rt", encoding="utf-8")