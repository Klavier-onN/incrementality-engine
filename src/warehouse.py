"""Build the duckdb warehouse from SQL and expose it to the report.

The SQL in sql/ is the documented, auditable definition of every metric. Pandas is
used for the statistics, but the metric layer itself lives in SQL so a reviewer can
check definitions without reading Python.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

SQL_DIR = Path("sql")
SQL_ORDER = (
    "01_stg_experiment.sql",
    "02_fct_experiment.sql",
    "03_metrics.sql",
)


def connect(df: pd.DataFrame, sql_dir: Path = SQL_DIR) -> duckdb.DuckDBPyConnection:
    """Register the cleaned experiment as ``raw_experiment`` and build the views.

    The raw table name in SQL is ``raw_experiment``; the frame passed in is the
    cleaned frame, so the staging view re-applies the typed casts and flags on top of
    already-clean data. That is intentional: the SQL layer must be correct on its own,
    because it is the layer a reviewer reads.
    """
    con = duckdb.connect(database=":memory:")
    con.register("raw_experiment", df)

    for name in SQL_ORDER:
        path = sql_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Missing SQL file: {path}")
        con.execute(path.read_text(encoding="utf-8"))

    return con


def query(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).df()


def arm_metrics(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return query(con, "SELECT * FROM metrics_arm ORDER BY arm")


def srm_metrics(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return query(con, "SELECT * FROM metrics_srm ORDER BY arm")


def segment_metrics(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return query(con, "SELECT * FROM metrics_segment ORDER BY history_segment, arm")


def srm_chi_square(con: duckdb.DuckDBPyConnection) -> dict[str, float]:
    row = query(
        con,
        """
        SELECT
            SUM(chi2_component) AS chi2,
            COUNT(*) - 1        AS dof
        FROM metrics_srm
        """,
    ).iloc[0]
    return {"chi2": float(row["chi2"]), "dof": int(row["dof"])}