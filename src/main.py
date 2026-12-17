"""End-to-end entry point: data -> analysis -> report.

Run with `python -m src.main` or `make report`.
"""

from __future__ import annotations

import argparse
import sys

from . import ingest, warehouse
from .analysis import run
from .power import Economics
from .report import render


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the experiment analysis report.")
    parser.add_argument("--data", default="data/raw/hillstrom.csv", help="raw CSV path")
    parser.add_argument("--out", default="reports/report.html", help="output HTML path")
    parser.add_argument("--coupon-cost", type=float, default=20.0)
    parser.add_argument("--margin", type=float, default=60.0)
    parser.add_argument("--boot", type=int, default=1000)
    args = parser.parse_args(argv)

    raw = ingest.load(args.data)

    # The SQL layer is built and exercised so that a broken metric definition fails
    # the build, not just the Python path.
    con = warehouse.connect(raw)
    arm_check = warehouse.arm_metrics(con)
    srm_check = warehouse.srm_chi_square(con)

    analysis = run(
        raw,
        economics=Economics(margin_per_conversion=args.margin, contact_cost=args.coupon_cost),
        n_boot=args.boot,
        with_uplift=True,
    )

    # Cross-check SQL against the pandas path; a silent divergence here would mean the
    # documented definition and the computed one disagree.
    for _, row in arm_check.iterrows():
        arm_name = row["arm"]
        match = analysis.arms[analysis.arms["arm"] == arm_name].iloc[0]
        if int(row["n"]) != int(match["n"]):
            raise SystemExit(f"SQL/pandas disagree on n for {arm_name}")
        # 1e-4pp: DuckDB and pandas agree on the definition but differ in the last
        # float rounding of the ratio (observed 9e-6pp); a definitional mistake like a
        # wrong denominator moves this number by whole points, not by 1e-5.
        delta = abs(row["conversion_rate_pct"] - match["conversion_rate_pct"])
        if delta > 1e-4:
            raise SystemExit(f"SQL/pandas disagree on conversion rate for {arm_name}: {delta}")

    analysis.srm["chi2_sql"] = srm_check["chi2"]

    out = render(analysis, args.out)

    h = analysis.headline
    srm_p = analysis.srm["p_value"]
    print(f"rows              {len(raw):,}")
    print(f"SRM p             {srm_p:.4f}")
    print(
        "conv uplift (Mens vs control)  "
        f"{h['conv_uplift_pp']:+.3f}pp [{h['conv_lo_pp']:+.3f}, {h['conv_hi_pp']:+.3f}]"
    )
    print(
        "revenue per customer           "
        f"{h['revenue_uplift']:+.3f} [{h['revenue_lo']:+.3f}, {h['revenue_hi']:+.3f}]"
    )
    print(f"break-even uplift              {h['breakeven_pp']:.2f}pp")
    print(f"report                         {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())