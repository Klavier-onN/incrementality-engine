"""Run the analysis and write reports/results.json.

The JSON is what the app and the docs quote, so the numbers in prose and the numbers
in the report cannot drift apart: both read this file or the same Analysis object.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import ingest
from .analysis import run
from .power import Economics

OUT_JSON = Path("reports/results.json")
OUT_REPORT = Path("reports/report.html")


def to_jsonable(a) -> dict:
    return {
        "meta": {
            "source": "Hillstrom MineThatData e-mail experiment (2008)",
            "rows": 64000,
            "arms": ["Mens E-Mail", "Womens E-Mail", "No E-Mail"],
            "seed": 20260922,
        },
        "srm": {
            "observed": a.srm["observed"],
            "expected": a.srm["expected"],
            "chi2": a.srm["chi2"],
            "dof": a.srm["dof"],
            "p_value": a.srm["p_value"],
            "passed": a.srm["p_value"] > 0.001,
        },
        "arms": a.arms.round(6).to_dict(orient="records"),
        "effects": [
            {
                "arm": e.arm,
                "reference": e.reference,
                "metric": e.metric,
                "estimate": e.estimate,
                "se": e.se,
                "p_value": e.p_value,
                "wald": [e.wald_lo, e.wald_hi],
                "wilson": None
                if e.wilson_lo is None
                else [e.wilson_lo, e.wilson_hi],
                "bootstrap": [e.boot_lo, e.boot_hi],
                "method": e.method,
            }
            for e in a.effects
        ],
        "multiplicity": a.multiplicity,
        "mde": a.mde,
        "targeting": a.targeting,
        "variance": a.variance,
        "robustness": a.robustness,
        "uplift": None
        if a.uplift is None
        else {
            "outcome": a.uplift.outcome,
            "n_train": a.uplift.n_train,
            "n_holdout": a.uplift.n_holdout,
            "n_treated_train": a.uplift.n_treated_train,
            "n_treated_holdout": a.uplift.n_treated_holdout,
            "propensity": a.uplift.propensity,
            "outcome_rate": a.uplift.outcome_rate,
            "n_folds": a.uplift.n_folds,
            "metrics": a.uplift.metrics,
            "overfit": a.uplift.overfit,
        },
        "economics": {
            "contact_cost": a.economics.contact_cost,
            "margin_per_conversion": a.economics.margin_per_conversion,
            "breakeven_uplift": a.economics.breakeven_uplift,
        },
        "headline": {
            k: (v if isinstance(v, (int, float, str, bool)) else str(v))
            for k, v in a.headline.items()
        },
        "wald_failures": {
            "cells_checked": len(a.worst_cells),
            "negative_lower_bounds": sum(1 for w in a.worst_cells if w["wald"][0] < 0),
            "zero_width_cells": a.zero_width_cells,
            "examples": [
                {
                    "arm": w["arm"],
                    "segment": w["segment"],
                    "zone": w["zone"],
                    "n": w["n"],
                    "events": w["events"],
                    "wald": list(w["wald"]),
                    "wilson": list(w["wilson"]),
                }
                for w in a.worst_cells[:10]
            ],
        },
    }


def main() -> int:
    df = ingest.load()
    econ = Economics()
    analysis = run(df, economics=econ, n_boot=1000, with_uplift=True)

    from .report import render

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(to_jsonable(analysis), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {OUT_JSON}")

    report_path = render(analysis, OUT_REPORT)
    print(f"wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())