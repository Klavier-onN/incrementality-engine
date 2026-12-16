"""Metric definitions, arm summaries and the sample-ratio-mismatch check."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .ingest import ARMS, CONTROL, OUTCOMES


@dataclass(frozen=True)
class ArmSummary:
    """Per-arm sufficient statistics for the three outcome metrics."""

    arm: str
    n: int
    visits: int
    conversions: int
    revenue_sum: float
    revenue_sumsq: float

    @property
    def visit_rate(self) -> float:
        return self.visits / self.n

    @property
    def conversion_rate(self) -> float:
        return self.conversions / self.n

    @property
    def revenue_mean(self) -> float:
        return self.revenue_sum / self.n

    @property
    def revenue_var(self) -> float:
        if self.n < 2:
            return float("nan")
        return (
            self.revenue_sumsq - self.n * self.revenue_mean**2
        ) / (self.n - 1)

    @property
    def revenue_sd(self) -> float:
        return float(np.sqrt(self.revenue_var))


def summarise_arm(df: pd.DataFrame, arm: str) -> ArmSummary:
    sub = df[df["segment"] == arm]
    if sub.empty:
        raise ValueError(f"No rows for arm {arm!r}")
    return ArmSummary(
        arm=arm,
        n=len(sub),
        visits=int(sub["visit"].sum()),
        conversions=int(sub["converted"].sum()),
        revenue_sum=float(sub["revenue"].sum()),
        revenue_sumsq=float((sub["revenue"] ** 2).sum()),
    )


def summarise_arms(df: pd.DataFrame, arms: tuple[str, ...] = ARMS) -> dict[str, ArmSummary]:
    return {arm: summarise_arm(df, arm) for arm in arms}


def srm_test(
    df: pd.DataFrame,
    arms: tuple[str, ...] = ARMS,
    expected: dict[str, float] | None = None,
) -> dict[str, float | list[int]]:
    """Sample ratio mismatch: chi-square goodness of fit against the design ratio.

    The Hillstrom design is an equal three-way split, so the default expectation is
    1/3 per arm. A p-value below 0.001 means the split did not come out as designed
    and every downstream estimate should be treated with suspicion.

    Returns observed counts, expected counts, the chi-square statistic, degrees of
    freedom and the p-value.
    """
    observed = [int((df["segment"] == arm).sum()) for arm in arms]
    total = sum(observed)
    n_arms = len(arms)

    if expected is None:
        probs = [1.0 / n_arms] * n_arms
    else:
        probs = [expected[a] for a in arms]

    exp_counts = [total * p for p in probs]
    chi2 = sum((o - e) ** 2 / e for o, e in zip(observed, exp_counts))
    dof = n_arms - 1
    p_value = float(stats.chi2.sf(chi2, dof))

    return {
        "arms": list(arms),
        "observed": observed,
        "expected": [float(e) for e in exp_counts],
        "total": total,
        "chi2": float(chi2),
        "dof": dof,
        "p_value": p_value,
    }


def arm_table(df: pd.DataFrame, arms: tuple[str, ...] = ARMS) -> pd.DataFrame:
    """A tidy per-arm rate table, the basis of every report table."""
    rows = []
    for arm in arms:
        s = summarise_arm(df, arm)
        rows.append(
            {
                "arm": arm,
                "n": s.n,
                "visits": int(df.loc[df["segment"] == arm, "visit"].sum()),
                "visit_rate_pct": 100 * s.visit_rate,
                "conversions": s.conversions,
                "conversion_rate_pct": 100 * s.conversion_rate,
                "revenue_total": s.revenue_sum,
                "revenue_per_customer": s.revenue_mean,
                "revenue_sd": s.revenue_sd,
            }
        )
    return pd.DataFrame(rows)


def segment_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per-level counts and rates for a segment column, across all arms."""
    rows = []
    for level, sub in df.groupby(by, observed=True):
        rows.append(
            {
                by: level,
                "n": len(sub),
                "share_pct": 100 * len(sub) / len(df),
                "visit_rate_pct": 100 * sub["visit"].mean(),
                "conversion_rate_pct": 100 * sub["converted"].mean(),
                "revenue_per_customer": sub["revenue"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def outcome_vector(df: pd.DataFrame, arm: str, metric: str) -> np.ndarray:
    """The raw per-customer outcome vector for one arm, used by the bootstrap."""
    if metric not in OUTCOMES:
        raise ValueError(f"metric must be one of {OUTCOMES}, got {metric!r}")
    col = {"visit": "visit", "conversion": "converted", "spend": "revenue"}[metric]
    return df.loc[df["segment"] == arm, col].to_numpy(dtype=float)


def metric_point_estimate(df: pd.DataFrame, arm: str, metric: str) -> float:
    s = summarise_arm(df, arm)
    if metric == "visit":
        return s.visit_rate
    if metric == "conversion":
        return s.conversion_rate
    if metric == "spend":
        return s.revenue_mean
    raise ValueError(f"Unknown metric {metric!r}")


def metric_label(metric: str) -> str:
    return {"visit": "Visit rate", "conversion": "Conversion rate", "spend": "Revenue / customer"}[
        metric
    ]


def metric_unit(metric: str) -> str:
    return {"visit": "pp", "conversion": "pp", "spend": "$"}[metric]


def scale_effect(value: float, metric: str) -> float:
    """Convert a raw effect onto its reporting scale (percentage points for rates)."""
    return value * 100 if metric in ("visit", "conversion") else value