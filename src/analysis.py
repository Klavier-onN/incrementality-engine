"""The experiment analysis: what the report is built from.

Produces one result object holding every number and chart the report needs, so the
report template stays free of statistics and the numbers are computed exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import charts
from .cuped import (
    AdjustedEffect,
    as_rows,
    robustness_table,
    summary_line,
    variance_summary,
)
from .inference import Effect, compare, multiplicity_table
from .inference import wilson_proportion as wilson_interval
from .ingest import ARMS, CONTROL, HISTORY_SEGMENTS
from .metrics import (
    arm_table,
    metric_unit,
    segment_table,
    srm_test,
    summarise_arm,
)
from .power import Economics, assess, mde_means, mde_proportion

PAIRS = (
    ("Mens E-Mail", CONTROL),
    ("Womens E-Mail", CONTROL),
    ("Mens E-Mail", "Womens E-Mail"),
)

METRICS = ("visit", "conversion", "spend")


@dataclass
class Analysis:
    arms: pd.DataFrame
    srm: dict
    effects: list[Effect]
    multiplicity: list[dict]
    mde: list[dict]
    segments: pd.DataFrame
    targeting: list[dict]
    economics: Economics
    assessment: dict
    worst_cells: list[dict]
    zero_width_cells: int
    variance: list[dict] = field(default_factory=list)
    robustness: list[dict] = field(default_factory=list)
    uplift: object | None = None
    charts: dict[str, str] = field(default_factory=dict)
    headline: dict = field(default_factory=dict)


def _effect_rows(effects: list[Effect], metric: str) -> list[dict]:
    rows = []
    for eff in effects:
        if eff.metric != metric:
            continue
        unit = metric_unit(metric)
        scale = (lambda v: v * 100) if unit == "pp" else (lambda v: v)
        arm_short = eff.arm.split(" ")[0]
        ref_short = eff.reference.split(" ")[0]
        wilson = None
        if eff.wilson_lo is not None and eff.wilson_hi is not None:
            wilson = [scale(eff.wilson_lo), scale(eff.wilson_hi)]
        rows.append(
            {
                "label": f"{arm_short} vs {ref_short}",
                "estimate": scale(eff.estimate),
                "wald": [scale(eff.wald_lo), scale(eff.wald_hi)],
                "wilson": wilson,
                "boot": [scale(eff.boot_lo), scale(eff.boot_hi)],
            }
        )
    return rows


def find_wald_failures(df: pd.DataFrame, min_cell: int = 40) -> tuple[list[dict], int]:
    """Locate cells where the Wald interval misbehaves.

    Two failure modes are counted:
      * a negative lower bound on a quantity that cannot be negative (Wald on a rare
        event), which is the well-known pathology;
      * a zero-width interval at zero events, which claims certainty where there is
        none. Wilson still reports a non-degenerate upper bound.
    """
    failures: list[dict] = []
    zero_width = 0

    for arm in ARMS:
        for hseg in HISTORY_SEGMENTS:
            for zone in ("Rural", "Surburban", "Urban"):
                sub = df[
                    (df["segment"] == arm) & (df["history_segment"] == hseg) & (df["zip_code"] == zone)
                ]
                n = len(sub)
                if n < min_cell:
                    continue
                k = int(sub["converted"].sum())
                p = k / n
                se = np.sqrt(p * (1 - p) / n)
                lo, hi = p - 1.959963985 * se, p + 1.959963985 * se

                if k == 0:
                    zero_width += 1
                    w_lo, w_hi = wilson_interval(0, n)
                    failures.append(
                        {
                            "arm": arm,
                            "segment": hseg,
                            "zone": zone,
                            "n": n,
                            "events": k,
                            "wald": (0.0, 0.0),
                            "wilson": (w_lo * 100, w_hi * 100),
                            "wald_width_pp": 0.0,
                            "note": "Wald collapses to a zero-width interval at zero events",
                        }
                    )
                elif lo < 0:
                    w_lo, w_hi = wilson_interval(k, n)
                    failures.append(
                        {
                            "arm": arm,
                            "segment": hseg,
                            "zone": zone,
                            "n": n,
                            "events": k,
                            "wald": (lo * 100, hi * 100),
                            "wilson": (w_lo * 100, w_hi * 100),
                            "wald_width_pp": (hi - lo) * 100,
                            "note": "Wald lower bound is negative, impossible for a rate",
                        }
                    )

    failures.sort(key=lambda f: f["n"])
    return failures, zero_width


def build_targeting(df: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    """Rank history segments by incremental revenue per customer, Mens vs control.

    This is the coarse, non-model version of targeting: it uses a single observed
    segment split, is honest about its uncertainty, and shows the shape of the value
    curve before any model is trained. It deliberately comes *before* the uplift
    models so the report can say what a model has to beat.
    """
    rows = []
    for hseg in HISTORY_SEGMENTS:
        sub = df[df["history_segment"] == hseg]
        treated = sub[sub["segment"] == "Mens E-Mail"]
        control = sub[sub["segment"] == CONTROL]
        if treated.empty or control.empty:
            continue

        n_t, n_c = len(treated), len(control)
        m_t = treated["revenue"].mean()
        m_c = control["revenue"].mean()
        v_t = treated["revenue"].var(ddof=1)
        v_c = control["revenue"].var(ddof=1)
        # A zero-variance side happens when a cell has no orders and one row of it;
        # treating var as 0 keeps the interval finite instead of returning NaN.
        v_t = 0.0 if pd.isna(v_t) else float(v_t)
        v_c = 0.0 if pd.isna(v_c) else float(v_c)
        se = float(np.sqrt(v_t / n_t + v_c / n_c))
        uplift = float(m_t - m_c)

        rows.append(
            {
                "segment": hseg,
                "n_treated": n_t,
                "n_control": n_c,
                "revenue_treated": m_t,
                "revenue_control": m_c,
                "uplift": uplift,
                "lo": uplift - 1.959963985 * se,
                "hi": uplift + 1.959963985 * se,
                "share": (n_t + n_c) / len(df),
            }
        )

    table = pd.DataFrame(rows).sort_values("uplift", ascending=False).reset_index(drop=True)

    curve = []
    cum_n = 0
    cum_rev = 0
    cum_lo = 0
    for _, r in table.iterrows():
        n = round(r["share"] * 64000)
        cum_n += n
        cum_rev += r["uplift"] * n
        cum_lo += r["lo"] * n
        curve.append(
            {
                "segment": r["segment"],
                "uplift": float(r["uplift"]),
                "share_pct": 100 * float(r["share"]),
                "cum_n": cum_n,
                "cum_rev": cum_rev,
                "cum_lo": cum_lo,
                "cum_pct": 100 * cum_n / 64000,
            }
        )
    return curve, table


def _primary_effect(effects: list[Effect], metric: str) -> AdjustedEffect:
    """The unadjusted Mens-vs-control effect, adapted for the robustness comparison."""
    eff = next(
        e
        for e in effects
        if e.arm == "Mens E-Mail" and e.reference == CONTROL and e.metric == metric
    )
    return AdjustedEffect(
        metric=metric,
        arm=eff.arm,
        reference=eff.reference,
        estimate=eff.estimate,
        se=eff.se,
        lo=eff.wald_lo,
        hi=eff.wald_hi,
        p_value=eff.p_value,
        method="raw",
    )


def run(
    df: pd.DataFrame,
    economics: Economics | None = None,
    n_boot: int = 1000,
    n_folds: int = 5,
    with_uplift: bool = False,
) -> Analysis:
    economics = economics or Economics()
    arms = arm_table(df)

    # ---- SRM ----
    srm = srm_test(df)

    # ---- effects with three intervals ----
    effects: list[Effect] = []
    for arm, ref in PAIRS:
        for metric in METRICS:
            effects.append(compare(df, arm, ref, metric=metric, n_boot=n_boot))

    multi = multiplicity_table(effects)

    # ---- MDE per contrast ----
    mde_rows = []
    for arm, ref in PAIRS:
        a = summarise_arm(df, arm)
        b = summarise_arm(df, ref)
        mde_rows.append(
            {
                "contrast": f"{arm} vs {ref}",
                "mde_visit_pp": 100
                * mde_proportion(a.visit_rate, b.visit_rate, a.n, b.n),
                "mde_conversion_pp": 100
                * mde_proportion(a.conversion_rate, b.conversion_rate, a.n, b.n),
                "mde_revenue": mde_means(a.revenue_sd, b.revenue_sd, a.n, b.n),
            }
        )

    # ---- segment structure ----
    segments = segment_table(df, "history_segment")

    # ---- targeting curve ----
    targeting, target_table = build_targeting(df)

    # ---- Wald pathologies ----
    worst, zero_width = find_wald_failures(df)

    # ---- CUPED: variance reduction, and robustness of the headline ----
    variance_raw = variance_summary(df, n_folds=n_folds)

    # The robustness table judges each variant against the unadjusted estimate, i.e. the
    # number the report already published, so "does the conclusion hold" means "does it
    # still match what we said before".
    primary_conv = _primary_effect(effects, "conversion")
    primary_spend = _primary_effect(effects, "spend")
    robustness = robustness_table(
        df, primary_conv, primary_spend, n_folds=n_folds
    )

    # ---- the headline decision ----
    mens_conv = next(
        e for e in effects if e.arm == "Mens E-Mail" and e.reference == CONTROL and e.metric == "conversion"
    )
    mens_rev = next(
        e for e in effects if e.arm == "Mens E-Mail" and e.reference == CONTROL and e.metric == "spend"
    )
    mde_conv = mde_rows[0]["mde_conversion_pp"]

    assessment = assess(mens_conv.estimate, mde_conv / 100, economics)

    headline = {
        "conv_uplift_pp": 100 * mens_conv.estimate,
        "conv_lo_pp": 100 * mens_conv.wald_lo,
        "conv_hi_pp": 100 * mens_conv.wald_hi,
        "conv_boot_lo_pp": 100 * mens_conv.boot_lo,
        "conv_boot_hi_pp": 100 * mens_conv.boot_hi,
        "revenue_uplift": mens_rev.estimate,
        "revenue_lo": mens_rev.wald_lo,
        "revenue_hi": mens_rev.wald_hi,
        "revenue_all_customers": mens_rev.estimate * 64000,
        "revenue_all_lo": mens_rev.wald_lo * 64000,
        "revenue_all_hi": mens_rev.wald_hi * 64000,
        "breakeven_pp": 100 * economics.breakeven_uplift,
        "mde_conversion_pp": mde_conv,
        "net_per_customer_if_coupon": economics.margin_per_conversion * mens_conv.estimate
        - economics.contact_cost,
        "assessment": assessment,
        "cost_per_incremental_conversion": (
            economics.contact_cost / mens_conv.estimate if mens_conv.estimate > 0 else float("inf")
        ),
    }

    # The robustness result must be visible in the headline: if some variant disagrees,
    # the report has to say so rather than present a tidy single number.
    conv_var = summary_line(as_rows(variance_raw), "conversion")
    headline["cuped_variance_reduction_pct"] = conv_var["variance_reduction_pct"]
    headline["cuped_mde_reduction_pct"] = conv_var["mde_reduction_pct"]
    headline["cuped_mde_adj_pp"] = conv_var["mde_adj"]
    headline["in_sample_optimism_pp"] = conv_var["optimism_pp"]
    headline["robust_variants"] = sum(1 for r in robustness if r.agrees_with_primary)
    headline["robust_total"] = len(robustness)
    headline["all_variants_agree"] = headline["robust_variants"] == headline["robust_total"]

    analysis = Analysis(
        arms=arms,
        srm=srm,
        effects=effects,
        multiplicity=multi,
        mde=mde_rows,
        segments=segments,
        targeting=targeting,
        economics=economics,
        assessment=assessment,
        worst_cells=worst,
        zero_width_cells=zero_width,
        variance=as_rows(variance_raw),
        robustness=[
            {
                "variant": r.variant,
                "detail": r.detail,
                "conv_est": r.conversion.estimate,
                "conv_lo": r.conversion.lo,
                "conv_hi": r.conversion.hi,
                "spend_est": r.spend.estimate,
                "spend_lo": r.spend.lo,
                "spend_hi": r.spend.hi,
                "agrees": r.agrees_with_primary,
            }
            for r in robustness
        ],
        headline=headline,
    )
    if with_uplift:
        # Fitted on request only: the uplift learners are the slow part of the
        # report and the tests that only check the interval maths do not need them.
        from .uplift import fit_uplift

        analysis.uplift = fit_uplift(df)

    analysis.charts = _build_charts(analysis, df, target_table, robustness)
    return analysis


def _build_charts(
    a: Analysis,
    df: pd.DataFrame,
    target_table: pd.DataFrame,
    robustness: list,
) -> dict[str, str]:
    out: dict[str, str] = {}

    # 1. arm rates -- plot visit and conversion on separate panels because their scales
    # differ by an order of magnitude; a shared axis would bury conversion.
    chart = charts.Chart(
        title="Visit rate by arm (all customers assigned, ITT)",
        y_label="Visit rate (%)",
        width=720,
        height=300,
        pad_left=56,
        pad_right=150,
    )
    pts = [(i, row["visit_rate_pct"]) for i, row in a.arms.iterrows()]
    chart.series.append(
        charts.Series("Visit rate", pts, color=charts.PALETTE["control"], width=2.6)
    )
    chart.x_min, chart.x_max = -0.3, 2.3
    chart.y_min = 0
    chart.annotations = [
        {
            "x": i,
            "y": row["visit_rate_pct"],
            "text": f"{row.visit_rate_pct:.2f}%",
            "color": charts.PALETTE["text"],
        }
        for i, row in a.arms.iterrows()
    ]
    out["arm_visit"] = chart.render()

    chart = charts.Chart(
        title="Conversion rate by arm (all customers assigned, ITT)",
        y_label="Conversion rate (%)",
        width=720,
        height=300,
        pad_left=56,
        pad_right=150,
    )
    pts = [(i, row["conversion_rate_pct"]) for i, row in a.arms.iterrows()]
    chart.series.append(
        charts.Series("Conversion rate", pts, color=charts.PALETTE["mens"], width=2.6)
    )
    chart.x_min, chart.x_max = -0.3, 2.3
    chart.y_min = 0
    chart.annotations = [
        {
            "x": i,
            "y": row["conversion_rate_pct"],
            "text": f"{row.conversion_rate_pct:.2f}%",
            "color": charts.PALETTE["text"],
        }
        for i, row in a.arms.iterrows()
    ]
    out["arm_conversion"] = chart.render()

    # 2. interval comparison per metric
    metric_names = {"conversion": "Conversion", "visit": "Visit", "spend": "Revenue"}
    for metric, unit in (("conversion", "pp"), ("visit", "pp"), ("spend", "$")):
        rows = _effect_rows(a.effects, metric)
        ref = [{"y": 0.0, "label": "no effect", "color": charts.PALETTE["bad"]}]
        pretty = metric_names[metric]
        out[f"intervals_{metric}"] = charts.interval_chart(
            rows,
            title=f"{pretty} effect, 95% intervals by method ({unit})",
            x_label=f"Effect ({unit})",
            ref_lines=ref,
        )

    # 3. MDE vs break-even
    chart = charts.Chart(
        title="What the experiment could detect vs what would pay for itself",
        y_label="Conversion uplift (pp)",
        width=720,
        height=320,
    )
    mde_pts = [(i, m["mde_conversion_pp"]) for i, m in enumerate(a.mde)]
    chart.series.append(
        charts.Series("MDE (80% power)", mde_pts, color=charts.PALETTE["control"], width=2.4)
    )
    obs_pts = []
    for i, m in enumerate(a.mde):
        contrast = m["contrast"]
        candidates = [
            e
            for e in a.effects
            if e.metric == "conversion" and f"{e.arm} vs {e.reference}" == contrast
        ]
        eff = candidates[0]
        obs_pts.append((i, 100 * abs(eff.estimate)))
    chart.series.append(
        charts.Series("Observed |effect|", obs_pts, color=charts.PALETTE["womens"], width=2.4)
    )
    breakeven_pp = 100 * a.economics.breakeven_uplift
    chart.ref_lines = [
        {
            "y": breakeven_pp,
            "label": f"break-even {breakeven_pp:.1f}pp",
            "color": charts.PALETTE["bad"],
        }
    ]
    chart.x_min, chart.x_max = -0.3, 2.3
    chart.y_min = 0
    out["mde"] = chart.render()

    # 4. targeting curve
    chart = charts.Chart(
        title="Incremental revenue if the campaign goes to the best segments first",
        x_label="Customers contacted out of 64,000",
        y_label="Cumulative incremental revenue ($)",
        width=720,
        height=360,
        pad_right=140,
    )
    pts = [(0, 0.0)] + [(c["cum_n"], c["cum_rev"]) for c in a.targeting]
    lo_pts = [(0, 0.0)] + [(c["cum_n"], c["cum_lo"]) for c in a.targeting]
    chart.series.append(
        charts.Series("Mens e-mail, ranked by segment", pts, color=charts.PALETTE["mens"], width=2.6)
    )
    chart.series.append(
        charts.Series("95% lower bound", lo_pts, color=charts.PALETTE["control"], dashed=True, width=1.8)
    )
    out["targeting"] = chart.render()

    # 5. segment uplift with intervals
    rows = []
    for _, r in target_table.iterrows():
        rows.append(
            {
                "label": r["segment"],
                "estimate": r["uplift"],
                "wald": [r["lo"], r["hi"]],
                "boot": None,
                "wilson": None,
            }
        )
    out["segment_uplift"] = charts.interval_chart(
        rows,
        title="Revenue uplift per customer by past spend (Mens vs control), 95% CI",
        x_label="Revenue per customer ($)",
        ref_lines=[{"y": 0.0, "label": "no effect", "color": charts.PALETTE["bad"]}],
    )

    # 6. variance reduction: raw versus CUPED, for the metric that drives the decision
    cuped_row = next(
        (r for r in robustness if r.variant.startswith("CUPED") and "全协变量" in r.variant),
        None,
    )
    if cuped_row is not None:
        scale = 100.0
        raw_conv = a.headline["conv_uplift_pp"]
        rows = [
            {
                "label": "未调整",
                "estimate": raw_conv,
                "wald": [a.headline["conv_lo_pp"], a.headline["conv_hi_pp"]],
                "wilson": None,
                "boot": None,
            },
            {
                "label": "CUPED 调整后",
                "estimate": scale * cuped_row.conversion.estimate,
                "wald": [scale * cuped_row.conversion.lo, scale * cuped_row.conversion.hi],
                "wilson": None,
                "boot": None,
            },
        ]
        out["cuped_conversion"] = charts.interval_chart(
            rows,
            title="Conversion effect before and after CUPED, 95% CI",
            x_label="Effect (pp)",
            ref_lines=[{"y": 0.0, "label": "no effect", "color": charts.PALETTE["bad"]}],
            methods=[
                ("wald", charts.PALETTE["control"], "CUPED"),
            ],
            width=760,
        )

    if a.uplift is not None:
        from .uplift import uplift_chart

        out["uplift"] = uplift_chart(a.uplift, a.economics)

    return out