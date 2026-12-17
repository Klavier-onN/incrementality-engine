"""CUPED variance reduction and the robustness of the headline conclusion.

CUPED (Controlled-experiment Using Pre-Experiment Data) removes the part of the outcome
that is predictable from pre-treatment covariates. If a customer's past revenue predicts
their next-two-week revenue, then most of the between-customer variation is noise the
experiment never needed to pay for. Removing it narrows the interval without changing
the estimand: this is still an intention-to-treat effect on the randomised arms.

    Y_adj = Y - theta * (Z - mean(Z)),      Z = the covariate index

The decision-relevant outputs are:

  * how much within-arm variance the adjustment removed, and
  * how much the minimum detectable effect shrank as a result.

Two honesty constraints run through this module:

1. **Cross-fitting is mandatory.** Fitting the outcome model and scoring the same rows
   produces an optimistic variance reduction. ``in_sample_cuped`` exists only to show the
   size of that optimism in the report; nothing downstream uses it.

2. **CUPED breaks the binary structure of a rate.** Zero/one outcomes become continuous
   residuals, so the Wilson/Newcombe interval no longer applies and the adjusted estimate
   relies on the normal approximation. That is acceptable at this sample size and is
   stated wherever an adjusted number appears.

Robustness: the headline is re-estimated under independent perturbations -- post-
stratification, winsorised revenue, and two alternative covariate sets -- and each variant
is compared against the primary estimate on the two things that actually drive a decision:
does the sign hold, and does the 95% interval still exclude zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .ingest import CONTROL
from .power import mde_means, mde_proportion

Z_95 = float(stats.norm.ppf(0.975))
SEED = 20260922

NUMERIC_COVARIATES = ("history", "recency", "mens", "womens", "newbie")

# Three covariate sets, from richest to sparest. The spare ones exist to answer
# "would a simpler adjustment have given the same answer?".
COVARIATE_SETS = {
    "full": {
        "numeric": NUMERIC_COVARIATES,
        "categorical": ("history_segment", "zip_code", "channel"),
        "label": "历史消费段 + 城乡 + 渠道 + 数值",
    },
    "numeric_only": {
        "numeric": NUMERIC_COVARIATES,
        "categorical": (),
        "label": "仅数值协变量",
    },
    "history_only": {
        "numeric": ("history",),
        "categorical": (),
        "label": "仅历史消费金额",
    },
}

DEFAULT_SET = "full"


# --------------------------------------------------------------------------- design
def build_design(df: pd.DataFrame, covariate_set: str = DEFAULT_SET) -> tuple[np.ndarray, list[str]]:
    """Intercept + numeric covariates + one-hot categorical covariates.

    Categorical levels are expanded with the first level dropped, so the matrix has no
    exact collinearity with the intercept. ``lstsq`` handles any residual rank deficiency
    anyway, but keeping the rank full means the coefficients are interpretable.
    """
    if covariate_set not in COVARIATE_SETS:
        raise ValueError(f"Unknown covariate set {covariate_set!r}")

    spec = COVARIATE_SETS[covariate_set]
    blocks: list[np.ndarray] = [np.ones((len(df), 1))]
    names: list[str] = ["intercept"]

    for col in spec["numeric"]:
        blocks.append(df[col].to_numpy(dtype=float).reshape(-1, 1))
        names.append(col)

    for col in spec["categorical"]:
        dummies = pd.get_dummies(df[col], prefix=col, drop_first=True, dtype=float)
        if dummies.shape[1] > 0:
            blocks.append(dummies.to_numpy())
            names.extend(dummies.columns.tolist())

    return np.column_stack(blocks), names


def metric_values(df: pd.DataFrame, metric: str) -> np.ndarray:
    col = {"visit": "visit", "conversion": "converted", "spend": "revenue"}[metric]
    return df[col].to_numpy(dtype=float)


# ------------------------------------------------------------------- cuped core
@dataclass
class CupedResult:
    metric: str
    covariate_set: str
    y_raw: np.ndarray
    y_adj: np.ndarray
    theta_draws: list[float]
    var_raw: float
    var_adj: float
    variance_reduction_pct: float
    mde_raw: float
    mde_adj: float
    mde_reduction_pct: float
    fold_sizes: list[int] = field(default_factory=list)


def _within_arm_variance(y: np.ndarray, groups: np.ndarray) -> float:
    """Pooled within-group variance: the quantity that drives the SE of a difference."""
    dev = 0.0
    dof = 0
    for g in np.unique(groups):
        vals = y[groups == g]
        if len(vals) < 2:
            continue
        dev += float(((vals - vals.mean()) ** 2).sum())
        dof += len(vals) - 1
    return dev / dof if dof > 0 else float("nan")


def _theta(y: np.ndarray, z: np.ndarray) -> float:
    """Optimal CUPED coefficient: the regression slope of y on the covariate index.

    Note on this dataset: when z is fitted by OLS on the same rows, the normal
    equations give cov(y, z) = var(z), so theta is exactly 1 and the adjustment
    reduces to residualisation; its variance reduction then equals the R^2 of the
    index. That is why the reported reductions here (0.04% - 2.6%) are small:
    the pre-experiment covariates barely predict the two-week outcome. It is not a
    bug and it is reported as a finding.
    """
    vz = float(np.var(z))
    if vz <= 0:
        return 0.0
    return float(np.cov(y, z, ddof=1)[0, 1] / vz)


def cross_fitted_cuped(
    df: pd.DataFrame,
    metric: str,
    covariate_set: str = DEFAULT_SET,
    n_folds: int = 5,
    seed: int = SEED,
) -> CupedResult:
    """CUPED where the outcome model is always fitted on rows it does not score.

    Folds are assigned at random with a fixed seed. For each fold, the outcome model and
    the CUPED coefficient are estimated on the other folds only, then applied to the held
    out fold. Every adjusted value is therefore out of sample with respect to its own
    coefficient, which is what stops the variance reduction from being self-fulfilling.

    Covariates are centred once on the whole sample. Centring does not touch the
    outcome, so it creates no leakage; it only makes the adjusted mean equal the raw mean.
    """
    X, _names = build_design(df, covariate_set)
    y = metric_values(df, metric)
    groups = df["segment"].to_numpy()

    rng = np.random.default_rng(seed)
    fold_id = rng.permutation(np.arange(len(df)) % n_folds)

    z = np.zeros(len(df))
    fold_theta = np.zeros(n_folds)
    sizes: list[int] = []

    for k in range(n_folds):
        train = fold_id != k
        test = fold_id == k
        sizes.append(int(test.sum()))

        coef, *_ = np.linalg.lstsq(X[train], y[train], rcond=None)
        z_train = X[train] @ coef
        z[test] = X[test] @ coef

        # Each fold is adjusted with the coefficient estimated without it.
        fold_theta[k] = _theta(y[train], z_train)

    thetas = fold_theta.tolist()

    # Centre on the pooled mean so the adjusted mean equals the raw mean.
    z_centred = z - z.mean()
    y_adj = y - fold_theta[fold_id] * z_centred

    var_raw = _within_arm_variance(y, groups)
    var_adj = _within_arm_variance(y_adj, groups)

    mde_raw = _mde_for(metric, y, groups, df)
    mde_adj = _mde_for(metric, y_adj, groups, df)

    return CupedResult(
        metric=metric,
        covariate_set=covariate_set,
        y_raw=y,
        y_adj=y_adj,
        theta_draws=thetas,
        var_raw=var_raw,
        var_adj=var_adj,
        variance_reduction_pct=100 * (1 - var_adj / var_raw) if var_raw > 0 else float("nan"),
        mde_raw=mde_raw,
        mde_adj=mde_adj,
        mde_reduction_pct=100 * (1 - mde_adj / mde_raw) if mde_raw > 0 else float("nan"),
        fold_sizes=sizes,
    )


def in_sample_cuped(
    df: pd.DataFrame,
    metric: str,
    covariate_set: str = DEFAULT_SET,
) -> CupedResult:
    """The same adjustment fitted and scored on the same rows.

    This is the leakage diagnostic. It exists so the report can show how much more
    variance reduction is claimed when cross-fitting is skipped; no reported effect
    uses it.
    """
    X, _names = build_design(df, covariate_set)
    y = metric_values(df, metric)
    groups = df["segment"].to_numpy()

    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    z = X @ coef
    theta = _theta(y, z)
    y_adj = y - theta * (z - z.mean())

    var_raw = _within_arm_variance(y, groups)
    var_adj = _within_arm_variance(y_adj, groups)
    mde_raw = _mde_for(metric, y, groups, df)
    mde_adj = _mde_for(metric, y_adj, groups, df)

    return CupedResult(
        metric=metric,
        covariate_set=covariate_set,
        y_raw=y,
        y_adj=y_adj,
        theta_draws=[theta],
        var_raw=var_raw,
        var_adj=var_adj,
        variance_reduction_pct=100 * (1 - var_adj / var_raw) if var_raw > 0 else float("nan"),
        mde_raw=mde_raw,
        mde_adj=mde_adj,
        mde_reduction_pct=100 * (1 - mde_adj / mde_raw) if mde_raw > 0 else float("nan"),
        fold_sizes=[len(df)],
    )


def _mde_for(metric: str, y: np.ndarray, groups: np.ndarray, df: pd.DataFrame) -> float:
    """MDE for the Mens-vs-control contrast from a given outcome vector."""
    treated = y[groups == "Mens E-Mail"]
    control = y[groups == CONTROL]
    if metric == "spend":
        return mde_means(
            float(np.std(treated, ddof=1)),
            float(np.std(control, ddof=1)),
            len(treated),
            len(control),
        )
    return mde_proportion(
        float(treated.mean()), float(control.mean()), len(treated), len(control)
    )


# ------------------------------------------------------------- adjusted effects
@dataclass
class AdjustedEffect:
    metric: str
    arm: str
    reference: str
    estimate: float
    se: float
    lo: float
    hi: float
    p_value: float
    method: str

    @property
    def excludes_zero(self) -> bool:
        return (self.lo > 0) or (self.hi < 0)

    @property
    def positive(self) -> bool:
        return self.estimate > 0


def effect_from_values(
    y: np.ndarray,
    groups: np.ndarray,
    arm: str,
    reference: str = CONTROL,
    method: str = "welch",
) -> AdjustedEffect:
    """Welch difference in means with a normal-approximation interval.

    Used for adjusted outcomes (which are no longer binary) and for winsorised revenue.
    """
    a = y[groups == arm]
    b = y[groups == reference]
    if len(a) < 2 or len(b) < 2:
        raise ValueError(f"Not enough rows to compare {arm!r} and {reference!r}")

    est = float(a.mean() - b.mean())
    var_a = float(a.var(ddof=1)) if len(a) > 1 else 0.0
    var_b = float(b.var(ddof=1)) if len(b) > 1 else 0.0
    se = float(np.sqrt(var_a / len(a) + var_b / len(b)))
    if se == 0:
        return AdjustedEffect(
            metric="", arm=arm, reference=reference, estimate=est, se=0.0,
            lo=est, hi=est, p_value=float("nan"), method=method,
        )

    z = est / se
    p = float(2 * (1 - stats.norm.cdf(abs(z))))
    return AdjustedEffect(
        metric="",
        arm=arm,
        reference=reference,
        estimate=est,
        se=se,
        lo=est - Z_95 * se,
        hi=est + Z_95 * se,
        p_value=p,
        method=method,
    )


# ------------------------------------------------------------------- robustness
def winsorise(y: np.ndarray, upper: float = 0.95) -> np.ndarray:
    """Cap the upper tail **of the positive values only**.

    This dataset is 99.1% zeros: the 99th percentile of raw revenue is 0, so the obvious
    "clip to the 1st/99th percentile" rule maps every observation to zero and silently
    destroys the signal (the effect comes out as exactly 0 with a zero standard error).
    Capping only the non-zero values is the transform that actually targets the long tail
    this variant is meant to test.

    The lower end needs no clipping: revenue is already floored at 0 by the metric rules.
    """
    if not 0 < upper < 1:
        raise ValueError("upper must be strictly between 0 and 1")

    positive = y[y > 0]
    if positive.size == 0:
        return y.copy()

    cap = float(np.quantile(positive, upper))
    return np.where(y > 0, np.minimum(y, cap), y)


def stratified_effect(
    df: pd.DataFrame,
    metric: str,
    strata: str = "history_segment",
    arm: str = "Mens E-Mail",
    reference: str = CONTROL,
) -> AdjustedEffect:
    """Post-stratified estimate: a weighted average of within-stratum differences.

    Weights are the stratum shares in the pooled sample, which makes this the effect
    standardised to the experiment's own covariate mix. If randomisation did its job the
    result should be close to the unadjusted estimate; a large divergence would indicate
    either imbalance or genuine effect heterogeneity across strata.
    """
    y = metric_values(df, metric)
    groups = df["segment"].to_numpy()
    levels = df[strata].to_numpy()

    est = 0.0
    var = 0.0

    stratum_effects: list[tuple[float, AdjustedEffect]] = []
    for level in pd.unique(levels):
        mask = levels == level
        sub = effect_from_values(y[mask], groups[mask], arm, reference, method="stratified")
        stratum_effects.append((float(mask.sum()), sub))

    total_n = float(sum(n for n, _ in stratum_effects))
    for n, sub in stratum_effects:
        w = n / total_n
        est += w * sub.estimate
        var += (w**2) * (sub.se**2)

    se = float(np.sqrt(var))
    z = est / se if se > 0 else float("nan")
    p = float(2 * (1 - stats.norm.cdf(abs(z)))) if se > 0 else float("nan")
    return AdjustedEffect(
        metric=metric,
        arm=arm,
        reference=reference,
        estimate=float(est),
        se=se,
        lo=float(est - Z_95 * se),
        hi=float(est + Z_95 * se),
        p_value=p,
        method="stratified",
    )


@dataclass
class RobustnessRow:
    variant: str
    detail: str
    conversion: AdjustedEffect
    spend: AdjustedEffect
    agrees_with_primary: bool


def robustness_table(
    df: pd.DataFrame,
    primary_conversion: AdjustedEffect,
    primary_spend: AdjustedEffect,
    arm: str = "Mens E-Mail",
    reference: str = CONTROL,
    n_folds: int = 5,
    seed: int = SEED,
) -> list[RobustnessRow]:
    """Re-estimate the headline under independent perturbations.

    "Agrees" means the sign holds *and* the 95% interval still excludes zero for both
    the decision metric (conversion) and the money metric (revenue). Anything that fails
    is a genuine caveat and must be reported, not suppressed.
    """
    groups = df["segment"].to_numpy()
    rows: list[RobustnessRow] = []

    def make(variant: str, detail: str, conv: AdjustedEffect, sp: AdjustedEffect) -> RobustnessRow:
        agrees = (
            conv.positive == primary_conversion.positive
            and sp.positive == primary_spend.positive
            and conv.excludes_zero
            and sp.excludes_zero
        )
        return RobustnessRow(
            variant=variant,
            detail=detail,
            conversion=conv,
            spend=sp,
            agrees_with_primary=agrees,
        )

    # 1. CUPED, full covariate set, cross-fitted -- the recommended estimate.
    conv_cuped = cross_fitted_cuped(df, "conversion", "full", n_folds, seed)
    spend_cuped = cross_fitted_cuped(df, "spend", "full", n_folds, seed)
    rows.append(
        make(
            "CUPED（全协变量，交叉拟合）",
            "主口径",
            effect_from_values(conv_cuped.y_adj, groups, arm, reference, method="cuped"),
            effect_from_values(spend_cuped.y_adj, groups, arm, reference, method="cuped"),
        )
    )

    # 2. Post-stratification on past spend.
    rows.append(
        make(
            "按历史消费段分层重估",
            "后分层加权",
            stratified_effect(df, "conversion", "history_segment", arm, reference),
            stratified_effect(df, "spend", "history_segment", arm, reference),
        )
    )

    # 3 & 4. Winsorised revenue. Conversion is unchanged by construction -- it is already
    # bounded at 1 -- so the conversion effect is carried over rather than recomputed.
    spend_raw = metric_values(df, "spend")
    for upper, label in ((0.95, "正值上 5%"), (0.90, "正值上 10%")):
        clipped = winsorise(spend_raw, upper)
        rows.append(
            make(
                f"收入缩尾（{label}）",
                "抑制长尾",
                primary_conversion,
                effect_from_values(clipped, groups, arm, reference, method="winsor"),
            )
        )

    # 5 & 6. Sparser covariate sets.
    for name in ("numeric_only", "history_only"):
        conv_alt = cross_fitted_cuped(df, "conversion", name, n_folds, seed)
        spend_alt = cross_fitted_cuped(df, "spend", name, n_folds, seed)
        rows.append(
            make(
                f"CUPED（{COVARIATE_SETS[name]['label']}）",
                "换协变量集",
                effect_from_values(conv_alt.y_adj, groups, arm, reference, method="cuped"),
                effect_from_values(spend_alt.y_adj, groups, arm, reference, method="cuped"),
            )
        )

    return rows


def variance_summary(
    df: pd.DataFrame,
    n_folds: int = 5,
    seed: int = SEED,
) -> list[dict]:
    """Variance and MDE reduction per metric, cross-fitted, with the in-sample diagnostic.

    The in-sample row is a warning label, not an alternative estimate: it is what your
    numbers would look like if you forgot to cross-fit.
    """
    out: list[dict] = []
    for metric in ("visit", "conversion", "spend"):
        cf = cross_fitted_cuped(df, metric, DEFAULT_SET, n_folds, seed)
        ins = in_sample_cuped(df, metric, DEFAULT_SET)
        out.append(
            {
                "metric": metric,
                "var_raw": cf.var_raw,
                "var_adj": cf.var_adj,
                "variance_reduction_pct": cf.variance_reduction_pct,
                "in_sample_reduction_pct": ins.variance_reduction_pct,
                "optimism_pp": ins.variance_reduction_pct - cf.variance_reduction_pct,
                "mde_raw": cf.mde_raw,
                "mde_adj": cf.mde_adj,
                "mde_reduction_pct": cf.mde_reduction_pct,
                "theta_mean": float(np.mean(cf.theta_draws)),
                "theta_min": float(np.min(cf.theta_draws)),
                "theta_max": float(np.max(cf.theta_draws)),
                "n_folds": n_folds,
                "fold_sizes": cf.fold_sizes,
            }
        )
    return out


def summary_line(summary: list[dict], metric: str = "conversion") -> dict:
    """Pick one metric's row out of a variance summary, for the report's prose."""
    for row in summary:
        if row["metric"] == metric:
            return row
    raise ValueError(f"no variance row for metric {metric!r}")


def as_rows(summary: list[dict]) -> list[dict]:
    """Rescale for reporting: rates in percentage points, revenue in currency units."""
    rows = []
    for s in summary:
        scale = 100.0 if s["metric"] in ("visit", "conversion") else 1.0
        rows.append(
            {
                "metric": s["metric"],
                "variance_reduction_pct": s["variance_reduction_pct"],
                "in_sample_reduction_pct": s["in_sample_reduction_pct"],
                "optimism_pp": s["optimism_pp"],
                "mde_raw": s["mde_raw"] * scale,
                "mde_adj": s["mde_adj"] * scale,
                "mde_reduction_pct": s["mde_reduction_pct"],
                "theta_mean": s["theta_mean"],
                "n_folds": s["n_folds"],
            }
        )
    return rows