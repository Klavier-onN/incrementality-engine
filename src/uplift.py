"""Uplift models, Qini evaluation, and the ranking-versus-probability chart.

Four learners (S, T, X, DR), every one cross-fitted, and three baselines (random,
all-treat, and ranking by P(conversion)). All of them are scored on the same
holdout, on the same metrics: the Qini curve, AUUC and uplift@k.

Why AUC is deliberately not used: AUC ranks *who converts*. Both arms share the same
conversion model, so a model can have a very good AUC and still rank nobody
correctly by *whose conversion changes*. The decision needs the ranking of the
difference, which is the Qini curve: sort by predicted uplift, target the top k, and
count the incremental conversions against the randomly assigned control arm.

What the data says: the conversion rate is below 1% and the observed uplift is
about 0.7pp, so the Qini curves are close together and the ordering of the
learners on a finite holdout is not stable. This module reports the numbers and the
train-versus-holdout gap instead of declaring a winner.

Definitions (also in docs/02-methodology.md):
  q(k)       cumulative incremental conversions among the top k by score,
             q(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k)
  AUUC       trapezoid area under q(f) with q(0) = 0, divided by q(N); random = 0.5
  uplift@f   q(f*N) / (f*N) * 100: incremental conversions per 100 targeted
  profit     q(k) * margin_per_conversion in dollars. A per-contact cost would
             subtract the same straight line c * k from every series, so its
             omission does not change which series is higher at the same k.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import charts
from .power import Economics

SEED = 20260922
TREATMENT = "Mens E-Mail"
CONTROL = "No E-Mail"

OUTCOME_COLUMNS = {"conversion": "converted", "spend": "revenue", "visit": "visited"}

NUMERIC = ("history", "recency", "mens", "womens", "newbie")
CATEGORICAL = ("history_segment", "zip_code", "channel")

L2 = 0.01
LAMBDA = 1.0
MAX_ITER = 20
RANDOM_DRAWS = 50

SCORE_CHUNKS = 160


@dataclass
class QiniCurve:
    """Cumulative incremental conversions over every prefix of the ranked list."""

    q: np.ndarray

    @property
    def n(self) -> int:
        return int(len(self.q))

    def at(self, fraction: float) -> float:
        if not 0 < fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")
        idx = int(round(fraction * self.n)) - 1
        idx = max(0, min(self.n - 1, idx))
        return float(self.q[idx])

    @property
    def total(self) -> float:
        return float(self.q[-1])

    @property
    def auuc(self) -> float:
        """Area under q(f) with q(0) = 0, divided by q(N). Random targeting gives 0.5.

        The area is a trapezoid over (0, 0), (1, q1), ..., (N, qN), so the straight
        line from the origin to the total lands on exactly 0.5, not 0.5 + 1/(2N).
        """
        total = self.total
        if total <= 0:
            return float("nan")
        area = float(self.q.sum() - 0.5 * total)
        return area / (self.n * total)

    def uplift_pp(self, fraction: float) -> float:
        """Incremental conversions per 100 people targeted, in percentage points."""
        k = max(1.0, fraction * self.n)
        return float(100.0 * self.at(fraction) / k)


@dataclass
class UpliftModel:
    """One learner: its holdout scores and its out-of-fold training scores."""

    key: str
    label: str
    score_train: np.ndarray
    score_holdout: np.ndarray


@dataclass
class UpliftResult:
    outcome: str
    n_train: int
    n_holdout: int
    n_treated_train: int
    n_treated_holdout: int
    outcome_rate: float
    propensity: float
    n_folds: int
    metrics: list[dict] = field(default_factory=list)
    overfit: list[dict] = field(default_factory=list)
    curves: list[dict] = field(default_factory=list)


# ------------------------------------------------------------------- data prep
def experiment_frame(df: pd.DataFrame, outcome: str = "conversion") -> pd.DataFrame:
    """Mens e-mail versus no e-mail: binary treatment ``t`` and numeric outcome ``y``.

    The Womens arm is dropped: it is a second treatment, not a control, and mixing
    it in would make the control rate a mixture of two arms.
    """
    if outcome not in OUTCOME_COLUMNS:
        raise ValueError(f"outcome must be one of {sorted(OUTCOME_COLUMNS)}, got {outcome!r}")

    sub = df.loc[df["segment"].isin([TREATMENT, CONTROL])].copy()
    sub["t"] = (sub["segment"] == TREATMENT).astype(int)
    sub["y"] = sub[OUTCOME_COLUMNS[outcome]].to_numpy(dtype=float)
    return sub.reset_index(drop=True)


def split_train_holdout(
    frame: pd.DataFrame, holdout_share: float = 0.4, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Seeded split, stratified on treatment so the arm ratio survives the split."""
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    holdout_parts: list[np.ndarray] = []

    for value in (0, 1):
        idx = np.flatnonzero(frame["t"].to_numpy() == value)
        idx = rng.permutation(idx)
        cut = int(round(len(idx) * (1.0 - holdout_share)))
        train_parts.append(idx[:cut])
        holdout_parts.append(idx[cut:])

    train = frame.iloc[np.sort(np.concatenate(train_parts))].reset_index(drop=True)
    holdout = frame.iloc[np.sort(np.concatenate(holdout_parts))].reset_index(drop=True)
    return train, holdout


@dataclass(frozen=True)
class FeatureSpace:
    """Standardisation and dummy levels learnt on the training rows only."""

    mean: np.ndarray
    sd: np.ndarray
    levels: dict

    @classmethod
    def fit(cls, train: pd.DataFrame) -> FeatureSpace:
        numeric = train[list(NUMERIC)].to_numpy(dtype=float)
        mean = numeric.mean(axis=0)
        sd = numeric.std(axis=0, ddof=1)
        sd = np.where(sd > 0, sd, 1.0)
        levels = {col: tuple(sorted(train[col].astype(str).unique())) for col in CATEGORICAL}
        return cls(mean=np.asarray(mean), sd=np.asarray(sd), levels=levels)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        blocks = [np.ones((len(df), 1))]
        numeric = df[list(NUMERIC)].to_numpy(dtype=float)
        blocks.append((numeric - self.mean) / self.sd)

        for col in CATEGORICAL:
            values = df[col].astype(str).to_numpy()
            for level in self.levels[col][1:]:
                blocks.append((values == level).astype(float).reshape(-1, 1))

        return np.hstack(blocks)


# ---------------------------------------------------------------------- models
def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _logistic_fit(
    X: np.ndarray, y: np.ndarray, l2: float = L2, max_iter: int = MAX_ITER
) -> np.ndarray:
    """Newton-Raphson (IRLS) logistic regression, L2 on everything but the intercept."""
    _n, p = X.shape
    beta = np.zeros(p, dtype=float)
    penalty = np.full(p, l2)
    penalty[0] = 0.0

    for _ in range(max_iter):
        mu = _sigmoid(X @ beta)
        w = np.maximum(mu * (1.0 - mu), 1e-6)
        grad = X.T @ (y - mu) - penalty * beta
        hess = (X * w[:, None]).T @ X + np.diag(penalty)
        hess[0, 0] += 1e-9
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-7:
            break

    return beta


def _ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = LAMBDA) -> np.ndarray:
    p = X.shape[1]
    reg = np.full(p, lam)
    reg[0] = 0.0
    gram = X.T @ X + np.diag(reg)
    gram[0, 0] += 1e-9
    return np.linalg.solve(gram, X.T @ y)


def assign_folds(n: int, n_folds: int, seed: int = SEED) -> np.ndarray:
    """Fold labels 0..n_folds-1, assigned at random with a fixed seed."""
    rng = np.random.default_rng(seed)
    return rng.permutation(np.arange(n) % n_folds)


ScoreFn = Callable[[np.ndarray], np.ndarray]


def s_learner(X: np.ndarray, t: np.ndarray, y: np.ndarray) -> ScoreFn:
    """One model with treatment as a feature: score = P(y|x,t=1) - P(y|x,t=0)."""
    design = np.column_stack([X, t.astype(float)])
    beta = _logistic_fit(design, y)

    def score(X_new: np.ndarray) -> np.ndarray:
        base = X_new @ beta[:-1]
        return _sigmoid(base + beta[-1]) - _sigmoid(base)

    return score


def t_learner(X: np.ndarray, t: np.ndarray, y: np.ndarray) -> ScoreFn:
    """Two separate models, one per arm; score = mu1(x) - mu0(x)."""
    m1 = _logistic_fit(X[t == 1], y[t == 1])
    m0 = _logistic_fit(X[t == 0], y[t == 0])

    def score(X_new: np.ndarray) -> np.ndarray:
        return _sigmoid(X_new @ m1) - _sigmoid(X_new @ m0)

    return score


def x_learner(X: np.ndarray, t: np.ndarray, y: np.ndarray, propensity: float) -> ScoreFn:
    """X-learner: regress the imputed individual effects on x, then blend by g(x).

    D1 = y - mu0(x) on the treated, D0 = mu1(x) - y on the control. With a
    randomised propensity g(x) is the constant arm share.
    """
    m1 = _logistic_fit(X[t == 1], y[t == 1])
    m0 = _logistic_fit(X[t == 0], y[t == 0])

    d1 = y[t == 1] - _sigmoid(X[t == 1] @ m0)
    d0 = _sigmoid(X[t == 0] @ m1) - y[t == 0]

    tau1 = _ridge_fit(X[t == 1], d1)
    tau0 = _ridge_fit(X[t == 0], d0)

    def score(X_new: np.ndarray) -> np.ndarray:
        return propensity * (X_new @ tau1) + (1.0 - propensity) * (X_new @ tau0)

    return score


def p_conversion_learner(X: np.ndarray, t: np.ndarray, y: np.ndarray) -> ScoreFn:
    """Baseline: rank by P(conversion), fitted on both arms and ignoring treatment."""
    beta = _logistic_fit(X, y)
    return lambda X_new: _sigmoid(X_new @ beta)


def dr_learner(
    X: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    X_holdout: np.ndarray,
    propensity: float,
    n_folds: int,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """DR-learner (Kennedy's pseudo-outcome), cross-fitted at both stages.

    Stage 1: for each fold, fit mu1 and mu0 on the other folds and form the
    pseudo-outcome on the held-out fold:

        psi = mu1 - mu0 + (t - e) / (e (1 - e)) * (y - mu_t)

    Stage 2: regress psi on x, again cross-fitted (train scores) and once on all
    pseudo-outcomes for the holdout.
    """
    folds = assign_folds(len(y), n_folds, seed)
    psi = np.empty(len(y), dtype=float)

    for k in range(n_folds):
        train = folds != k
        m1 = _logistic_fit(X[train & (t == 1)], y[train & (t == 1)])
        m0 = _logistic_fit(X[train & (t == 0)], y[train & (t == 0)])
        mu1 = _sigmoid(X[~train] @ m1)
        mu0 = _sigmoid(X[~train] @ m0)
        tt = t[~train]
        mu_t = np.where(tt == 1, mu1, mu0)
        psi[~train] = (
            mu1
            - mu0
            + (tt - propensity) / (propensity * (1.0 - propensity)) * (y[~train] - mu_t)
        )

    train_scores = np.empty(len(y), dtype=float)
    for k in range(n_folds):
        train = folds != k
        beta = _ridge_fit(X[train], psi[train])
        train_scores[~train] = X[~train] @ beta

    beta_all = _ridge_fit(X, psi)
    return train_scores, X_holdout @ beta_all


# -------------------------------------------------------------------- metrics
def qini_curve(y: np.ndarray, t: np.ndarray, score: np.ndarray) -> QiniCurve:
    """Cumulative incremental conversions over the top k by score.

    Ties are broken by row order, which is a random order in this frame, so a
    constant score is the "no ranking" baseline.
    """
    order = np.argsort(-score, kind="stable")
    ts = t[order]
    ys = y[order]

    n_t = np.cumsum(ts)
    n_c = np.cumsum(1.0 - ts)
    y_t = np.cumsum(ys * ts)
    y_c = np.cumsum(ys * (1.0 - ts))

    ratio = np.divide(n_t, n_c, out=np.zeros_like(n_t), where=n_c > 0)
    return QiniCurve(q=y_t - y_c * ratio)


def random_curve(
    y: np.ndarray, t: np.ndarray, n_draws: int = RANDOM_DRAWS, seed: int = SEED
) -> QiniCurve:
    """Mean Qini curve of random targeting, averaged over seeded draws."""
    rng = np.random.default_rng(seed)
    q = np.zeros(len(y), dtype=float)
    for _ in range(n_draws):
        q += qini_curve(y, t, rng.random(len(y))).q
    return QiniCurve(q=q / n_draws)


def all_treat_curve(y: np.ndarray, t: np.ndarray) -> QiniCurve:
    """Straight line from (0, 0) to the total effect: no ranking at all."""
    n_t = float(t.sum())
    n_c = float((1.0 - t).sum())
    total = float((y * t).sum() - (y * (1.0 - t)).sum() * n_t / n_c)
    return QiniCurve(q=np.linspace(total / len(y), total, len(y)))


def _metric_row(key: str, label: str, kind: str, curve: QiniCurve) -> dict:
    return {
        "key": key,
        "label": label,
        "kind": kind,
        "auuc": curve.auuc,
        "uplift10": curve.uplift_pp(0.10),
        "uplift20": curve.uplift_pp(0.20),
        "uplift30": curve.uplift_pp(0.30),
        "total": curve.total,
    }


# ---------------------------------------------------------------------- driver
def fit_uplift(
    df: pd.DataFrame,
    outcome: str = "conversion",
    n_folds: int = 5,
    seed: int = SEED,
    n_random: int = RANDOM_DRAWS,
) -> UpliftResult:
    """Fit the four learners and the baselines, and score them on one holdout.

    Training scores are out-of-fold (each fold scored by models that never saw it),
    so the train-versus-holdout gap measures overfitting, not memorisation.
    """
    frame = experiment_frame(df, outcome=outcome)
    train, holdout = split_train_holdout(frame, seed=seed)

    space = FeatureSpace.fit(train)
    X_tr = space.transform(train)
    X_ho = space.transform(holdout)

    t_tr = train["t"].to_numpy(dtype=float)
    t_ho = holdout["t"].to_numpy(dtype=float)
    y_tr = train["y"].to_numpy(dtype=float)
    y_ho = holdout["y"].to_numpy(dtype=float)
    propensity = float(t_tr.mean())

    def cross_fit(fit: Callable) -> tuple[np.ndarray, np.ndarray]:
        folds = assign_folds(len(y_tr), n_folds, seed)
        scores = np.empty(len(y_tr), dtype=float)
        for k in range(n_folds):
            mask = folds != k
            score = fit(X_tr[mask], t_tr[mask], y_tr[mask])
            scores[~mask] = score(X_tr[~mask])
        holdout_scores = fit(X_tr, t_tr, y_tr)(X_ho)
        return scores, holdout_scores

    models: list[UpliftModel] = []

    for key, label, fit in (
        ("s", "S-learner", s_learner),
        ("t", "T-learner", t_learner),
        ("x", "X-learner", lambda X, t, y: x_learner(X, t, y, propensity)),
        ("p", "按 P(conversion) 排序", p_conversion_learner),
    ):
        scores_train, scores_holdout = cross_fit(fit)
        models.append(UpliftModel(key, label, scores_train, scores_holdout))

    dr_train, dr_holdout = dr_learner(
        X_tr, t_tr, y_tr, X_ho, propensity, n_folds=n_folds, seed=seed
    )
    models.append(UpliftModel("dr", "DR-learner", dr_train, dr_holdout))

    metrics: list[dict] = []
    overfit: list[dict] = []
    curves: list[dict] = []

    for model in models:
        curve_holdout = qini_curve(y_ho, t_ho, model.score_holdout)
        curve_train = qini_curve(y_tr, t_tr, model.score_train)
        metrics.append(_metric_row(model.key, model.label, "learner", curve_holdout))
        overfit.append(
            {
                "key": model.key,
                "label": model.label,
                "train_auuc": curve_train.auuc,
                "holdout_auuc": curve_holdout.auuc,
                "auuc_gap": curve_train.auuc - curve_holdout.auuc,
                "train_uplift10": curve_train.uplift_pp(0.10),
                "holdout_uplift10": curve_holdout.uplift_pp(0.10),
            }
        )
        curves.append(
            {
                "key": model.key,
                "label": model.label,
                "kind": "learner",
                "curve": curve_holdout,
            }
        )

    curve_random = random_curve(y_ho, t_ho, n_random, seed)
    curve_all = all_treat_curve(y_ho, t_ho)

    metrics.append(_metric_row("random", "随机发放", "baseline", curve_random))
    metrics.append(_metric_row("all", "全量发放", "baseline", curve_all))
    curves.append(
        {"key": "random", "label": "随机发放", "kind": "baseline", "curve": curve_random}
    )
    curves.append(
        {"key": "all", "label": "全量发放", "kind": "baseline", "curve": curve_all}
    )

    return UpliftResult(
        outcome=outcome,
        n_train=int(len(train)),
        n_holdout=int(len(holdout)),
        n_treated_train=int(t_tr.sum()),
        n_treated_holdout=int(t_ho.sum()),
        outcome_rate=float(y_tr.mean()),
        propensity=propensity,
        n_folds=n_folds,
        metrics=metrics,
        overfit=overfit,
        curves=curves,
    )


# ------------------------------------------------------------------------ chart
def _profit_points(curve: QiniCurve, margin: float) -> list[tuple[float, float]]:
    """Cumulative incremental profit (dollars) at a thinned grid of list sizes."""
    n = curve.n
    if n <= SCORE_CHUNKS:
        idx = np.arange(n)
    else:
        idx = np.unique(np.linspace(0, n - 1, SCORE_CHUNKS).astype(int))
    return [(float(i + 1), float(curve.q[i] * margin)) for i in idx]


def uplift_chart(result: UpliftResult, economics: Economics, width: int = 760) -> str:
    """Cumulative incremental profit against the number of customers targeted.

    Profit is the gross margin (incremental conversions x margin). A per-contact
    cost c subtracts the same straight line c * k from every series, so at any fixed
    number targeted the ordering of the series is unchanged.
    """
    margin = economics.margin_per_conversion

    chart = charts.Chart(
        title="累计增量利润 vs 发放人数（留出集，按模型分数从高到低）",
        x_label="发放人数（留出集内，按预测增量降序）",
        y_label="累计增量利润 ($)",
        width=width,
        height=400,
        pad_left=78,
        pad_right=162,
    )

    colors = {
        "s": charts.PALETTE["mens"],
        "t": charts.PALETTE["womens"],
        "x": charts.PALETTE["income"],
        "dr": charts.PALETTE["warn"],
        "p": charts.PALETTE["bad"],
        "random": charts.PALETTE["muted"],
        "all": charts.PALETTE["axis"],
    }

    for row in result.curves:
        key = row["key"]
        curve = row["curve"]
        is_baseline = row["kind"] == "baseline"
        chart.series.append(
            charts.Series(
                row["label"],
                _profit_points(curve, margin),
                color=colors.get(key, charts.PALETTE["text"]),
                dashed=is_baseline,
                width=1.8 if is_baseline else 2.2,
            )
        )

    chart.ref_lines = [{"y": 0.0, "label": "0", "color": charts.PALETTE["bad"]}]
    return chart.render()


# ------------------------------------------------------------------------- main
def main() -> int:
    from . import ingest

    df = ingest.load()
    result = fit_uplift(df)

    print(f"outcome={result.outcome}  train={result.n_train:,}  holdout={result.n_holdout:,}")
    print(f"treated share={result.propensity:.4f}  outcome rate={result.outcome_rate:.4f}")
    print()
    print(f"{'model':<22}{'AUUC':>8}{'up@10%':>10}{'up@20%':>10}{'up@30%':>10}")
    for row in result.metrics:
        print(
            f"{row['label']:<22}{row['auuc']:>8.3f}{row['uplift10']:>10.3f}"
            f"{row['uplift20']:>10.3f}{row['uplift30']:>10.3f}"
        )
    print()
    print(f"{'model':<22}{'train AUUC':>12}{'hold AUUC':>12}{'gap':>8}")
    for row in result.overfit:
        print(
            f"{row['label']:<22}{row['train_auuc']:>12.3f}{row['holdout_auuc']:>12.3f}"
            f"{row['auuc_gap']:>8.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
