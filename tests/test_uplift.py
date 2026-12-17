"""Tests for the uplift learners and the Qini metrics.

Most of these run on synthetic data with a known answer: a ranking metric that
cannot find an effect that was put there by construction is a broken metric, and no
amount of real-data output would reveal that. One smoke test runs on the real
holdout when the raw file is present.

The real data lesson these tests pin down: on this data the Qini curves are close
together, so the code must report numbers rather than a winner.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import charts, ingest, uplift
from src.power import Economics


def synthetic(n: int = 4000, rate: float = 0.05, effect: float = 0.20, seed: int = 0):
    """x drives both the baseline rate and (in the top 20%) the uplift."""
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    t = rng.integers(0, 2, n).astype(float)
    base = rate + 0.05 * x
    top = x > np.quantile(x, 0.8)
    p = np.clip(base + effect * t * top, 0.001, 0.999)
    y = (rng.random(n) < p).astype(float)
    return x, t, y


def synthetic_frame(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    history = rng.gamma(2.0, 50.0, n)
    segment = rng.choice(["Mens E-Mail", "No E-Mail"], n)
    t = (segment == "Mens E-Mail").astype(float)
    top = history > np.quantile(history, 0.8)
    p = np.clip(0.04 + 0.2 * t * top, 0.001, 0.999)
    converted = (rng.random(n) < p).astype(int)

    return pd.DataFrame(
        {
            "row_id": np.arange(n),
            "segment": segment,
            "history": history,
            "recency": rng.integers(1, 13, n),
            "mens": rng.integers(0, 2, n),
            "womens": rng.integers(0, 2, n),
            "newbie": rng.integers(0, 2, n),
            "history_segment": rng.choice(
                ["1) $0 - $100", "2) $100 - $200", "3) $200 - $350"], n
            ),
            "zip_code": rng.choice(["Rural", "Surburban", "Urban"], n),
            "channel": rng.choice(["Multichannel", "Web"], n),
            "converted": converted,
            "visited": (rng.random(n) < 0.1 + 0.05 * t).astype(int),
            "revenue": np.where(converted == 1, rng.gamma(2.0, 40.0, n), 0.0),
        }
    )


@pytest.fixture(scope="module")
def df():
    try:
        return ingest.load()
    except FileNotFoundError:
        pytest.skip("raw data not present; run `make data`")


# ------------------------------------------------------------------- the metric
def test_qini_is_hand_computable():
    """A four-row example worked out on paper: q = Y_t - Y_c * N_t / N_c."""
    y = np.array([1.0, 0.0, 1.0, 0.0])
    t = np.array([1.0, 1.0, 0.0, 0.0])
    score = np.array([4.0, 3.0, 2.0, 1.0])

    curve = uplift.qini_curve(y, t, score)
    # k=1: 1 - 0 = 1; k=2: 1 - 0 = 1; k=3: 1 - 1*(2/1) = -1; k=4: 1 - 1*(2/2) = 0
    assert np.allclose(curve.q, [1.0, 1.0, -1.0, 0.0])
    assert curve.total == 0.0


def test_qini_uplift_at_fraction_is_per_hundred_targeted():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    t = np.array([1.0, 1.0, 0.0, 0.0])
    score = np.array([9.0, 8.0, 7.0, 6.0])
    curve = uplift.qini_curve(y, t, score)
    # top quarter: two people, one incremental conversion -> 100 * 1 / 1 = 100pp
    assert curve.uplift_pp(0.25) == pytest.approx(100.0)


def test_qini_rejects_a_bad_fraction():
    curve = uplift.QiniCurve(q=np.array([0.0, 1.0]))
    with pytest.raises(ValueError):
        curve.at(0.0)
    with pytest.raises(ValueError):
        curve.at(1.5)


def test_all_treat_curve_is_the_linear_no_ranking_baseline():
    _x, t, y = synthetic(n=4000, seed=1)
    curve = uplift.all_treat_curve(y, t)
    assert curve.auuc == pytest.approx(0.5, abs=1e-9)


def test_random_curve_is_about_the_linear_baseline():
    _x, t, y = synthetic(n=4000, seed=2)
    curve = uplift.random_curve(y, t, n_draws=100, seed=5)
    assert curve.auuc == pytest.approx(0.5, abs=0.1)


def test_a_ranking_that_finds_the_planted_effect_beats_random():
    x, t, y = synthetic(n=6000, effect=0.20, seed=3)
    curve = uplift.qini_curve(y, t, x)
    # top 20% carries the whole effect: uplift there must be well above random
    assert curve.auuc > 0.5
    assert curve.uplift_pp(0.20) > 5.0


def test_a_useless_score_does_not_beat_a_planted_ranking():
    """A random score is the null: its curve must stay well below a real ranking."""
    x, t, y = synthetic(n=6000, effect=0.20, seed=4)
    rng = np.random.default_rng(99)
    noise = uplift.qini_curve(y, t, rng.random(len(y)))
    planted = uplift.qini_curve(y, t, x)
    assert noise.auuc < planted.auuc


# ------------------------------------------------------------------- the split
def test_split_is_deterministic_and_disjoint():
    frame = uplift.experiment_frame(synthetic_frame(n=3000, seed=6), "conversion")
    train, holdout = uplift.split_train_holdout(frame, seed=11)
    train2, _holdout2 = uplift.split_train_holdout(frame, seed=11)
    assert train.equals(train2)
    assert len(train) + len(holdout) == len(frame)
    # The frames are re-indexed after the split, so disjointness is checked on the
    # row id each synthetic row carries, not on the index.
    assert len(set(train["row_id"]) & set(holdout["row_id"])) == 0


def test_split_keeps_the_treatment_share():
    frame = uplift.experiment_frame(synthetic_frame(n=4000, seed=7), "conversion")
    train, holdout = uplift.split_train_holdout(frame, seed=12)
    share_train = train["t"].mean()
    share_holdout = holdout["t"].mean()
    assert share_train == pytest.approx(share_holdout, abs=0.03)


def test_experiment_frame_drops_the_womens_arm():
    frame = synthetic_frame(n=1000, seed=8)
    frame.loc[:9, "segment"] = "Womens E-Mail"
    out = uplift.experiment_frame(frame, "conversion")
    assert set(out["segment"].unique()) == {"Mens E-Mail", "No E-Mail"}
    assert set(out["t"].unique()) == {0, 1}
    assert out["y"].to_numpy().sum() == out["converted"].to_numpy().sum()


# -------------------------------------------------------------- the design matrix
def test_feature_space_shape_and_standardisation():
    frame = synthetic_frame(n=2000, seed=9)
    space = uplift.FeatureSpace.fit(frame)
    X = space.transform(frame)
    expected = 1 + len(uplift.NUMERIC) + sum(len(space.levels[c]) - 1 for c in uplift.CATEGORICAL)
    assert X.shape == (len(frame), expected)
    assert np.allclose(X[:, 0], 1.0)
    assert np.allclose(X[:, 1 : 1 + len(uplift.NUMERIC)].mean(axis=0), 0.0, atol=1e-9)


def test_feature_space_ignores_unseen_levels_in_the_holdout():
    frame = synthetic_frame(n=1200, seed=10)
    train, holdout = frame.iloc[:800].copy(), frame.iloc[800:].copy()
    holdout.loc[holdout.index[:5], "zip_code"] = "Moon"
    space = uplift.FeatureSpace.fit(train)
    X = space.transform(holdout)
    assert X.shape[0] == len(holdout)
    assert np.isfinite(X).all()


# ------------------------------------------------------------------- the models
def test_logistic_fit_recovers_a_constant_rate():
    rng = np.random.default_rng(13)
    y = (rng.random(20000) < 0.1).astype(float)
    X = np.ones((len(y), 1))
    beta = uplift._logistic_fit(X, y)
    assert beta[0] == pytest.approx(np.log(0.1 / 0.9), abs=0.08)


def test_learners_rank_the_planted_effect_above_random():
    x, t, y = synthetic(n=5000, effect=0.25, seed=14)
    X = np.column_stack([np.ones(len(x)), x])

    for name, fit in (
        ("s", uplift.s_learner),
        ("t", uplift.t_learner),
        ("x", lambda X, t, y: uplift.x_learner(X, t, y, float(t.mean()))),
    ):
        score = fit(X, t, y)(X)
        curve = uplift.qini_curve(y, t, score)
        assert curve.auuc > 0.5, f"{name}-learner did not beat random on planted uplift"


def test_dr_scores_centre_on_the_average_effect():
    """The pseudo-outcome is unbiased for the ATE when the nuisances are right.
    Here the data-generating process is linear in the probability, so the logistic
    nuisances are close enough and the mean of psi must land near the effect."""
    rng = np.random.default_rng(15)
    n = 8000
    x = rng.random(n)
    t = rng.integers(0, 2, n).astype(float)
    p = 0.03 + 0.05 * x + 0.10 * t
    y = (rng.random(n) < p).astype(float)

    X = np.column_stack([np.ones(n), x])
    train_scores, holdout_scores = uplift.dr_learner(
        X, t, y, X[:10], float(t.mean()), n_folds=2, seed=16
    )
    assert train_scores.mean() == pytest.approx(0.10, abs=0.04)
    assert holdout_scores.shape == (10,)


def test_dr_learner_reports_no_effect_when_there_is_none():
    """With no uplift at all, DR must say so: the mean score is near zero."""
    rng = np.random.default_rng(17)
    n = 8000
    x = rng.random(n)
    t = rng.integers(0, 2, n).astype(float)
    p = 0.05 + 0.05 * x
    y = (rng.random(n) < p).astype(float)
    X = np.column_stack([np.ones(n), x])
    train_scores, _holdout = uplift.dr_learner(
        X, t, y, X[:5], float(t.mean()), n_folds=2, seed=18
    )
    assert abs(float(train_scores.mean())) < 0.05


# ---------------------------------------------------------------- end to end
def test_fit_uplift_returns_every_model_and_baseline():
    frame = synthetic_frame(n=2500, seed=19)
    result = uplift.fit_uplift(frame, outcome="conversion", n_folds=2, seed=20)

    keys = [m["key"] for m in result.metrics]
    assert keys == ["s", "t", "x", "p", "dr", "random", "all"]
    assert len(result.overfit) == 5  # learners only; baselines are not trained

    for row in result.metrics:
        assert np.isfinite(row["auuc"])
        assert np.isfinite(row["uplift10"])

    assert result.n_train + result.n_holdout == len(frame)
    assert result.n_treated_train + result.n_treated_holdout == int(
        frame["segment"].eq("Mens E-Mail").sum()
    )


def test_uplift_chart_is_an_svg_with_all_series():
    frame = synthetic_frame(n=2000, seed=21)
    result = uplift.fit_uplift(frame, outcome="conversion", n_folds=2, seed=22)
    svg = uplift.uplift_chart(result, Economics())
    assert svg.startswith("<svg")
    for lab in ("S-learner", "T-learner", "X-learner", "DR-learner", "按 P(conversion) 排序"):
        assert lab in svg


def test_uplift_rejects_an_unknown_outcome():
    frame = synthetic_frame(n=500, seed=23)
    with pytest.raises(ValueError):
        uplift.fit_uplift(frame, outcome="not_a_metric")


def test_uplift_smoke_on_a_sample_of_the_real_data(df):
    """A smoke run on the real holdout, on a small sample so the suite stays fast."""
    sample = df.sample(n=6000, random_state=7).reset_index(drop=True)
    result = uplift.fit_uplift(sample, outcome="conversion", n_folds=2)

    keys = [m["key"] for m in result.metrics]
    assert keys == ["s", "t", "x", "p", "dr", "random", "all"]
    assert result.metrics[-1]["auuc"] == pytest.approx(0.5, abs=1e-9)

    for row in result.metrics:
        assert np.isfinite(row["auuc"])

    svg = uplift.uplift_chart(result, Economics())
    assert isinstance(svg, str) and svg.startswith("<svg")


def test_uplift_chart_is_wired_into_the_report(df):
    from src.analysis import run

    sample = df.sample(n=6000, random_state=8).reset_index(drop=True)
    a = run(sample, n_boot=20, n_folds=2, with_uplift=True)
    assert a.uplift is not None
    assert "uplift" in a.charts
    assert isinstance(a.charts["uplift"], str)
    assert charts.PALETTE["muted"] in a.charts["uplift"]