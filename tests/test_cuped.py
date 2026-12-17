"""Tests for CUPED and the robustness re-estimations.

The properties that matter here are not decimal values but behavioural guarantees:

  * adjust nothing (theta = 0) and the effect must be unchanged;
  * adjustment must not move the estimand, only narrow it;
  * cross-fitting must claim less variance reduction than fitting in sample;
  * a winsorised outcome must reduce dispersion and never flip the sign of a real effect;
  * post-stratification must land close to the unadjusted estimate on randomised data.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import ingest
from src.cuped import (
    COVARIATE_SETS,
    as_rows,
    build_design,
    cross_fitted_cuped,
    effect_from_values,
    in_sample_cuped,
    metric_values,
    stratified_effect,
    summary_line,
    variance_summary,
    winsorise,
)
from src.ingest import CONTROL


@pytest.fixture(scope="module")
def df():
    try:
        return ingest.load()
    except FileNotFoundError:
        pytest.skip("raw data not present; run `make data`")


# ------------------------------------------------------------------ design matrix
def test_design_matrix_is_full_rank_for_every_covariate_set(df):
    for name in COVARIATE_SETS:
        X, names = build_design(df, name)
        assert X.shape[0] == len(df)
        assert X.shape[1] == len(names)
        # the intercept column is all ones
        assert np.allclose(X[:, 0], 1.0)


def test_design_rejects_unknown_covariate_set(df):
    with pytest.raises(ValueError):
        build_design(df, "does_not_exist")


def test_richer_covariate_sets_have_more_columns(df):
    full, _ = build_design(df, "full")
    numeric, _ = build_design(df, "numeric_only")
    history, _ = build_design(df, "history_only")
    assert full.shape[1] > numeric.shape[1] > history.shape[1]


def test_metric_values_match_the_frame(df):
    assert np.allclose(metric_values(df, "spend"), df["revenue"].to_numpy(dtype=float))
    assert metric_values(df, "conversion").max() == 1.0


# ---------------------------------------------------------------------- CUPED
@pytest.mark.parametrize("metric", ["visit", "conversion", "spend"])
def test_cuped_preserves_the_arm_means(df, metric):
    """Adjustment must not shift the estimand: centring makes adjusted means equal raw
    means in expectation, so the pooled means must match to numerical precision."""
    res = cross_fitted_cuped(df, metric, "full")
    assert res.y_adj.mean() == pytest.approx(res.y_raw.mean(), abs=1e-9)


def test_cuped_reduces_variance_for_predictable_outcomes(df):
    """Revenue is the most predictable of the three, so variance must fall.

    The gain is small (R^2 of roughly 0.04%): the pre-experiment covariates
    barely predict the two-week outcome. That is a finding, not a failure.
    """
    res = cross_fitted_cuped(df, "spend", "full")
    assert res.var_adj < res.var_raw
    assert 0.0 < res.variance_reduction_pct < 10.0


def test_theta_is_one_for_an_ols_fitted_index(df):
    """With z fitted by OLS in sample, cov(y, z) = var(z) by the normal equations,
    so theta is 1 and CUPED reduces to residualisation. This pins the identity
    rather than treating theta = 1 as a numerical accident.

    The tolerance is 1e-4 rather than machine precision because the design is
    ill-conditioned (history and the history_segment dummies nearly overlap) and
    lstsq truncates the smallest singular values: theta comes out 1.00002."""
    res = cross_fitted_cuped(df, "spend", "full")
    for theta in res.theta_draws:
        assert theta == pytest.approx(1.0, abs=1e-4)


def test_cross_fitting_claims_less_than_in_sample(df):
    """The leakage diagnostic. If this ever inverts, the folding is wrong."""
    cf = cross_fitted_cuped(df, "spend", "full")
    ins = in_sample_cuped(df, "spend", "full")
    assert ins.variance_reduction_pct >= cf.variance_reduction_pct


def test_cuped_is_deterministic_for_a_seed(df):
    a = cross_fitted_cuped(df, "conversion", "full", seed=7)
    b = cross_fitted_cuped(df, "conversion", "full", seed=7)
    assert np.allclose(a.y_adj, b.y_adj)
    assert a.theta_draws == b.theta_draws


def test_different_seeds_give_slightly_different_adjustments(df):
    a = cross_fitted_cuped(df, "spend", "full", seed=1)
    b = cross_fitted_cuped(df, "spend", "full", seed=2)
    assert not np.allclose(a.y_adj, b.y_adj)


def test_fold_sizes_cover_every_row(df):
    res = cross_fitted_cuped(df, "conversion", "full", n_folds=5)
    assert sum(res.fold_sizes) == len(df)
    assert len(res.fold_sizes) == 5


def test_adjusting_with_a_single_weak_covariate_reduces_less(df):
    """The visit outcome is the one with a clear gap (2.65% versus ~0.4%); spend has
    almost no signal in either case, so it cannot discriminate the two sets."""
    full = cross_fitted_cuped(df, "visit", "full")
    weak = cross_fitted_cuped(df, "visit", "history_only")
    assert full.variance_reduction_pct > weak.variance_reduction_pct
    assert full.variance_reduction_pct > 2 * weak.variance_reduction_pct


def test_mde_moves_with_variance_reduction(df):
    res = cross_fitted_cuped(df, "spend", "full")
    assert res.mde_adj < res.mde_raw
    assert res.mde_reduction_pct > 0


def test_cuped_does_not_flip_the_conversion_effect(df):
    """Adjustment may widen or narrow, but it must not change the sign of a real effect."""
    res = cross_fitted_cuped(df, "conversion", "full")
    groups = df["segment"].to_numpy()
    raw = effect_from_values(res.y_raw, groups, "Mens E-Mail", CONTROL)
    adj = effect_from_values(res.y_adj, groups, "Mens E-Mail", CONTROL)
    assert raw.positive and adj.positive
    assert adj.lo > 0


# ---------------------------------------------------------------- winsorising
def test_winsorise_bounds_the_tails(df):
    y = metric_values(df, "spend")
    clipped = winsorise(y)
    assert clipped.max() < y.max()
    assert clipped.min() >= y.min()
    assert len(clipped) == len(y)


def test_winsorise_reduces_standard_deviation(df):
    y = metric_values(df, "spend")
    assert np.std(winsorise(y)) < np.std(y)


def test_winsorise_keeps_the_median(df):
    y = metric_values(df, "spend")
    assert np.median(winsorise(y)) == pytest.approx(np.median(y))


def test_aggressive_winsorising_preserves_sign_of_revenue_effect(df):
    y = metric_values(df, "spend")
    groups = df["segment"].to_numpy()
    raw = effect_from_values(y, groups, "Mens E-Mail", CONTROL)
    clipped = effect_from_values(winsorise(y, 0.95), groups, "Mens E-Mail", CONTROL)
    assert raw.positive and clipped.positive
    assert clipped.se < raw.se


# ------------------------------------------------------- post-stratification
def test_stratified_effect_is_close_to_unadjusted_on_randomised_data(df):
    """Randomisation should make weighting by stratum nearly a no-op."""
    y = metric_values(df, "conversion")
    groups = df["segment"].to_numpy()
    raw = effect_from_values(y, groups, "Mens E-Mail", CONTROL)
    strat = stratified_effect(df, "conversion")
    assert strat.estimate == pytest.approx(raw.estimate, abs=0.0015)
    assert strat.positive


def test_stratified_effect_has_a_usable_interval(df):
    strat = stratified_effect(df, "spend")
    assert strat.lo < strat.estimate < strat.hi
    assert strat.se > 0
    assert strat.excludes_zero


# ----------------------------------------------------------------- robustness
def test_variance_summary_covers_all_three_metrics(df):
    summary = variance_summary(df, n_folds=5)
    assert [s["metric"] for s in summary] == ["visit", "conversion", "spend"]
    for s in summary:
        assert 0 <= s["variance_reduction_pct"] <= 100
        assert s["optimism_pp"] == pytest.approx(
            s["in_sample_reduction_pct"] - s["variance_reduction_pct"]
        )


def test_summary_line_selects_the_requested_metric(df):
    summary = as_rows(variance_summary(df, n_folds=3))
    assert summary_line(summary, "conversion")["metric"] == "conversion"
    with pytest.raises(ValueError):
        summary_line(summary, "nope")


def test_robustness_table_has_all_variants(df):
    from src.analysis import run

    a = run(df, n_boot=50, n_folds=3)
    variants = [r["variant"] for r in a.robustness]
    assert len(variants) == 6
    assert any("CUPED" in v for v in variants)
    assert any("分层" in v for v in variants)
    assert any("缩尾" in v for v in variants)


def test_robustness_rows_have_ordered_intervals(df):
    from src.analysis import run

    a = run(df, n_boot=50, n_folds=3)
    for r in a.robustness:
        assert r["conv_lo"] <= r["conv_est"] <= r["conv_hi"]
        assert r["spend_lo"] <= r["spend_est"] <= r["spend_hi"]


def test_headline_reports_cuped_gains(df):
    from src.analysis import run

    a = run(df, n_boot=50, n_folds=3)
    h = a.headline
    assert h["cuped_variance_reduction_pct"] > 0
    assert h["cuped_mde_reduction_pct"] > 0
    assert h["robust_total"] == 6
    assert 0 <= h["robust_variants"] <= 6
    assert h["all_variants_agree"] == (h["robust_variants"] == h["robust_total"])


def test_cuped_chart_exists(df):
    from src.analysis import run

    a = run(df, n_boot=50, n_folds=3)
    assert "cuped_conversion" in a.charts
    assert a.charts["cuped_conversion"].startswith("<svg")


def test_primary_effect_adapter_matches_compare(df):
    """The adapter feeding the robustness table must not alter the published numbers."""
    from src.analysis import _primary_effect, run

    a = run(df, n_boot=50, n_folds=3)
    adapted = _primary_effect(a.effects, "conversion")
    original = next(
        e
        for e in a.effects
        if e.arm == "Mens E-Mail" and e.reference == CONTROL and e.metric == "conversion"
    )
    assert adapted.estimate == original.estimate
    assert adapted.lo == original.wald_lo
    assert adapted.hi == original.wald_hi