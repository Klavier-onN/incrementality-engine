"""Tests for the metric definitions and the statistics that depend on them.

These tests encode the two failure modes found while building the analysis:
a CSV parse that silently drops rows, and a bootstrap whose interval does not
contain its own point estimate.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import ingest, metrics
from src.inference import (
    bootstrap_diff,
    newcombe_hybrid,
    wald_proportion,
    wilson_proportion,
)
from src.multiplicity import holm_adjust
from src.power import Economics, assess, mde_proportion, required_n_proportion


@pytest.fixture(scope="module")
def df():
    """The raw data, or skip the whole module when it has not been fetched."""
    try:
        return ingest.load()
    except FileNotFoundError:
        pytest.skip("raw data not present; run `make data`")


# ---------------------------------------------------------------- data loading
def test_row_count_is_64000(df):
    assert len(df) == 64_000


def test_three_arms_present(df):
    assert set(df["segment"].unique()) == set(ingest.ARMS)


def test_history_segment_parsed_with_embedded_comma(df):
    """The 7) $1,000 + level contains a comma; a naive split loses these rows."""
    top = df[df["history_segment"] == "7) $1,000 +"]
    assert len(top) > 1000


def test_no_missing_segment_values(df):
    assert df["segment"].notna().all()
    assert df["history_segment"].notna().all()


# ------------------------------------------------------------------- metrics
def test_visit_counts_are_consistent(df):
    for arm in ingest.ARMS:
        s = metrics.summarise_arm(df, arm)
        assert s.visits == int(df.loc[df["segment"] == arm, "visit"].sum())
        assert 0 <= s.visits <= s.n


def test_revenue_never_negative(df):
    assert (df["revenue"] >= 0).all()


def test_srm_passes_on_real_data(df):
    result = metrics.srm_test(df)
    assert result["total"] == 64_000
    assert result["dof"] == 2
    assert result["p_value"] > 0.05


def test_srm_detects_a_broken_split(df):
    """Drop rows from one arm; the check must notice."""
    broken = df[~((df["segment"] == "Mens E-Mail") & (df.index % 2 == 0))]
    assert metrics.srm_test(broken)["p_value"] < 1e-6


# ---------------------------------------------------------------- intervals
def test_wilson_stays_in_unit_interval():
    for k, n in [(0, 50), (1, 50), (3, 40), (49, 50), (50, 50)]:
        lo, hi = wilson_proportion(k, n)
        assert 0 <= lo <= hi <= 1


def test_wald_goes_negative_on_rare_events():
    """The documented failure mode: Wald produces impossible lower bounds."""
    lo, _ = wald_proportion(1, 60)
    assert lo < 0


def test_wald_collapses_at_zero_events():
    """And produces a zero-width interval, claiming certainty."""
    lo, hi = wald_proportion(0, 100)
    assert hi == pytest.approx(0.0)
    assert lo == pytest.approx(0.0)


def test_wilson_does_not_collapse_at_zero_events():
    lo, hi = wilson_proportion(0, 100)
    assert lo == pytest.approx(0.0)
    assert hi > 0.02


def test_newcombe_brackets_the_difference():
    lo, hi = newcombe_hybrid(26, 1684, 17, 1563)
    assert lo < (26 / 1684 - 17 / 1563) < hi


# ---------------------------------------------------------------- bootstrap
def test_bootstrap_interval_contains_point_estimate():
    """Regression test: a 32-bit LCG overflow produced intervals excluding the estimate."""
    rng = np.random.default_rng(1)
    a = rng.binomial(1, 0.012, 5000).astype(float)
    b = rng.binomial(1, 0.006, 5000).astype(float)
    lo, hi, mean = bootstrap_diff(a, b)
    point = a.mean() - b.mean()
    assert lo <= point <= hi
    assert lo <= mean <= hi
    assert hi - lo > 0


def test_bootstrap_is_deterministic():
    a = np.array([0.0, 1.0, 0.0, 2.0])
    b = np.array([0.0, 0.0, 1.0, 0.0])
    assert bootstrap_diff(a, b, seed=7) == bootstrap_diff(a, b, seed=7)


def test_bootstrap_handles_zero_events():
    a = np.zeros(200)
    b = np.zeros(200)
    lo, hi, mean = bootstrap_diff(a, b)
    assert lo == 0.0 and hi == 0.0 and mean == 0.0


def test_bootstrap_chunking_does_not_change_result():
    """Small chunks must give the same answer as few large ones."""
    a = np.random.default_rng(3).binomial(1, 0.02, 500).astype(float)
    b = np.random.default_rng(4).binomial(1, 0.01, 500).astype(float)
    chunked = bootstrap_diff(a, b, n_boot=200, seed=11, chunk=10)
    whole = bootstrap_diff(a, b, n_boot=200, seed=11, chunk=200)
    assert chunked == whole


# ------------------------------------------------------------- multiplicity
def test_holm_rejects_nothing_when_all_p_large():
    out = holm_adjust([0.4, 0.5, 0.6])
    assert not any(o["significant_holm"] for o in out)


def test_holm_is_stricter_than_raw():
    out = holm_adjust([0.04, 0.045, 0.049])
    assert any(o["significant_raw"] for o in out)
    assert not all(o["significant_raw"] == o["significant_holm"] for o in out)


def test_holm_thresholds_increase_with_rank():
    """Holm is step-down: the threshold alpha / (m - rank + 1) gets *less* strict
    as the rank grows (0.0125, 0.0167, 0.025, 0.05), unlike Bonferroni's constant."""
    out = holm_adjust([0.001, 0.01, 0.02, 0.03])
    ordered = sorted(out, key=lambda o: o["rank"])
    thresholds = [o["threshold"] for o in ordered]
    assert thresholds == sorted(thresholds)


def test_holm_stops_after_first_failure():
    """Everything after a non-rejected test must be non-rejected, whatever its p."""
    out = holm_adjust([0.001, 0.9, 0.0011])
    ordered = sorted(out, key=lambda o: o["rank"])
    first_fail = next(i for i, o in enumerate(ordered) if not o["significant_holm"])
    assert not any(o["significant_holm"] for o in ordered[first_fail:])


# ------------------------------------------------------------------ power
def test_mde_shrinks_with_sample_size():
    small = mde_proportion(0.006, 0.012, 100, 100)
    big = mde_proportion(0.006, 0.012, 10000, 10000)
    assert big < small


def test_required_n_decreases_as_effect_grows():
    n_small_effect = required_n_proportion(0.006, 0.008)
    n_big_effect = required_n_proportion(0.006, 0.020)
    assert n_big_effect < n_small_effect


def test_economics_breakeven():
    econ = Economics(margin_per_conversion=60, contact_cost=20)
    assert econ.breakeven_uplift == pytest.approx(1 / 3)


def test_assessment_flags_undetectable_effect():
    econ = Economics(margin_per_conversion=60, contact_cost=20)
    result = assess(estimate=0.0068, mde=0.0026, economics=econ)
    assert not result["worth_it"]


def test_assessment_flags_worth_but_undetectable():
    econ = Economics(margin_per_conversion=10, contact_cost=0.5)
    result = assess(estimate=0.06, mde=0.10, economics=econ)
    assert result["worth_it"] and not result["detectable"]


# --------------------------------------------------------------- end to end
def test_full_analysis_runs_and_headline_is_sane(df):
    from src.analysis import run

    a = run(df, n_boot=200)
    h = a.headline
    assert a.srm["p_value"] > 0.05
    assert h["conv_uplift_pp"] > 0
    assert h["conv_lo_pp"] < h["conv_uplift_pp"] < h["conv_hi_pp"]
    assert len(a.multiplicity) == 9
    assert h["revenue_all_customers"] > 0


def test_report_renders(df, tmp_path):
    from src.analysis import run
    from src.report import render

    a = run(df, n_boot=100)
    out = render(a, tmp_path / "report.html")
    text = out.read_text(encoding="utf-8")
    assert "<svg" in text
    assert "结论先行" in text
    assert len(text) > 10_000