"""Tests for the analysis assembly: the numbers the report quotes.

These are integration tests over the real data. They assert the *properties* a correct
analysis must have (intervals bracket estimates, monotone targeting curve, Holm never
looser than raw) rather than pinning exact decimal values, which would make the suite
brittle without making it more informative.
"""

from __future__ import annotations

import pytest

from src import ingest
from src.analysis import build_targeting, find_wald_failures, run
from src.power import Economics


@pytest.fixture(scope="module")
def df():
    try:
        return ingest.load()
    except FileNotFoundError:
        pytest.skip("raw data not present; run `make data`")


@pytest.fixture(scope="module")
def analysis(df):
    return run(df, n_boot=150)


def test_srm_present_and_passed(analysis):
    assert analysis.srm["total"] == 64_000
    assert analysis.srm["p_value"] > 0.05


def test_every_effect_interval_brackets_its_estimate(analysis):
    """The core sanity property. A violation means a broken interval method."""
    for eff in analysis.effects:
        assert eff.wald_lo <= eff.estimate <= eff.wald_hi, eff.label
        assert eff.boot_lo <= eff.estimate <= eff.boot_hi, eff.label


def test_wilson_only_for_proportions(analysis):
    for eff in analysis.effects:
        if eff.metric == "spend":
            assert eff.wilson_lo is None
            assert eff.wilson_hi is None
        else:
            assert eff.wilson_lo is not None
            assert eff.wilson_lo <= eff.estimate <= eff.wilson_hi


def test_all_effects_have_a_p_value(analysis):
    for eff in analysis.effects:
        assert 0.0 <= eff.p_value <= 1.0


def test_mens_arm_beats_control_on_every_metric(analysis):
    """The direction of the headline finding, not its magnitude."""
    for metric in ("visit", "conversion", "spend"):
        eff = next(
            e
            for e in analysis.effects
            if e.arm == "Mens E-Mail" and e.reference == "No E-Mail" and e.metric == metric
        )
        assert eff.estimate > 0
        assert eff.wald_lo > 0, f"{metric} lower bound should clear zero"


def test_holm_never_looser_than_raw(analysis):
    for row in analysis.multiplicity:
        if row["significant_holm"]:
            assert row["significant_raw"]


def test_multiplicity_covers_all_nine_tests(analysis):
    assert len(analysis.multiplicity) == 9
    assert [r["rank"] for r in analysis.multiplicity] == sorted(
        r["rank"] for r in analysis.multiplicity
    )


def test_mde_is_smaller_than_the_breakeven_gap(analysis):
    """The experiment's resolution must be finer than the decision threshold,
    otherwise the conclusion 'no effect' would not be supportable."""
    mde = analysis.mde[0]["mde_conversion_pp"]
    assert mde < analysis.economics.breakeven_uplift_pct


def test_breakeven_dwarfs_observed_uplift(analysis):
    """This is the project's central negative claim; if it ever inverts, the
    README and the report must be rewritten, so fail loudly here."""
    assert analysis.economics.breakeven_uplift_pct > analysis.headline["conv_uplift_pp"] * 5


def test_targeting_curve_is_monotone_in_customers(analysis):
    counts = [c["cum_n"] for c in analysis.targeting]
    assert counts == sorted(counts)
    # The curve is the Mens vs control contrast, so it ends at 42,613: the Womens
    # arm is a second treatment, not part of the addressable population.
    assert counts[-1] == 42_613


def test_targeting_curve_is_monotone_in_uplift(analysis):
    """Segments must be ordered best-first, else the cumulative curve is meaningless."""
    uplifts = [c["uplift"] for c in analysis.targeting]
    assert uplifts == sorted(uplifts, reverse=True)


def test_targeting_lower_bound_is_below_point_estimate(analysis):
    for c in analysis.targeting:
        assert c["cum_lo"] < c["cum_rev"]


def test_wald_failures_are_found(df):
    failures, zero_width = find_wald_failures(df)
    assert zero_width >= 1, "the data should contain at least one zero-event cell"
    negative = [f for f in failures if f["wald"][0] < 0]
    assert len(negative) >= 1, "the data should contain at least one negative Wald bound"


def test_wald_failures_have_a_usable_wilson_alternative(df):
    failures, _ = find_wald_failures(df)
    for f in failures:
        lo, hi = f["wilson"]
        assert hi > lo, "Wilson must not collapse where Wald does"
        assert lo >= 0, "Wilson must stay non-negative"


def test_charts_are_all_present(analysis):
    for key in (
        "arm_visit",
        "arm_conversion",
        "intervals_conversion",
        "intervals_visit",
        "intervals_spend",
        "mde",
        "targeting",
        "segment_uplift",
    ):
        assert key in analysis.charts, key
        assert analysis.charts[key].startswith("<svg"), key


def test_economics_is_configurable(df):
    cheap = run(df, economics=Economics(margin_per_conversion=60, contact_cost=0.4), n_boot=50)
    dear = run(df, economics=Economics(margin_per_conversion=60, contact_cost=20), n_boot=50)
    assert cheap.economics.breakeven_uplift_pct < dear.economics.breakeven_uplift_pct


def test_build_targeting_returns_one_row_per_segment(df):
    curve, table = build_targeting(df)
    assert len(curve) == len(table)
    assert len(curve) == 7, "the data has seven history segments"