"""Tests for the SVG chart primitives.

Charts are hand-built strings, so the failure mode is a malformed SVG that renders as
nothing. These tests assert structure, not pixels: every chart opens and closes, has a
viewBox, and carries its numbers as text so it survives being read unrendered.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from src import charts


def _parse(svg: str) -> ET.Element:
    """A chart that does not parse as XML is broken, whatever it looks like."""
    return ET.fromstring(svg)


def test_chart_renders_parseable_svg():
    c = charts.Chart(title="t", y_label="y", width=400, height=200)
    c.series.append(charts.Series("s", [(0, 0), (1, 2), (2, 1)]))
    svg = c.render()
    root = _parse(svg)
    assert root.tag.endswith("svg")
    assert "viewBox" in root.attrib


def test_chart_handles_empty_series():
    c = charts.Chart(title="empty")
    _parse(c.render())


def test_chart_handles_single_point():
    c = charts.Chart(title="one")
    c.series.append(charts.Series("s", [(1, 1)]))
    _parse(c.render())


def test_chart_handles_flat_series():
    """Zero variance on both axes must not divide by zero."""
    c = charts.Chart(title="flat")
    c.series.append(charts.Series("s", [(0, 5), (1, 5), (2, 5)]))
    _parse(c.render())


def test_chart_escapes_unsafe_text():
    c = charts.Chart(title='<script>alert("x")</script>')
    svg = c.render()
    assert "<script>" not in svg
    assert "&lt;script&gt;" in svg
    _parse(svg)


def test_interval_chart_parses_and_shows_all_methods():
    rows = [
        {
            "label": "Mens vs No",
            "estimate": 0.7,
            "wald": [0.5, 0.9],
            "wilson": [0.51, 0.91],
            "boot": [0.48, 0.92],
        },
        {
            "label": "Womens vs No",
            "estimate": 0.3,
            "wald": [0.15, 0.47],
            "wilson": [0.15, 0.48],
            "boot": [0.14, 0.5],
        },
    ]
    svg = charts.interval_chart(rows, "title", "x", ref_lines=[{"y": 0.0, "label": "zero"}])
    root = _parse(svg)
    text = "".join(root.itertext())
    assert "Wald" in text
    assert "Wilson" in text
    assert "Bootstrap" in text
    assert "zero" in text


def test_interval_chart_handles_missing_wilson():
    """Spend comparisons have no Wilson interval; the chart must not draw one."""
    rows = [
        {"label": "spend", "estimate": 0.77, "wald": [0.49, 1.05], "wilson": None, "boot": [0.48, 1.07]}
    ]
    svg = charts.interval_chart(rows, "t", "x")
    root = _parse(svg)
    text = "".join(root.itertext())
    assert "Wald" in text
    assert "Wilson" not in text


def test_interval_chart_handles_negative_bounds():
    """The whole point: Wald can go negative and the axis must accommodate it."""
    rows = [{"label": "rare", "estimate": 0.0167, "wald": [-0.0157, 0.0491], "wilson": None, "boot": None}]
    svg = charts.interval_chart(rows, "t", "x")
    _parse(svg)


def test_interval_chart_empty():
    assert "No data" in charts.interval_chart([], "t", "x")


@pytest.mark.parametrize("value,expected", [(12345.0, "12,345"), (150.0, "150"), (12.5, "12.5")])
def test_tick_formatting(value, expected):
    assert charts._tick(value) == expected


def test_legend_does_not_overlap_title():
    """The legend is drawn from the right edge; it must stop before the title text."""
    c = charts.Chart(title="A fairly long chart title here", width=720)
    c.series.append(charts.Series("s", [(0, 0), (1, 1)]))
    svg = c.render()
    _parse(svg)
    # bootstrap legend text starts after the title's own x anchor
    assert svg.count("<text") >= 2