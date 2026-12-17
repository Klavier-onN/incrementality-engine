"""Small SVG chart primitives.

Charts are emitted as hand-built SVG rather than through a plotting library so that
the report has no runtime plotting dependency, no font problems, and renders exactly
the same everywhere. Every chart ships its numbers as text so it survives being read
with styling stripped.

Style rule for this module: f-strings are single-quoted and never contain a
double-quoted string inside their braces. Before Python 3.12 (PEP 701) that is a
SyntaxError, and this project supports 3.10+. Palette entries are therefore bound to
local names first, and dict lookups are done before the f-string rather than inside it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

PALETTE = {
    "mens": "#2563eb",
    "womens": "#db2777",
    "control": "#6b7280",
    "income": "#059669",
    "warn": "#b45309",
    "bad": "#b91c1c",
    "grid": "#e5e7eb",
    "axis": "#374151",
    "text": "#111827",
    "muted": "#6b7280",
}

FONT = "'SF Mono', 'Helvetica Neue', Helvetica, Arial, sans-serif"


@dataclass
class Series:
    label: str
    points: list[tuple[float, float]]
    color: str = PALETTE["mens"]
    dashed: bool = False
    width: float = 2.0


@dataclass
class Chart:
    width: int = 720
    height: int = 360
    pad_left: int = 64
    pad_right: int = 132
    pad_top: int = 28
    pad_bottom: int = 52
    series: list[Series] = field(default_factory=list)
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None
    y_ticks: int = 5
    x_ticks: int = 6
    annotations: list[dict] = field(default_factory=list)
    ref_lines: list[dict] = field(default_factory=list)
    show_legend: bool = True

    # ---- scales -------------------------------------------------------------
    def _bounds(self) -> tuple[float, float, float, float]:
        xs = [p[0] for s in self.series for p in s.points]
        ys = [p[1] for s in self.series for p in s.points]
        if not xs or not ys:
            return 0, 1, 0, 1
        x_min = min(xs) if self.x_min is None else self.x_min
        x_max = max(xs) if self.x_max is None else self.x_max
        y_min = min(ys) if self.y_min is None else self.y_min
        y_max = max(ys) if self.y_max is None else self.y_max
        if x_max == x_min:
            x_max = x_min + 1
        if y_max == y_min:
            y_max = y_min + 1
        return x_min, x_max, y_min, y_max

    def _plot_area(self) -> tuple[float, float, float, float]:
        return (
            self.pad_left,
            self.pad_top,
            self.width - self.pad_right,
            self.height - self.pad_bottom,
        )

    def sx(self, x: float, x_min: float, x_max: float) -> float:
        left, _, right, _ = self._plot_area()
        return left + (x - x_min) / (x_max - x_min) * (right - left)

    def sy(self, y: float, y_min: float, y_max: float) -> float:
        _, top, _, bottom = self._plot_area()
        return bottom - (y - y_min) / (y_max - y_min) * (bottom - top)

    # ---- rendering ----------------------------------------------------------
    def render(self) -> str:
        c_text = PALETTE["text"]
        c_muted = PALETTE["muted"]
        c_grid = PALETTE["grid"]
        c_axis = PALETTE["axis"]
        c_bad = PALETTE["bad"]

        x_min, x_max, y_min, y_max = self._bounds()
        left, top, right, bottom = self._plot_area()
        parts: list[str] = []

        aria = _esc(self.title or "chart")
        parts.append(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="100%" role="img" aria-label="{aria}" '
            f'style="max-width:{self.width}px;font-family:{FONT}">'
        )
        parts.append(f'<rect width="{self.width}" height="{self.height}" fill="#ffffff"/>')

        if self.title:
            parts.append(
                f'<text x="{left}" y="18" font-size="13" font-weight="600" '
                f'fill="{c_text}">{_esc(self.title)}</text>'
            )

        # y grid + ticks
        for i in range(self.y_ticks + 1):
            frac = i / self.y_ticks
            yval = y_min + frac * (y_max - y_min)
            py = self.sy(yval, y_min, y_max)
            parts.append(
                f'<line x1="{left}" y1="{py:.1f}" x2="{right}" y2="{py:.1f}" '
                f'stroke="{c_grid}" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{left - 8}" y="{py + 4:.1f}" font-size="10" text-anchor="end" '
                f'fill="{c_muted}">{_tick(yval)}</text>'
            )

        # x ticks
        for i in range(self.x_ticks + 1):
            frac = i / self.x_ticks
            xval = x_min + frac * (x_max - x_min)
            px = self.sx(xval, x_min, x_max)
            parts.append(
                f'<text x="{px:.1f}" y="{bottom + 18}" font-size="10" text-anchor="middle" '
                f'fill="{c_muted}">{_tick(xval)}</text>'
            )

        # axes
        parts.append(
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" '
            f'stroke="{c_axis}" stroke-width="1"/>'
        )
        parts.append(
            f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" '
            f'stroke="{c_axis}" stroke-width="1"/>'
        )

        # reference lines (thresholds, zero)
        for ref in self.ref_lines:
            y = ref["y"]
            if not (y_min <= y <= y_max):
                continue
            color = ref.get("color") or c_bad
            label = ref.get("label")
            py = self.sy(y, y_min, y_max)
            parts.append(
                f'<line x1="{left}" y1="{py:.1f}" x2="{right}" y2="{py:.1f}" '
                f'stroke="{color}" stroke-width="1.2" stroke-dasharray="5 4"/>'
            )
            if label:
                parts.append(
                    f'<text x="{right - 4}" y="{py - 5:.1f}" font-size="10" '
                    f'text-anchor="end" fill="{color}">{_esc(label)}</text>'
                )

        # series
        for s in self.series:
            if not s.points:
                continue
            pieces = []
            for i, (x, y) in enumerate(s.points):
                cmd = "M" if i == 0 else "L"
                pieces.append(
                    f'{cmd}{self.sx(x, x_min, x_max):.1f},{self.sy(y, y_min, y_max):.1f}'
                )
            d = " ".join(pieces)
            dash = ' stroke-dasharray="6 4"' if s.dashed else ""
            parts.append(
                f'<path d="{d}" fill="none" stroke="{s.color}" stroke-width="{s.width}" '
                f'stroke-linejoin="round" stroke-linecap="round"{dash}/>'
            )

        # annotations
        for ann in self.annotations:
            color = ann.get("color") or c_text
            px = self.sx(ann["x"], x_min, x_max)
            py = self.sy(ann["y"], y_min, y_max)
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{color}"/>')
            text = ann.get("text")
            if text:
                parts.append(
                    f'<text x="{px + 8:.1f}" y="{py - 8:.1f}" font-size="10" '
                    f'fill="{color}">{_esc(text)}</text>'
                )

        # legend, to the right of the plot
        if self.show_legend and self.series:
            ly = top + 4
            for s in self.series:
                dash = ' stroke-dasharray="6 4"' if s.dashed else ""
                parts.append(
                    f'<line x1="{right + 10}" y1="{ly}" x2="{right + 28}" y2="{ly}" '
                    f'stroke="{s.color}" stroke-width="{s.width}"{dash}/>'
                )
                parts.append(
                    f'<text x="{right + 33}" y="{ly + 4}" font-size="10" '
                    f'fill="{c_text}">{_esc(s.label)}</text>'
                )
                ly += 18

        # axis labels
        if self.x_label:
            mid = (left + right) / 2
            parts.append(
                f'<text x="{mid}" y="{self.height - 8}" font-size="11" '
                f'text-anchor="middle" fill="{c_muted}">{_esc(self.x_label)}</text>'
            )
        if self.y_label:
            mid_y = (top + bottom) / 2
            parts.append(
                f'<text x="14" y="{mid_y}" font-size="11" text-anchor="middle" '
                f'fill="{c_muted}" transform="rotate(-90 14 {mid_y})">'
                f"{_esc(self.y_label)}</text>"
            )

        parts.append("</svg>")
        return "".join(parts)


def interval_chart(
    rows: list[dict],
    title: str,
    x_label: str,
    ref_lines: list[dict] | None = None,
    width: int = 720,
    methods: list[tuple[str, str, str]] | None = None,
) -> str:
    """Horizontal interval plot: one row per contrast, a line for each interval method.

    ``rows`` items carry: label, estimate, wald=(lo,hi), and optionally wilson/boot.
    A method the data does not have (Wilson on a mean difference) is simply not drawn
    and not listed in the legend.

    ``methods`` overrides the default Wald/Wilson/Bootstrap triple, for charts that
    compare something else (raw versus variance-reduced, say).
    """
    if not rows:
        return "<p>No data.</p>"

    c_text = PALETTE["text"]
    c_muted = PALETTE["muted"]
    c_grid = PALETTE["grid"]
    c_bad = PALETTE["bad"]

    row_h = 34
    height = 46 + row_h * len(rows) + 28
    pad_left = 150
    pad_right = 96
    left, right = pad_left, width - pad_right

    vals = [v for r in rows for v in _all_bounds(r)]
    lo, hi = min(vals), max(vals)
    for r in ref_lines or []:
        lo, hi = min(lo, r["y"]), max(hi, r["y"])
    span = hi - lo or 1
    lo, hi = lo - span * 0.08, hi + span * 0.08

    def X(v: float) -> float:
        return left + (v - lo) / (hi - lo) * (right - left)

    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="100%" role="img" aria-label="{_esc(title)}" '
            f'style="max-width:{width}px;font-family:{FONT}">'
        ),
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        (
            f'<text x="{left}" y="20" font-size="13" font-weight="600" '
            f'fill="{c_text}">{_esc(title)}</text>'
        ),
    ]

    # method legend, right-aligned on the title line so it never collides with the plot
    if methods is None:
        methods = [
            ("wald", PALETTE["control"], "Wald"),
            ("wilson", PALETTE["mens"], "Wilson"),
            ("boot", PALETTE["income"], "Bootstrap"),
        ]
    active = [(k, c, nm) for k, c, nm in methods if any(r.get(k) for r in rows)]
    lx = right
    for _key, color, name in reversed(active):
        lx -= 6 * len(name)
        parts.append(f'<text x="{lx}" y="20" font-size="9.5" fill="{c_muted}">{name}</text>')
        lx -= 20
        parts.append(
            f'<line x1="{lx}" y1="16.5" x2="{lx + 15}" y2="16.5" stroke="{color}" '
            f'stroke-width="2.4"/>'
        )
        lx -= 12

    # gridlines
    for i in range(5):
        v = lo + (hi - lo) * i / 4
        x = X(v)
        parts.append(
            f'<line x1="{x:.1f}" y1="32" x2="{x:.1f}" y2="{height - 30}" stroke="{c_grid}"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - 14}" font-size="9" text-anchor="middle" '
            f'fill="{c_muted}">{_tick(v)}</text>'
        )

    for r in ref_lines or []:
        color = r.get("color") or c_bad
        label = r.get("label")
        x = X(r["y"])
        parts.append(
            f'<line x1="{x:.1f}" y1="32" x2="{x:.1f}" y2="{height - 30}" '
            f'stroke="{color}" stroke-dasharray="5 4"/>'
        )
        if label:
            parts.append(
                f'<text x="{x + 4:.1f}" y="44" font-size="9" fill="{color}">{_esc(label)}</text>'
            )

    # each method's interval, offset vertically so each stays visible
    own_colors = [PALETTE["control"], PALETTE["mens"], PALETTE["income"]]
    active_keys = [k for k, _c, _n in active]
    offsets = [
        (-5, k, color)
        for k, color in zip(active_keys, own_colors)
    ]

    for i, r in enumerate(rows):
        y = 50 + i * row_h
        label = _esc(_shorten(r["label"], 30))
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" font-size="10" text-anchor="end" '
            f'fill="{c_text}">{label}</text>'
        )
        for dy, key, color in offsets:
            interval = r.get(key)
            if not interval:
                continue
            a, b = interval
            yy = y + dy
            x1, x2 = X(a), X(b)
            parts.append(
                f'<line x1="{x1:.1f}" y1="{yy:.1f}" x2="{x2:.1f}" y2="{yy:.1f}" '
                f'stroke="{color}" stroke-width="2"/>'
            )
            for xx in (x1, x2):
                parts.append(
                    f'<line x1="{xx:.1f}" y1="{yy - 3:.1f}" x2="{xx:.1f}" y2="{yy + 3:.1f}" '
                    f'stroke="{color}" stroke-width="2"/>'
                )
        xe = X(r["estimate"])
        parts.append(f'<circle cx="{xe:.1f}" cy="{y:.1f}" r="2.6" fill="{c_text}"/>')

    if x_label:
        mid = (left + right) / 2
        parts.append(
            f'<text x="{mid}" y="{height - 2}" font-size="10" text-anchor="middle" '
            f'fill="{c_muted}">{_esc(x_label)}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def _all_bounds(row: dict) -> list[float]:
    vals = [row["estimate"]]
    for key in ("wald", "wilson", "boot"):
        if row.get(key):
            vals.extend(row[key])
    return vals


def _esc(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _tick(v: float) -> str:
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    if abs(v) >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def _shorten(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"