"""Interval estimation, bootstrap and multiplicity control.

The house rule for this project: every reported effect carries an interval, and the
interval's method is stated. Three intervals are computed for each comparison so
that where they disagree is visible rather than hidden:

  * Wald            -- normal approximation, the default in most packages.
  * Wilson/Newcombe -- score-based, stays inside [0, 1] and behaves near 0/100%.
  * Bootstrap       -- percentile, stratified within arm, seeded.

Wald fails silently on rare cells: with 0-3 events in a cell it produces negative
lower bounds and, at exactly zero events, a zero-width interval that claims perfect
certainty. Wilson and the bootstrap do not. See docs/02-methodology.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .ingest import CONTROL
from .metrics import ArmSummary, summarise_arm

Z_95 = float(stats.norm.ppf(0.975))


@dataclass(frozen=True)
class Effect:
    """One contrast (arm vs arm) on one metric, with all three intervals."""

    arm: str
    reference: str
    metric: str
    estimate: float
    se: float
    wald_lo: float
    wald_hi: float
    wilson_lo: float | None
    wilson_hi: float | None
    boot_lo: float | None
    boot_hi: float | None
    boot_mean: float | None
    p_value: float
    method: str

    @property
    def label(self) -> str:
        return f"{self.arm} vs {self.reference} / {self.metric}"

    @property
    def boot_bias(self) -> float | None:
        if self.boot_mean is None:
            return None
        return self.boot_mean - self.estimate


def _counts(summary: ArmSummary) -> tuple[int, int]:
    """(events, n) for conversion; callers use visits/conversions explicitly."""
    return summary.conversions, summary.n


def wald_proportion(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    p = k / n
    se = np.sqrt(p * (1 - p) / n)
    return p - z * se, p + z * se


def wilson_proportion(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval; always inside [0, 1], sane at 0 and n events."""
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def newcombe_hybrid(
    k1: int, n1: int, k2: int, n2: int, z: float = Z_95
) -> tuple[float, float]:
    """Newcombe's hybrid score interval for a difference of proportions.

    Uses Wilson intervals for each arm, so it inherits their behaviour in rare cells
    where the Wald difference interval goes negative or collapses.
    """
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_proportion(k1, n1, z)
    l2, u2 = wilson_proportion(k2, n2, z)
    d = p1 - p2
    lo = d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return lo, hi


def welch_diff(mean1: float, var1: float, n1: int, mean2: float, var2: float, n2: int) -> tuple[float, float]:
    """Difference in means with the Welch standard error (unequal variances)."""
    est = mean1 - mean2
    se = np.sqrt(var1 / n1 + var2 / n2)
    return est, se


def bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20260922,
    alpha: float = 0.05,
    chunk: int = 100,
) -> tuple[float, float, float]:
    """Percentile bootstrap for a difference in means, resampling within each side.

    Stratified by construction: each side is resampled separately, which respects
    the experiment's assignment mechanism.

    Resampling is done in chunks. Drawing all 1,000 x 21,307 indices at once needs
    roughly 340 MB for a two-arm comparison, which is not acceptable on a laptop or in
    CI; chunking keeps peak memory at a few megabytes.

    Each arm has its own generator. With a single shared generator the two draws
    interleave differently for different chunk sizes, so chunked and unchunked
    intervals differ; two generators keep the result independent of the chunk size,
    which a test asserts.

    Note on the generator: numpy's default_rng is used deliberately. A hand-rolled
    32-bit LCG overflows in float arithmetic and produces intervals that do not even
    contain the point estimate. This function is covered by a test asserting the
    interval brackets the observed difference.
    """
    rng_a = np.random.default_rng(seed)
    rng_b = np.random.default_rng(seed + 1)
    na, nb = len(a), len(b)
    means_a = np.empty(n_boot)
    means_b = np.empty(n_boot)

    done = 0
    while done < n_boot:
        size = min(chunk, n_boot - done)
        ia = rng_a.integers(0, na, size=(size, na))
        ib = rng_b.integers(0, nb, size=(size, nb))
        means_a[done : done + size] = a[ia].mean(axis=1)
        means_b[done : done + size] = b[ib].mean(axis=1)
        done += size

    diffs = means_a - means_b
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), float(diffs.mean())


def compare(
    df,
    arm: str,
    reference: str = CONTROL,
    metric: str = "conversion",
    n_boot: int = 1000,
    seed: int = 20260922,
) -> Effect:
    """One contrast with Wald, Wilson/Newcombe and bootstrap intervals."""
    from .metrics import outcome_vector  # local import avoids a cycle at module load

    sa = summarise_arm(df, arm)
    sb = summarise_arm(df, reference)

    if metric == "spend":
        est, se = welch_diff(sa.revenue_mean, sa.revenue_var, sa.n, sb.revenue_mean, sb.revenue_var, sb.n)
        w_lo, w_hi = est - Z_95 * se, est + Z_95 * se
        wil_lo = wil_hi = None
        method = "welch"
        z = est / se if se > 0 else float("nan")
        p = float(2 * (1 - stats.norm.cdf(abs(z)))) if se > 0 else float("nan")
    elif metric in ("visit", "conversion"):
        k_a, k_b = (sa.visits, sb.visits) if metric == "visit" else (sa.conversions, sb.conversions)
        p_a, p_b = k_a / sa.n, k_b / sb.n
        est = p_a - p_b
        se = float(np.sqrt(p_a * (1 - p_a) / sa.n + p_b * (1 - p_b) / sb.n))
        w_lo, w_hi = est - Z_95 * se, est + Z_95 * se
        wil_lo, wil_hi = newcombe_hybrid(k_a, sa.n, k_b, sb.n)
        method = "newcombe"
        z = est / se if se > 0 else float("nan")
        p = float(2 * (1 - stats.norm.cdf(abs(z)))) if se > 0 else float("nan")
    else:
        raise ValueError(f"Unknown metric {metric!r}")

    a_vec = outcome_vector(df, arm, metric)
    b_vec = outcome_vector(df, reference, metric)
    b_lo, b_hi, b_mean = bootstrap_diff(a_vec, b_vec, n_boot=n_boot, seed=seed)

    return Effect(
        arm=arm,
        reference=reference,
        metric=metric,
        estimate=float(est),
        se=float(se),
        wald_lo=float(w_lo),
        wald_hi=float(w_hi),
        wilson_lo=None if wil_lo is None else float(wil_lo),
        wilson_hi=None if wil_hi is None else float(wil_hi),
        boot_lo=b_lo,
        boot_hi=b_hi,
        boot_mean=b_mean,
        p_value=p,
        method=method,
    )


def multiplicity_table(effects: list[Effect], alpha: float = 0.05) -> list[dict]:
    """Attach Holm decisions to a family of effects, in input order."""
    from .multiplicity import holm_adjust

    adjusted = holm_adjust([e.p_value for e in effects], alpha=alpha)
    rows = []
    for eff, adj in zip(effects, adjusted):
        rows.append(
            {
                "contrast": f"{eff.arm} vs {eff.reference}",
                "metric": eff.metric,
                "estimate": eff.estimate,
                "p_value": eff.p_value,
                "rank": adj["rank"],
                "threshold": adj["threshold"],
                "significant_raw": adj["significant_raw"],
                "significant_holm": adj["significant_holm"],
            }
        )
    return sorted(rows, key=lambda r: r["rank"])