"""Holm-Bonferroni step-down multiplicity control.

With 3 pairwise arm contrasts x 3 metrics there are 9 tests in one family. At
alpha = 0.05 the expected number of false positives is 0.45, which is not negligible
for a decision that commits budget. Holm is used rather than Bonferroni because it
is uniformly more powerful while still controlling the family-wise error rate at or
below alpha, and it makes no independence assumption.
"""

from __future__ import annotations


def holm_adjust(p_values: list[float], alpha: float = 0.05) -> list[dict]:
    """Holm step-down. Returns decisions in the *input* order.

    Each entry carries its rank, the threshold it was compared against, and both the
    raw and Holm-adjusted decision, so the report can show what correction changed.
    """
    m = len(p_values)
    if m == 0:
        return []

    order = sorted(range(m), key=lambda i: p_values[i])
    out: list[dict] = [dict() for _ in range(m)]
    still_rejecting = True

    for rank, idx in enumerate(order):
        threshold = alpha / (m - rank)
        passed = p_values[idx] < threshold
        # Holm stops rejecting as soon as one test fails
        significant_holm = still_rejecting and passed
        if not passed:
            still_rejecting = False
        out[idx] = {
            "rank": rank + 1,
            "p_value": float(p_values[idx]),
            "threshold": float(threshold),
            "significant_raw": bool(p_values[idx] < alpha),
            "significant_holm": bool(significant_holm),
        }
    return out