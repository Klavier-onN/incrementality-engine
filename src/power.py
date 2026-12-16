"""Power, minimum detectable effect, and the business threshold.

The point of this module is to answer two questions business people actually ask:

  1. "The experiment had N customers -- what is the smallest effect it could have
     detected?" If the MDE is larger than the effect that would justify the campaign,
     the experiment was never able to answer the question.
  2. "How big an effect do we need before sending the e-mail pays for itself?" That is
     a cost structure question, not a statistical one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Economics:
    """The cost structure of the decision.

    Defaults model a coupon programme: a coupon costs ``contact_cost`` to give out and
    the campaign only pays for itself if it causes at least ``contact_cost / margin``
    incremental conversions per contact.
    """

    margin_per_conversion: float = 60.0
    contact_cost: float = 20.0

    @property
    def breakeven_uplift(self) -> float:
        """Incremental conversions per contact needed to break even (a proportion)."""
        if self.margin_per_conversion <= 0:
            raise ValueError("margin_per_conversion must be positive")
        return self.contact_cost / self.margin_per_conversion

    @property
    def breakeven_uplift_pct(self) -> float:
        return 100 * self.breakeven_uplift


def z_power(power: float = 0.80) -> float:
    return float(stats.norm.ppf(power))


def mde_proportion(
    p1: float, p2: float, n1: int, n2: int, alpha: float = 0.05, power: float = 0.80
) -> float:
    """Minimum detectable difference between two proportions.

    Standard two-sided normal approximation:
        MDE = (z_{1-alpha/2} + z_{power}) * sqrt(p1(1-p1)/n1 + p2(1-p2)/n2)
    """
    z_a = float(stats.norm.ppf(1 - alpha / 2))
    z_b = z_power(power)
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return float((z_a + z_b) * se)


def mde_means(
    sd1: float, sd2: float, n1: int, n2: int, alpha: float = 0.05, power: float = 0.80
) -> float:
    """Minimum detectable difference between two means, from their standard deviations."""
    z_a = float(stats.norm.ppf(1 - alpha / 2))
    z_b = z_power(power)
    se = np.sqrt(sd1**2 / n1 + sd2**2 / n2)
    return float((z_a + z_b) * se)


def required_n_proportion(
    p1: float, p2: float, alpha: float = 0.05, power: float = 0.80
) -> int:
    """Per-arm sample size to detect the difference between p1 and p2."""
    z_a = float(stats.norm.ppf(1 - alpha / 2))
    z_b = z_power(power)
    p_bar = (p1 + p2) / 2
    num = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / (p1 - p2) ** 2))


def power_curve(
    p_control: float, deltas: np.ndarray, n_per_arm: int, alpha: float = 0.05
) -> list[dict]:
    """Power for a grid of candidate effects at a fixed sample size."""
    z_a = float(stats.norm.ppf(1 - alpha / 2))
    out = []
    for delta in deltas:
        p_treat = p_control + delta
        if not 0 < p_treat < 1:
            continue
        se_null = np.sqrt(2 * p_control * (1 - p_control) / n_per_arm)
        se_alt = np.sqrt(
            p_control * (1 - p_control) / n_per_arm + p_treat * (1 - p_treat) / n_per_arm
        )
        # two-sided power: reject if the statistic exceeds the upper or lower critical value
        power = float(
            1 - stats.norm.cdf(z_a - delta / se_alt) + stats.norm.cdf(-z_a - delta / se_alt)
        )
        out.append({"delta": float(delta), "power": power, "se_null": float(se_null)})
    return out


def assess(estimate: float, mde: float, economics: Economics) -> dict:
    """Is the observed effect (a) detectable and (b) worth acting on?"""
    detectable = abs(estimate) >= mde
    worth_it = estimate >= economics.breakeven_uplift
    return {
        "estimate": estimate,
        "mde": mde,
        "breakeven": economics.breakeven_uplift,
        "detectable": bool(detectable),
        "worth_it": bool(worth_it),
        "note": _verdict(detectable, worth_it, estimate, economics),
    }


def _verdict(detectable: bool, worth_it: bool, estimate: float, econ: Economics) -> str:
    if worth_it and detectable:
        return (
            "Effect is larger than the break-even threshold and larger than the MDE: "
            "actionable as measured."
        )
    if worth_it and not detectable:
        return (
            "Effect exceeds the break-even threshold but is below the MDE: the "
            "experiment cannot distinguish it from noise. Do not act on this number."
        )
    if detectable and not worth_it:
        return (
            "Effect is precisely estimated but below the break-even threshold: the "
            "campaign is real but does not pay for itself."
        )
    return (
        "Effect is neither distinguishable from zero nor above break-even: no case "
        "for the campaign at this cost structure."
    )