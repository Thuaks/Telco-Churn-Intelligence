"""Customer lifetime value (CLV): discounted margin we expect to keep."""
import numpy as np

from .config import Economics, Lifetime


def lifetime_value(spend, p_90d, econ: Economics, life: Lifetime) -> np.ndarray:
    """Assumes the 90-day churn risk stays constant, so monthly retention is
    (1 - p) ** (1/3). Real risk changes with tenure; this is a simplification."""
    margin = np.asarray(spend, dtype=float) * econ.gross_margin
    retention = (1 - np.clip(np.asarray(p_90d, dtype=float), 0, 1)) ** (1 / 3)
    t = np.arange(1, life.months + 1)
    survive = retention[:, None] ** t
    discount = (1 + life.monthly_discount) ** -t
    return margin * (survive * discount).sum(axis=1)


def priority_group(potential, p_90d, life: Lifetime) -> np.ndarray:
    """`potential` is lifetime value if the customer stays. Ranking on risk-adjusted
    CLV would push risky customers out of the high-value group by construction."""
    high_value = potential >= np.quantile(potential, life.high_value_quantile)
    high_risk = np.asarray(p_90d) >= life.high_risk_probability
    return np.select(
        [high_value & high_risk, high_value, high_risk],
        ["Protect now", "Keep close", "At risk"], default="Maintain")
