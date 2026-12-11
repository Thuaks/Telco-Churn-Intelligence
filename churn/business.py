"""Turning probabilities into money: who is worth contacting?"""
import numpy as np
import pandas as pd

from .config import Economics


def customer_value(spend: np.ndarray, econ: Economics) -> np.ndarray:
    return np.asarray(spend, dtype=float) * econ.gross_margin * econ.horizon_months


def break_even_probability(spend, econ: Economics) -> np.ndarray:
    """Contact when p * save_rate * value > offer cost, i.e. p above this."""
    return np.minimum(econ.offer_cost_kes / (econ.save_rate * customer_value(spend, econ)), 1.0)


def expected_net_value(p, spend, econ: Economics) -> np.ndarray:
    return np.asarray(p) * econ.save_rate * customer_value(spend, econ) - econ.offer_cost_kes


def campaign_result(y, contact, spend, econ: Economics) -> dict:
    """Outcome using what actually happened (y) and the assumed save rate."""
    y, contact = np.asarray(y), np.asarray(contact, dtype=bool)
    saved = (y * contact * econ.save_rate * customer_value(spend, econ)).sum()
    cost = contact.sum() * econ.offer_cost_kes
    churners = y.sum()
    return {
        "contacted": int(contact.sum()),
        "churners_reached": int((contact & (y == 1)).sum()),
        "recall": float((contact & (y == 1)).sum() / churners) if churners else 0.0,
        "precision": float(y[contact].mean()) if contact.any() else 0.0,
        "cost_kes": float(cost),
        "net_value_kes": float(saved - cost),
    }


def best_global_threshold(y, p, spend, econ: Economics) -> float:
    grid = np.round(np.arange(0.02, 0.81, 0.01), 2)
    net = [campaign_result(y, p >= t, spend, econ)["net_value_kes"] for t in grid]
    return float(grid[int(np.argmax(net))])


def compare_policies(y, p, spend, econ: Economics, global_t: float) -> pd.DataFrame:
    n = len(y)
    policies = {
        "Contact nobody": np.zeros(n, bool),
        "Contact everyone": np.ones(n, bool),
        "Probability >= 0.50": p >= 0.50,
        f"Best single threshold ({global_t:.2f})": p >= global_t,
        "Per-customer break-even": p > break_even_probability(spend, econ),
    }
    return pd.DataFrame([{"policy": k, **campaign_result(y, v, spend, econ)}
                         for k, v in policies.items()])
