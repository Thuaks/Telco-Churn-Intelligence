"""Synthetic retention offers and the recommender.

Every cost, save rate and eligibility rule here is an ASSUMPTION made up for
this project. None of them are Safaricom products, prices or measured results.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .business import customer_value
from .config import Economics

MAX_SAVE_RATE = 0.50
NO_OFFER = "No offer"


@dataclass(frozen=True)
class Offer:
    name: str
    base_save_rate: float
    flat_cost_kes: float
    spend_share_cost: float            # extra cost as a share of monthly spend
    eligible: Callable[[pd.DataFrame], pd.Series]
    drivers: tuple                     # churn drivers this offer speaks to
    sms: str

    def cost(self, spend: np.ndarray) -> np.ndarray:
        return self.flat_cost_kes + self.spend_share_cost * spend


def _mobile(d):
    return d.plan_type != "Home Fibre"


CATALOGUE = [
    Offer("Data bundle boost", 0.22, 150, 0.0,
          lambda d: _mobile(d) & (d.handset == "Smartphone"),
          ("spend_change_pct_3m", "competitor_promo_exposure", "data_gb"),
          "We value you! Enjoy a bonus data bundle this week. Reply YES to activate."),
    Offer("Airtime top-up bonus", 0.18, 100, 0.0,
          lambda d: d.plan_type == "Prepaid",
          ("dual_sim", "competitor_promo_exposure", "days_since_last_activity"),
          "Top up this week and get bonus airtime on us. Reply YES to opt in."),
    Offer("Triple Bonga points", 0.12, 60, 0.0,
          _mobile,
          ("tenure_months", "offers_accepted_90d", "mpesa_txn_30d"),
          "Thank you for staying with us. Earn triple Bonga points for 30 days."),
    Offer("Okoa Jahazi fee waiver", 0.12, 50, 0.0,
          lambda d: (d.plan_type == "Prepaid") & (d.okoa_jahazi_uses_90d >= 1),
          ("okoa_jahazi_uses_90d",),
          "Your next Okoa Jahazi comes with no service fee. Valid for 14 days."),
    Offer("Network quality callback", 0.20, 250, 0.0,
          lambda d: (d.dropped_call_rate_pct > 3) | (d.support_calls_90d >= 2),
          ("dropped_call_rate_pct", "support_calls_90d"),
          "Sorry for any trouble on our network. Reply YES and a specialist will call you."),
    Offer("Loyalty bill discount", 0.28, 100, 0.15,
          lambda d: d.plan_type == "Postpaid",
          ("spend_change_pct_3m", "competitor_promo_exposure", "tenure_months"),
          "A loyalty discount is waiting on your next bill. Reply YES to claim it."),
    Offer("Home Fibre speed upgrade", 0.25, 300, 0.05,
          lambda d: d.plan_type == "Home Fibre",
          ("days_since_last_activity", "support_calls_90d", "spend_change_pct_3m"),
          "Enjoy a free speed upgrade on your Home Fibre for one month. Reply YES."),
]


def affinity(contrib: pd.DataFrame, offer: Offer) -> np.ndarray:
    """Share (0-1) of a customer's risk-raising SHAP that the offer addresses."""
    up = contrib.clip(lower=0)
    total = up.sum(axis=1).to_numpy()
    hit = up[list(offer.drivers)].sum(axis=1).to_numpy()
    return np.divide(hit, total, out=np.zeros_like(hit), where=total > 0)


def evaluate(df, p, contrib, econ: Economics, personalise: bool = True):
    """(net, save_rate, cost) matrices, customers x offers. Ineligible = -inf net.
    personalise=False gives every customer the offer's base save rate."""
    spend = df["monthly_spend_kes"].to_numpy(dtype=float)
    value = customer_value(spend, econ)
    net, save, cost = [], [], []
    for offer in CATALOGUE:
        s = np.full(len(df), offer.base_save_rate)
        if personalise:
            s = np.minimum(s * (0.7 + affinity(contrib, offer)), MAX_SAVE_RATE)
        c = offer.cost(spend)
        n = np.where(offer.eligible(df).to_numpy(), np.asarray(p) * s * value - c, -np.inf)
        net.append(n), save.append(s), cost.append(c)
    return np.column_stack(net), np.column_stack(save), np.column_stack(cost)


def recommend(df, p, contrib, econ: Economics, personalise: bool = True) -> pd.DataFrame:
    """The eligible offer with the highest positive expected net value, if any."""
    net, save, cost = evaluate(df, p, contrib, econ, personalise)
    best = net.argmax(axis=1)
    rows = np.arange(len(df))
    send = net[rows, best] > 0
    names = np.array([o.name for o in CATALOGUE])
    return pd.DataFrame({
        "offer": np.where(send, names[best], NO_OFFER),
        "offer_cost_kes": np.where(send, cost[rows, best], 0.0),
        "save_rate": np.where(send, save[rows, best], 0.0),
        "expected_net_value_kes": np.where(send, net[rows, best], 0.0),
    }, index=df.index)


def within_budget(plan: pd.DataFrame, budget_kes: float) -> pd.Series:
    """Greedy choice: best expected return per shilling first."""
    sends = plan[plan.offer != NO_OFFER]
    order = (sends.expected_net_value_kes / sends.offer_cost_kes).sort_values(
        ascending=False, kind="stable").index
    chosen = order[sends.loc[order, "offer_cost_kes"].cumsum() <= budget_kes]
    return pd.Series(plan.index.isin(chosen), index=plan.index)


def realised(y, plan: pd.DataFrame, spend, econ: Economics) -> dict:
    """Outcome using who actually churned, with the assumed save rates."""
    y = np.asarray(y)
    saved = (y * plan.save_rate.to_numpy() * customer_value(spend, econ)).sum()
    cost = plan.offer_cost_kes.sum()
    return {"contacted": int((plan.offer != NO_OFFER).sum()),
            "cost_kes": float(cost), "net_value_kes": float(saved - cost)}
