"""
scripts/generate_data.py
Synthetic customer base for a Kenyan mobile operator (Safaricom-inspired).

All data here is SYNTHETIC. It contains no real customer records and is not
Safaricom data. Product names (M-Pesa, Okoa Jahazi, Bonga Points) appear only
to make the feature set recognisable in a Kenyan telco context.

Design notes
------------
* The label is "churned within the next 90 days" and is drawn from a
  hand-built risk function. That function is deliberately NON-linear
  (threshold effects, interactions, a hidden price-sensitivity variable) so
  tree models have something real to find. It is still hand-built, so model
  scores measure how well a model recovers THIS generator, not how it would
  perform on real subscriber data.
* The intercept is calibrated by bisection so overall churn hits
  --target-churn.
* Features are measured at the snapshot date and the label looks forward; no
  feature is derived from the label.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "processed" / "customers.csv"

REGIONS = {
    "Nairobi": 0.30, "Mombasa": 0.10, "Kisumu": 0.07, "Nakuru": 0.08,
    "Eldoret": 0.06, "Central": 0.14, "Western": 0.09, "Eastern": 0.13,
    "North Eastern": 0.03,
}
URBAN = {"Nairobi", "Mombasa", "Kisumu", "Nakuru", "Eldoret"}

# Scales the whole risk signal relative to unobservable noise. Higher = churn
# is more predictable from the features. Chosen by sweep (see docs/data_dictionary.md).
SIGNAL_SCALE = 1.5


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_intercept(z: np.ndarray, target: float) -> float:
    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _sigmoid(z + mid).mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def generate(n: int = 20_000, seed: int = 42, target_churn: float = 0.14,
             return_prob: bool = False):
    """Returns the customer DataFrame. With return_prob=True also returns the
    true churn probability per customer (for diagnostics only — never exported
    to the CSV, since it would leak the label)."""
    rng = np.random.default_rng(seed)

    # ── Demographics & plan ────────────────────────────────────────────────
    names = list(REGIONS)
    probs = np.array(list(REGIONS.values()))
    region = rng.choice(names, n, p=probs / probs.sum())
    urban = np.isin(region, list(URBAN))
    age = np.clip(rng.normal(32, 10, n), 18, 70).round().astype(int)
    plan = rng.choice(["Prepaid", "Postpaid", "Home Fibre"], n, p=[0.82, 0.10, 0.08])
    is_prepaid = plan == "Prepaid"
    smartphone = rng.random(n) < np.clip(0.85 - 0.012 * (age - 18) + 0.05 * urban, 0.25, 0.92)
    tenure = np.clip(rng.gamma(2.0, 20.0, n), 1, 120).round().astype(int)

    # ── Hidden drivers (never exported) ────────────────────────────────────
    engagement = rng.normal(0, 1, n)
    price_sens = rng.beta(2, 3, n)

    # ── Spend & usage ──────────────────────────────────────────────────────
    base_spend = np.select([plan == "Prepaid", plan == "Postpaid"], [600, 2600], default=3800)
    monthly_spend = np.clip(base_spend * np.exp(0.40 * engagement + rng.normal(0, 0.25, n)), 50, 60_000).round(0)

    data_base = np.select([plan == "Home Fibre", smartphone], [180.0, 6.0], default=0.4)
    data_gb = np.clip(data_base * np.exp(0.5 * engagement + rng.normal(0, 0.4, n)), 0.05, 800).round(2)
    voice_min = np.clip(rng.gamma(2.5, 70, n) * np.exp(0.25 * engagement), 0, 3000).round(0)

    mpesa_txn = rng.poisson(np.exp(2.1 + 0.35 * engagement + 0.15 * smartphone + 0.10 * urban))
    mpesa_value = (mpesa_txn * rng.lognormal(np.log(900), 0.5, n)).round(0)

    topups = np.where(is_prepaid, rng.poisson(np.exp(1.1 + 0.3 * engagement)), 1)
    app_logins = np.where(smartphone, rng.poisson(np.exp(1.0 + 0.5 * engagement)), 0)

    lapsed = rng.random(n) < 0.04
    days_since = rng.exponential(np.exp(1.2 - 0.5 * engagement)) + lapsed * rng.exponential(20, n)
    days_since = np.clip(days_since, 0, 90).round().astype(int)

    spend_change = np.clip(rng.normal(-2, 24, n) + 5 * engagement, -90, 150).round(1)

    # ── Service quality & support ──────────────────────────────────────────
    dropped = np.clip(rng.gamma(2.0, np.where(urban, 1.1, 1.8)), 0.1, 15).round(2)
    support_calls = rng.poisson(0.4 + 0.12 * dropped)

    # ── Loyalty, credit & offers ───────────────────────────────────────────
    bonga = np.clip(tenure * monthly_spend / 100 * rng.uniform(0.3, 1.0, n), 0, 200_000).round(0)
    okoa = np.where(is_prepaid, rng.poisson(0.3 + 2.2 * price_sens), 0)
    offers_rec = rng.poisson(2.5, n)
    offers_acc = rng.binomial(offers_rec, np.clip(0.12 + 0.30 * price_sens, 0, 1))

    # ── Competition ────────────────────────────────────────────────────────
    competitor = rng.random(n) < np.where(urban, 0.35, 0.18)
    dual_sim = rng.random(n) < np.where(is_prepaid, 0.30 + 0.20 * (age < 30), 0.10)

    # ── Churn risk (non-linear, hand-built) ────────────────────────────────
    plan_effect = np.select([plan == "Prepaid", plan == "Postpaid"], [0.4, -0.8], default=-1.1)
    z = (
        0.70 * (spend_change < -20)
        + 0.045 * np.minimum(days_since, 45)
        + 0.90 * ((spend_change < -20) & (days_since > 14))   # declining AND going quiet
        - 0.016 * np.minimum(tenure, 60)
        + 0.90 * (tenure < 6)                                  # early-life hazard
        + 0.08 * np.minimum(support_calls, 6) ** 1.5          # convex: repeat callers
        + 0.05 * dropped + 0.50 * (dropped > 5)               # poor-coverage threshold
        + 0.70 * (dual_sim & is_prepaid)                       # SIM-switching is a prepaid habit
        + 1.80 * (competitor * price_sens)                     # promos bite price-sensitive users
        - 0.35 * np.minimum(offers_acc, 3)
        - 0.30 * np.log1p(mpesa_txn)                           # M-Pesa lock-in
        + plan_effect
        + 0.45 * (okoa > 2)                                    # airtime-credit stress
        + 0.35 * ((age < 25) & dual_sim)
    )
    z = SIGNAL_SCALE * z + rng.normal(0, 0.25, n)
    z = z + _calibrate_intercept(z, target_churn)
    prob = _sigmoid(z)
    churn = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"TCI-{i:06d}" for i in range(1, n + 1)],
        "region": region,
        "age": age,
        "plan_type": plan,
        "handset": np.where(smartphone, "Smartphone", "Feature phone"),
        "tenure_months": tenure,
        "monthly_spend_kes": monthly_spend,
        "data_gb": data_gb,
        "voice_minutes": voice_min,
        "mpesa_txn_30d": mpesa_txn,
        "mpesa_value_30d_kes": mpesa_value,
        "topups_30d": topups,
        "days_since_last_activity": days_since,
        "spend_change_pct_3m": spend_change,
        "dropped_call_rate_pct": dropped,
        "support_calls_90d": support_calls,
        "app_logins_30d": app_logins,
        "bonga_points": bonga,
        "okoa_jahazi_uses_90d": okoa,
        "offers_received_90d": offers_rec,
        "offers_accepted_90d": offers_acc,
        "competitor_promo_exposure": competitor.astype(int),
        "dual_sim": dual_sim.astype(int),
        "churned_90d": churn,
    })
    return (df, prob) if return_prob else df


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the synthetic telco customer base.")
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-churn", type=float, default=0.14)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    df = generate(args.n, args.seed, args.target_churn)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"Wrote {len(df):,} customers x {df.shape[1]} columns -> {args.out}")
    print(f"Churn rate: {df['churned_90d'].mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
