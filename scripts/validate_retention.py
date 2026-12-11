"""
scripts/validate_retention.py
Checks segments, lifetime values and offer recommendations.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import churn  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from churn import config as C, data, lifetime, offers  # noqa: E402

failures: list[str] = []


def check(ok: bool, msg: str) -> None:
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        failures.append(msg)


def main() -> None:
    if not C.PLAN_CSV.exists():
        print(f"Missing {C.PLAN_CSV}. Run scripts/build_retention.py first.")
        sys.exit(2)
    df = data.load_customers()
    plan = pd.read_csv(C.PLAN_CSV, encoding="utf-8", keep_default_na=False)

    check(len(plan) == len(df) and (plan[C.ID_COL] == df[C.ID_COL]).all(),
          "one row per customer, in the same order")
    check(plan.segment.nunique() >= 3, f"{plan.segment.nunique()} distinct segments")
    check(plan.segment.value_counts(normalize=True).min() >= 0.05, "no segment under 5% of customers")

    for offer in offers.CATALOGUE:
        sent = df[(plan.offer == offer.name).to_numpy()]
        check(bool(offer.eligible(sent).all()), f"only eligible customers get: {offer.name}")
        check(len(offer.sms) <= 160, f"SMS fits one message: {offer.name}")

    sent = plan.offer != offers.NO_OFFER
    check(bool((plan.expected_net_value_kes[sent] >= 0).all()), "no offer is expected to lose money")
    check(bool((plan.offer_cost_kes[~sent] == 0).all() and (plan.sms[~sent] == "").all()),
          "no cost or SMS without an offer")
    check(plan.save_rate.between(0, offers.MAX_SAVE_RATE).all(), "save rates within the cap")

    econ, life = C.Economics(), C.Lifetime()
    low, high = lifetime.lifetime_value([1000, 1000], [0.05, 0.60], econ, life)
    check(low > high, "higher churn risk means lower lifetime value")
    check(bool((plan.clv_kes > 0).all() and (plan.value_at_risk_kes >= 0).all()),
          "lifetime value and value at risk are sensible")

    budget = float(plan.offer_cost_kes.sum()) * 0.25
    pick = offers.within_budget(plan, budget)
    check(plan.offer_cost_kes[pick].sum() <= budget + 1e-6, "budgeted campaign stays within budget")
    ratio = plan.expected_net_value_kes / plan.offer_cost_kes.replace(0, np.nan)
    check(ratio[pick].min() >= ratio[sent & ~pick].max() - 1e-9, "budget goes to the best returns first")

    print()
    if failures:
        print(f"{len(failures)} check(s) failed.")
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
