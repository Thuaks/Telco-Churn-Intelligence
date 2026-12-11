"""
scripts/build_retention.py
Segments customers, values them, and recommends a retention offer for each.
Needs the model from scripts/train_models.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import churn  # noqa: E402,F401
import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from churn import config as C, data, explain, lifetime, offers, segments  # noqa: E402


def table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join(
        "| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False))


def main() -> None:
    if not C.MODEL_PATH.exists():
        sys.exit("No model found. Run scripts/train_models.py first.")
    bundle = joblib.load(C.MODEL_PATH)
    econ, life = C.Economics(**bundle["economics"]), C.Lifetime()
    df = data.load_customers()
    _, test = data.split(df)
    p = bundle["pipeline"].predict_proba(df[bundle["features"]])[:, 1]

    print("1/3 Segmenting")
    seg = segments.fit(df)
    segment = segments.assign(seg, df)

    print("2/3 Lifetime value")
    spend = df["monthly_spend_kes"]
    clv = lifetime.lifetime_value(spend, p, econ, life)
    potential = lifetime.lifetime_value(spend, 0 * p, econ, life)
    at_risk = potential - clv
    group = lifetime.priority_group(potential, p, life)

    print("3/3 Recommending offers")
    contrib = explain.shap_by_column(bundle["pipeline"], bundle["background"], df[bundle["features"]])
    plan = offers.recommend(df, p, contrib, econ)
    full = pd.concat([pd.DataFrame({
        C.ID_COL: df[C.ID_COL], "segment": segment, "priority_group": group,
        "churn_probability": p.round(4), "clv_kes": clv.round(0),
        "value_at_risk_kes": at_risk.round(0)}), plan.round(4)], axis=1)
    sms = {o.name: o.sms for o in offers.CATALOGUE}
    full["sms"] = full.offer.map(sms).fillna("")
    full.to_csv(C.PLAN_CSV, index=False, encoding="utf-8")
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(seg, C.SEGMENT_MODEL_PATH)

    # ── Summaries ──────────────────────────────────────────────────────────
    profile = (df.assign(segment=segment, p=p, clv=clv).groupby("segment").agg(
        customers=("p", "size"), churn_risk=("p", "mean"), actual_churn=(C.TARGET, "mean"),
        median_spend=("monthly_spend_kes", "median"), median_tenure=("tenure_months", "median"),
        median_clv=("clv", "median")).reset_index().sort_values("customers", ascending=False))
    groups = (full.groupby("priority_group").agg(
        customers=("clv_kes", "size"), value_at_risk_kes=("value_at_risk_kes", "sum"),
        offers_sent=("offer", lambda s: int((s != offers.NO_OFFER).sum()))).reset_index())
    mix = (full[full.offer != offers.NO_OFFER].groupby("offer").agg(
        customers=("offer_cost_kes", "size"), cost_kes=("offer_cost_kes", "sum"),
        expected_net_kes=("expected_net_value_kes", "sum"))
        .reset_index().sort_values("customers", ascending=False))

    # Held-out comparison. Same assumed save rates for every strategy.
    t = test.index
    tdf, tp, tc, y = df.loc[t], p[df.index.get_indexer(t)], contrib.loc[t], test[C.TARGET]
    tspend = tdf["monthly_spend_kes"]
    rows = []
    net, save, cost = offers.evaluate(tdf, tp, tc, econ)
    for j, offer in enumerate(offers.CATALOGUE):
        send = net[:, j] > 0
        one = pd.DataFrame({"offer": [offer.name if s else offers.NO_OFFER for s in send],
                            "offer_cost_kes": cost[:, j] * send, "save_rate": save[:, j] * send})
        rows.append({"strategy": f"Only: {offer.name}", **offers.realised(y, one, tspend, econ)})
    best_single = max(rows, key=lambda r: r["net_value_kes"])
    personal = offers.realised(y, plan.loc[t], tspend, econ)
    flat = offers.recommend(tdf, tp, tc, econ, personalise=False)
    strategies = [{**best_single, "strategy": "Best single offer (" + best_single["strategy"][6:] + ")"},
                  {"strategy": "Recommender, no reason-matching", **offers.realised(y, flat, tspend, econ)},
                  {"strategy": "Recommender", **personal}]

    total_cost = float(plan.offer_cost_kes.sum())
    budgets = []
    for share in (0.10, 0.25, 0.50, 1.00):
        pick = offers.within_budget(plan, total_cost * share + 1e-6)
        budgets.append({"budget_kes": round(total_cost * share), "contacted": int(pick.sum()),
                        "expected_net_kes": round(float(plan.expected_net_value_kes[pick].sum()))})

    C.REPORT_DIR.mkdir(exist_ok=True)
    C.RETENTION_JSON.write_text(json.dumps({
        "segment_selection": seg["selection"], "segments": profile.to_dict("records"),
        "priority_groups": groups.to_dict("records"), "offer_mix": mix.to_dict("records"),
        "test_strategies": strategies, "budgets": budgets}, indent=2), encoding="utf-8")

    money = lambda s: s.map("{:,.0f}".format)  # noqa: E731
    chosen = len(seg["names"])
    sil = next(r["silhouette"] for r in seg["selection"] if r["k"] == chosen)
    report = f"""# Retention report

Generated by `scripts/build_retention.py`. **Customers, offers, costs and save rates are all synthetic or assumed.**

## Segments (k = {chosen}, silhouette {sil:.2f})

A silhouette this far below 1 means the groups overlap: treat them as useful bands, not distinct kinds of people.

{table(profile.assign(churn_risk=profile.churn_risk.map("{:.1%}".format), actual_churn=profile.actual_churn.map("{:.1%}".format), median_spend=money(profile.median_spend), median_clv=money(profile.median_clv)))}

{table(pd.DataFrame(seg["selection"]).round(3))}

## Priority groups

High value = top {1 - life.high_value_quantile:.0%} by lifetime value if retained. High risk = churn probability of {life.high_risk_probability:.0%} or more.

{table(groups.assign(value_at_risk_kes=money(groups.value_at_risk_kes)))}

## Recommended offers (all customers)

{table(mix.assign(cost_kes=money(mix.cost_kes), expected_net_kes=money(mix.expected_net_kes)))}

## Held-out test set: does choosing the offer help?

{table(pd.DataFrame(strategies).assign(cost_kes=lambda d: money(d.cost_kes), net_value_kes=lambda d: money(d.net_value_kes)))}

The best single offer is picked with hindsight on this test set, which flatters it. These figures use per-offer save rates, so do not compare them with the Phase 2 table, which assumed one KES 200 offer saving 30%.

The gain from reason-matching comes from an assumption (an offer that addresses a customer's churn reasons saves more of them). Only a controlled campaign could show whether that is true.

## Limited budget

{table(pd.DataFrame(budgets).assign(budget_kes=lambda d: money(d.budget_kes), expected_net_kes=lambda d: money(d.expected_net_kes)))}
"""
    C.RETENTION_MD.write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
