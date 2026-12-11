"""
scripts/train_models.py
Tune, compare, select, evaluate once on held-out data, explain and score.
Writes models/saved/, data/processed/scored_customers.csv and reports/.
"""
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import churn  # noqa: E402,F401  (pins threads before numpy loads)
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402

from churn import business, config as C, data, explain, models  # noqa: E402


def table(df: pd.DataFrame) -> str:
    """Markdown table without needing the tabulate package."""
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    body = "\n".join("| " + " | ".join(str(v) for v in r) + " |"
                     for r in df.itertuples(index=False))
    return head + "\n" + body


def main() -> None:
    econ = C.Economics()
    df = data.load_customers()
    train, test = data.split(df)
    Xtr, ytr, Xte, yte = train[C.FEATURES], train[C.TARGET], test[C.FEATURES], test[C.TARGET]

    print("1/5 Tuning (training data only)")
    tuned = models.tune(Xtr, ytr)
    print("2/5 Repeated cross-validation")
    scores = models.compare(tuned, Xtr, ytr)
    winner = models.select(scores)
    print(f"    selected: {winner}")

    reduced = models.without(tuned[winner][0], C.HARD_TO_OBSERVE)
    ablation = models.compare({winner: (reduced, {})}, Xtr, ytr)[["roc_auc", "pr_auc"]].mean()
    full = scores[scores.model == winner][["roc_auc", "pr_auc"]].mean()

    print("3/5 Choosing thresholds from out-of-fold predictions")
    pipe, params = tuned[winner]
    oof = models.out_of_fold(pipe, Xtr, ytr)
    global_t = business.best_global_threshold(ytr, oof, train["monthly_spend_kes"], econ)

    print("4/5 Final fit and one-time test evaluation")
    pipe.fit(Xtr, ytr)
    p_test = pipe.predict_proba(Xte)[:, 1]
    test_metrics = {"roc_auc": roc_auc_score(yte, p_test),
                    "pr_auc": average_precision_score(yte, p_test),
                    "brier": brier_score_loss(yte, p_test),
                    "base_rate": float(yte.mean())}
    policies = business.compare_policies(yte, p_test, test["monthly_spend_kes"], econ, global_t)

    bins = pd.qcut(p_test, 10, labels=False, duplicates="drop")
    calib = (pd.DataFrame({"decile": bins + 1, "p": p_test, "y": yte.to_numpy()})
             .groupby("decile").agg(predicted=("p", "mean"), actual=("y", "mean"),
                                    customers=("y", "size")).reset_index())

    sensitivity = []
    for save in (0.15, 0.30, 0.45):
        for cost in (100.0, 200.0, 400.0):
            e = replace(econ, save_rate=save, offer_cost_kes=cost)
            contact = p_test > business.break_even_probability(test["monthly_spend_kes"], e)
            r = business.campaign_result(yte, contact, test["monthly_spend_kes"], e)
            sensitivity.append({"save_rate": save, "offer_cost_kes": int(cost),
                                "contacted": r["contacted"],
                                "net_value_kes": round(r["net_value_kes"])})
    sensitivity = pd.DataFrame(sensitivity)

    print("5/5 Explaining and scoring every customer")
    background = Xtr.sample(200, random_state=C.SEED)
    contrib = explain.shap_by_column(pipe, background, df[C.FEATURES])
    importance = (contrib.loc[test.index].abs().mean().sort_values(ascending=False)
                  .rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"}))

    p_all = pipe.predict_proba(df[C.FEATURES])[:, 1]
    spend = df["monthly_spend_kes"]
    scored = pd.DataFrame({
        C.ID_COL: df[C.ID_COL],
        "split": np.where(df.index.isin(test.index), "test", "train"),
        "churn_probability": p_all.round(4),
        "break_even_probability": business.break_even_probability(spend, econ).round(4),
        "contact": (p_all > business.break_even_probability(spend, econ)).astype(int),
        "expected_net_value_kes": business.expected_net_value(p_all, spend, econ).round(0),
    })
    scored = pd.concat([scored, explain.top_reasons(contrib, df)], axis=1)
    scored.to_csv(C.SCORED_CSV, index=False, encoding="utf-8")

    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "name": winner, "features": C.FEATURES,
                 "background": background, "economics": asdict(econ)}, C.MODEL_PATH)

    cv = scores.groupby("model")[["roc_auc", "pr_auc", "brier"]].agg(["mean", "std"])
    cv = cv.loc[models.COMPLEXITY_ORDER]
    cv_table = pd.DataFrame({
        "Model": cv.index,
        **{label: [f"{m:.4f} ± {s:.4f}" for m, s in zip(cv[k]["mean"], cv[k]["std"])]
           for k, label in [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("brier", "Brier")]}})

    C.REPORT_DIR.mkdir(exist_ok=True)
    C.METRICS_JSON.write_text(json.dumps({
        "selected_model": winner, "params": params,
        "cv_mean": scores.groupby("model")[["roc_auc", "pr_auc", "brier"]].mean().to_dict("index"),
        "test": test_metrics, "without_hard_to_observe": ablation.to_dict(), "global_threshold": global_t, "economics": asdict(econ),
        "policies": policies.to_dict("records"),
        "importance": importance.to_dict("records"),
        "calibration": calib.to_dict("records"),
        "sensitivity": sensitivity.to_dict("records"),
    }, indent=2), encoding="utf-8")

    show = policies.assign(recall=policies.recall.map("{:.0%}".format),
                           precision=policies.precision.map("{:.0%}".format),
                           cost_kes=policies.cost_kes.map("{:,.0f}".format),
                           net_value_kes=policies.net_value_kes.map("{:,.0f}".format))
    report = f"""# Model report

Generated by `scripts/train_models.py`. **All data is synthetic**, so these results show the method works on this generator, not how it would perform on real subscribers.

## Cross-validation (training set, 5 folds x 3 repeats)

{table(cv_table)}

**Selected: {winner}.** Rule: the simplest model whose PR-AUC is within {models.TOLERANCE_PR_AUC} of the best.

## How much rests on hard-to-observe signals?

Without {", ".join(f"`{c}`" for c in C.HARD_TO_OBSERVE)}, cross-validated ROC-AUC goes from {full.roc_auc:.3f} to {ablation.roc_auc:.3f} and PR-AUC from {full.pr_auc:.3f} to {ablation.pr_auc:.3f}.

## Held-out test set ({len(test):,} customers, used once)

ROC-AUC {test_metrics['roc_auc']:.3f}, PR-AUC {test_metrics['pr_auc']:.3f} (base rate {test_metrics['base_rate']:.3f}), Brier {test_metrics['brier']:.4f}

## Who should be contacted?

Assumptions: offer costs KES {econ.offer_cost_kes:.0f}, saves {econ.save_rate:.0%} of churners, margin {econ.gross_margin:.0%}, horizon {econ.horizon_months} months. Net value is simulated on the test set.

{table(show)}

## Sensitivity (per-customer rule)

The rule is re-run under each pair of assumptions.

{table(sensitivity)}

## Calibration by decile

{table(calib.round(3))}

## What drives the predictions

{table(importance.head(10).assign(feature=lambda d: d.feature.map(explain.LABELS)).round(3))}
"""
    C.REPORT_MD.write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
