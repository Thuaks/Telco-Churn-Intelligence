"""
scripts/validate_data.py
Checks that the generated customer base is structurally sound AND behaves the
way the generator's design says it should (e.g. dual-SIM users churn more).
Exits non-zero if any check fails, so it can gate a deploy.
"""
import os

# Lesson from the NUMIP deployment: unconstrained thread pools can stall on
# throttled cloud CPUs. Pin to one thread before sklearn/OpenMP load.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CSV = Path(__file__).resolve().parents[1] / "data" / "processed" / "customers.csv"
failures: list[str] = []


def check(ok: bool, msg: str) -> None:
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        failures.append(msg)


def rate(df: pd.DataFrame, mask) -> float:
    return float(df.loc[mask, "churned_90d"].mean())


def main() -> None:
    if not CSV.exists():
        print(f"Missing {CSV} — run scripts/generate_data.py first.")
        sys.exit(2)

    df = pd.read_csv(CSV, encoding="utf-8")
    print(f"Loaded {len(df):,} rows x {df.shape[1]} columns\n")

    # ── Structure ──────────────────────────────────────────────────────────
    check(df.isnull().sum().sum() == 0, "no missing values")
    check(df["customer_id"].is_unique, "customer_id is unique")
    churn = df["churned_90d"].mean()
    check(0.11 <= churn <= 0.17, f"overall churn rate is plausible ({churn * 100:.1f}%)")

    # ── Behaviour the generator promises ───────────────────────────────────
    by_plan = df.groupby("plan_type")["churned_90d"].mean()
    check(by_plan["Prepaid"] > by_plan["Postpaid"] > by_plan["Home Fibre"],
          "churn order is Prepaid > Postpaid > Home Fibre "
          f"({by_plan['Prepaid']*100:.1f}% / {by_plan['Postpaid']*100:.1f}% / {by_plan['Home Fibre']*100:.1f}%)")

    d1, d0 = rate(df, df.dual_sim == 1), rate(df, df.dual_sim == 0)
    check(d1 > d0, f"dual-SIM users churn more ({d1*100:.1f}% vs {d0*100:.1f}%)")

    s1, s0 = rate(df, df.spend_change_pct_3m < -20), rate(df, df.spend_change_pct_3m >= -20)
    check(s1 > s0, f"spend drop >20% raises churn ({s1*100:.1f}% vs {s0*100:.1f}%)")

    lo, hi = df.tenure_months.quantile([1 / 3, 2 / 3])
    t_new, t_old = rate(df, df.tenure_months <= lo), rate(df, df.tenure_months >= hi)
    check(t_new > t_old, f"newer customers churn more ({t_new*100:.1f}% vs {t_old*100:.1f}%)")

    a1, a0 = rate(df, df.offers_accepted_90d >= 2), rate(df, df.offers_accepted_90d == 0)
    check(a1 < a0, f"accepting offers lowers churn ({a1*100:.1f}% vs {a0*100:.1f}%)")

    # ── Is the signal learnable, but not trivially so? ─────────────────────
    X = df.drop(columns=["customer_id", "churned_90d"])
    y = df["churned_90d"]
    cat = ["region", "plan_type", "handset"]
    num = [c for c in X.columns if c not in cat]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    lr = Pipeline([
        ("prep", ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat),
                                    ("n", StandardScaler(), num)])),
        ("m", LogisticRegression(max_iter=1000)),
    ]).fit(Xtr, ytr)
    hgb = Pipeline([
        ("prep", ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat)],
                                   remainder="passthrough")),
        ("m", HistGradientBoostingClassifier(random_state=42)),
    ]).fit(Xtr, ytr)

    auc_lr = roc_auc_score(yte, lr.predict_proba(Xte)[:, 1])
    auc_hgb = roc_auc_score(yte, hgb.predict_proba(Xte)[:, 1])
    print(f"\nBaseline sanity (test n={len(yte):,}, churners={int(yte.sum()):,}): "
          f"LogReg AUC={auc_lr:.3f} | GradientBoosting AUC={auc_hgb:.3f}\n")
    check(0.75 <= auc_hgb <= 0.90, f"signal is learnable but not trivial (0.75 <= AUC <= 0.90, got {auc_hgb:.3f})")
    print(f"      gradient boosting minus logistic regression: {auc_hgb - auc_lr:+.3f} AUC "
          "(small; Phase 2 cross-validates before naming a winner)")

    print()
    if failures:
        print(f"{len(failures)} check(s) failed.")
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
