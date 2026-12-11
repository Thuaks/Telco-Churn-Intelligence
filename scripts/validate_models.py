"""
scripts/validate_models.py
Checks the trained model and scored file. Exits non-zero on any failure.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import churn  # noqa: E402,F401
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from churn import config as C, data, explain  # noqa: E402

failures: list[str] = []


def check(ok: bool, msg: str) -> None:
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        failures.append(msg)


def main() -> None:
    for path in (C.MODEL_PATH, C.METRICS_JSON, C.SCORED_CSV):
        if not path.exists():
            print(f"Missing {path}. Run scripts/train_models.py first.")
            sys.exit(2)

    bundle = joblib.load(C.MODEL_PATH)
    metrics = json.loads(C.METRICS_JSON.read_text(encoding="utf-8"))
    df = data.load_customers()
    _, test = data.split(df)
    scored = pd.read_csv(C.SCORED_CSV, encoding="utf-8")
    pipe = bundle["pipeline"]
    p = pipe.predict_proba(test[C.FEATURES])[:, 1]

    leaked = {C.ID_COL, C.TARGET} & set(bundle["features"])
    check(not leaked, "id and target are not model inputs")

    auc = roc_auc_score(test[C.TARGET], p)
    check(abs(auc - metrics["test"]["roc_auc"]) < 1e-6, "saved model reproduces the reported AUC")
    check(0.78 <= auc <= 0.88, f"test AUC in the expected range ({auc:.3f})")

    gap = max(abs(r["predicted"] - r["actual"]) for r in metrics["calibration"])
    check(gap < 0.05, f"probabilities are calibrated (worst decile gap {gap:.3f})")

    net = {r["policy"]: r["net_value_kes"] for r in metrics["policies"]}
    check(net["Per-customer break-even"] > max(v for k, v in net.items() if k != "Per-customer break-even"),
          "per-customer rule beats the other contact policies on the test set")

    check(len(scored) == len(df) and scored[C.ID_COL].is_unique, "every customer scored exactly once")
    check(scored["churn_probability"].between(0, 1).all(), "probabilities lie in [0, 1]")
    agrees = (scored.contact == 1) == (scored.expected_net_value_kes > 0)
    # Rounding can blur customers sitting exactly on break-even.
    check(bool((agrees | (scored.expected_net_value_kes.abs() <= 1)).all()),
          "contact flag agrees with expected net value")
    check(bool(scored.loc[scored.contact == 1, "reason_1"].notna().all()),
          "every contacted customer has at least one reason")

    if bundle["name"] != "Random forest":   # its SHAP values are in probability units
        sample = test[C.FEATURES].head(200)
        contrib = explain.shap_by_column(pipe, bundle["background"], sample)
        prob = pipe.predict_proba(sample)[:, 1]
        offset = np.log(prob / (1 - prob)) - contrib.sum(axis=1).to_numpy()
        check(offset.std() < 1e-3, "SHAP values add up to the model's log-odds")

    print()
    if failures:
        print(f"{len(failures)} check(s) failed.")
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
