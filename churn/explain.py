"""SHAP explanations, rolled up to the original columns and put into words."""
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

from . import config as C

LABELS = {
    "region": "Region", "plan_type": "Plan", "handset": "Handset", "age": "Age",
    "tenure_months": "Months on network", "monthly_spend_kes": "Monthly spend (KES)",
    "data_gb": "Monthly data (GB)", "voice_minutes": "Voice minutes",
    "mpesa_txn_30d": "M-Pesa transactions, 30 days",
    "mpesa_value_30d_kes": "M-Pesa value, 30 days (KES)",
    "topups_30d": "Top-ups, 30 days", "days_since_last_activity": "Days since last activity",
    "spend_change_pct_3m": "Spend change over 3 months (%)",
    "dropped_call_rate_pct": "Dropped-call rate (%)",
    "support_calls_90d": "Support calls, 90 days", "app_logins_30d": "App logins, 30 days",
    "bonga_points": "Bonga points", "okoa_jahazi_uses_90d": "Okoa Jahazi uses, 90 days",
    "offers_received_90d": "Offers received, 90 days",
    "offers_accepted_90d": "Offers accepted, 90 days",
    "competitor_promo_exposure": "Saw competitor promo",
    "dual_sim": "Uses a competitor SIM",
}


def shap_by_column(pipe, background: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """One row per customer, one column per original feature. Positive = raises risk.
    Units are log-odds (probability for random forest)."""
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Xt = prep.transform(X)
    if isinstance(model, LogisticRegression):
        values = shap.LinearExplainer(model, prep.transform(background)).shap_values(Xt)
    else:
        values = shap.TreeExplainer(model).shap_values(Xt)
    if isinstance(values, list):          # one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:                  # (rows, features, classes)
        values = values[:, :, 1]

    names = prep.get_feature_names_out()
    out = {}
    for col in C.FEATURES:
        is_cat = col in C.CATEGORICAL
        idx = [i for i, n in enumerate(names)
               if (n.startswith(col + "_") if is_cat else n == col)]
        out[col] = values[:, idx].sum(axis=1)
    return pd.DataFrame(out, index=X.index)


def top_reasons(contrib: pd.DataFrame, X: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """The k features pushing each customer's risk up the most."""
    cols = np.array(contrib.columns)
    order = np.argsort(-contrib.to_numpy(), axis=1)[:, :k]
    records = X[list(cols)].to_dict("records")
    rows = []
    for i, picks in enumerate(order):
        row = {}
        for rank, j in enumerate(picks, 1):
            col = cols[j]
            value = records[i][col]
            if col in ("dual_sim", "competitor_promo_exposure"):
                value = "yes" if value else "no"
            elif isinstance(value, float) and value.is_integer():
                value = int(value)
            row[f"reason_{rank}"] = (f"{LABELS[col]}: {value}" if contrib.iat[i, j] > 0 else "")
        rows.append(row)
    return pd.DataFrame(rows, index=X.index)
