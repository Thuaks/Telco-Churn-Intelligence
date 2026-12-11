"""Behavioural segments. The churn label and churn score are never used here."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as C

# column -> (phrase when above average, phrase when below average)
TRAITS = {
    "monthly_spend_kes": ("high spend", "low spend"),
    "data_gb": ("heavy data", "light data"),
    "voice_minutes": ("talkative", "few calls"),
    "mpesa_txn_30d": ("M-Pesa active", "rarely uses M-Pesa"),
    "tenure_months": ("long-standing", "newer"),
    "app_logins_30d": ("app users", "off-app"),
    "okoa_jahazi_uses_90d": ("airtime on credit", "no airtime credit"),
    "topups_30d": ("frequent top-ups", "few top-ups"),
}
LOGGED = ["monthly_spend_kes", "data_gb", "mpesa_txn_30d", "tenure_months"]
K_RANGE = range(3, 8)


def _matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[list(TRAITS)].astype(float).copy()
    X[LOGGED] = np.log1p(X[LOGGED])
    return X


def _fit(Z, k, seed):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)


def fit(df: pd.DataFrame):
    """Pick k by silhouette among solutions that stay stable across random seeds."""
    scaler = StandardScaler().fit(_matrix(df))
    Z = scaler.transform(_matrix(df))
    table, models_by_k = [], {}
    for k in K_RANGE:
        model = _fit(Z, k, C.SEED)
        stability = adjusted_rand_score(model.labels_, _fit(Z, k, C.SEED + 7).labels_)
        sil = silhouette_score(Z, model.labels_, sample_size=5000, random_state=C.SEED)
        table.append({"k": k, "silhouette": float(sil), "stability": float(stability)})
        models_by_k[k] = model
    stable = [r for r in table if r["stability"] >= 0.90] or table
    best = max(stable, key=lambda r: r["silhouette"])["k"]
    model = models_by_k[best]
    return {"scaler": scaler, "model": model, "names": _names(model.cluster_centers_),
            "selection": table}


def _names(centres: np.ndarray) -> list[str]:
    """Name each cluster after the traits where it stands out most."""
    names = []
    for centre in centres:
        order = np.argsort(-np.abs(centre))
        phrases = [TRAITS[list(TRAITS)[j]][0 if centre[j] > 0 else 1] for j in order]
        size = 2
        name = ", ".join(phrases[:size]).capitalize()
        while name in names and size < len(phrases):
            size += 1
            name = ", ".join(phrases[:size]).capitalize()
        names.append(name)
    return names


def assign(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    labels = bundle["model"].predict(bundle["scaler"].transform(_matrix(df)))
    return np.array(bundle["names"])[labels]
