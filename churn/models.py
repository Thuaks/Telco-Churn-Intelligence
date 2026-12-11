"""Candidate models, tuning and cross-validated comparison."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import (RandomizedSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config as C

# Simplest first: the selection rule below depends on this order.
COMPLEXITY_ORDER = ["Logistic regression", "Random forest",
                    "Hist gradient boosting", "XGBoost"]
# A more complex model must beat a simpler one by more than this to be chosen.
TOLERANCE_PR_AUC = 0.005


def _pipeline(model, scale: bool) -> Pipeline:
    prep = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), C.CATEGORICAL),
         ("num", StandardScaler() if scale else "passthrough", C.NUMERIC)],
        verbose_feature_names_out=False)
    return Pipeline([("prep", prep), ("model", model)])


def candidates() -> dict:
    """name -> (pipeline, search space). No class re-weighting or resampling:
    the cost rules need probabilities that mean what they say."""
    return {
        "Logistic regression": (
            _pipeline(LogisticRegression(max_iter=3000), scale=True),
            {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}),
        "Random forest": (
            _pipeline(RandomForestClassifier(n_estimators=200, random_state=C.SEED, n_jobs=1), False),
            {"model__min_samples_leaf": [5, 10, 20, 40],
             "model__max_features": ["sqrt", 0.3, 0.5],
             "model__max_depth": [8, 12, 16]}),
        "Hist gradient boosting": (
            _pipeline(HistGradientBoostingClassifier(random_state=C.SEED, early_stopping=False), False),
            {"model__learning_rate": [0.02, 0.03, 0.05],
             "model__max_iter": [150, 250, 400],
             "model__max_leaf_nodes": [7, 15, 31],
             "model__min_samples_leaf": [20, 50, 100]}),
        "XGBoost": (
            _pipeline(XGBClassifier(random_state=C.SEED, n_jobs=1, tree_method="hist",
                                    eval_metric="logloss"), False),
            {"model__n_estimators": [150, 250, 400],
             "model__learning_rate": [0.02, 0.03, 0.05],
             "model__max_depth": [2, 3, 4],
             "model__min_child_weight": [1, 5, 10],
             "model__subsample": [0.8, 1.0]}),
    }


def tune(X, y, n_iter: int = 10) -> dict:
    tuned = {}
    cv = StratifiedKFold(3, shuffle=True, random_state=C.SEED)
    for name, (pipe, space) in candidates().items():
        size = int(np.prod([len(v) for v in space.values()]))
        search = RandomizedSearchCV(pipe, space, n_iter=min(n_iter, size), cv=cv,
                                    scoring="average_precision", random_state=C.SEED,
                                    refit=False)
        search.fit(X, y)
        tuned[name] = (pipe.set_params(**search.best_params_), search.best_params_)
        print(f"  tuned {name}", flush=True)
    return tuned


def compare(tuned: dict, X, y) -> pd.DataFrame:
    """5-fold x 3 repeats on identical folds, using a different shuffle from tuning."""
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3,
                                         random_state=C.SEED + 1).split(X, y))
    rows = []
    for name, (pipe, _) in tuned.items():
        for i, (tr, va) in enumerate(folds):
            p = pipe.fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]
            rows.append({"model": name, "fold": i,
                         "roc_auc": roc_auc_score(y.iloc[va], p),
                         "pr_auc": average_precision_score(y.iloc[va], p),
                         "brier": brier_score_loss(y.iloc[va], p)})
        print(f"  cross-validated {name}", flush=True)
    return pd.DataFrame(rows)


def without(pipe, columns: list) -> Pipeline:
    """An unfitted copy of the pipeline that ignores some input columns."""
    copy = clone(pipe)
    prep = copy.named_steps["prep"]
    prep.transformers = [(name, step, [c for c in cols if c not in columns])
                         for name, step, cols in prep.transformers]
    return copy


def select(scores: pd.DataFrame) -> str:
    means = scores.groupby("model")["pr_auc"].mean()
    for name in COMPLEXITY_ORDER:
        if means[name] >= means.max() - TOLERANCE_PR_AUC:
            return name
    raise RuntimeError("no model selected")


def out_of_fold(pipe, X, y) -> np.ndarray:
    cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED + 2)
    return cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
