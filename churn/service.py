"""One place that turns customer rows into answers. Used by the API (and later
the dashboard) so they can never disagree with the training scripts."""
import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import data, explain, lifetime, offers, segments
from .business import break_even_probability


class ChurnService:
    def __init__(self):
        needed = {C.MODEL_PATH: "train_models.py", C.SEGMENT_MODEL_PATH: "build_retention.py",
                  C.PLAN_CSV: "build_retention.py", C.DATA_CSV: "generate_data.py"}
        for path, script in needed.items():
            if not path.exists():
                raise RuntimeError(f"Missing {path}. Run scripts/{script} first.")
        self.bundle = joblib.load(C.MODEL_PATH)
        self.segments = joblib.load(C.SEGMENT_MODEL_PATH)
        self.econ = C.Economics(**self.bundle["economics"])
        self.life = C.Lifetime()
        self.customers = data.load_customers().set_index(C.ID_COL, drop=False)
        self.plan = pd.read_csv(C.PLAN_CSV, encoding="utf-8",
                                keep_default_na=False).set_index(C.ID_COL, drop=False)
        potential = lifetime.lifetime_value(
            self.customers.monthly_spend_kes, np.zeros(len(self.customers)), self.econ, self.life)
        self.high_value_cut = float(np.quantile(potential, self.life.high_value_quantile))

    def score(self, df: pd.DataFrame) -> list[dict]:
        df = df.reset_index(drop=True)
        X = df[self.bundle["features"]]
        pipe = self.bundle["pipeline"]
        p = pipe.predict_proba(X)[:, 1]
        spend = df["monthly_spend_kes"]
        contrib = explain.shap_by_column(pipe, self.bundle["background"], X)
        reasons = explain.top_reasons(contrib, df)
        plan = offers.recommend(df, p, contrib, self.econ)
        clv = lifetime.lifetime_value(spend, p, self.econ, self.life)
        potential = lifetime.lifetime_value(spend, 0 * p, self.econ, self.life)
        segment = segments.assign(self.segments, df)
        threshold = break_even_probability(spend, self.econ)
        sms = {o.name: o.sms for o in offers.CATALOGUE}

        results = []
        for i in range(len(df)):
            high_value = potential[i] >= self.high_value_cut
            high_risk = p[i] >= self.life.high_risk_probability
            group = ("Protect now" if high_value and high_risk else
                     "Keep close" if high_value else "At risk" if high_risk else "Maintain")
            offer = plan.offer.iat[i]
            results.append({
                "churn_probability": round(float(p[i]), 4),
                "break_even_probability": round(float(threshold[i]), 4),
                "segment": str(segment[i]),
                "priority_group": group,
                "clv_kes": round(float(clv[i])),
                "value_at_risk_kes": round(float(potential[i] - clv[i])),
                "reasons": [r for r in reasons.iloc[i] if r],
                "offer": offer,
                "offer_cost_kes": round(float(plan.offer_cost_kes.iat[i]), 2),
                "expected_net_value_kes": round(float(plan.expected_net_value_kes.iat[i]), 2),
                "sms": sms.get(offer, ""),
            })
        return results

    def campaign(self, budget_kes: float) -> pd.DataFrame:
        """Customers a budget covers, best expected return per shilling first."""
        chosen = self.plan[offers.within_budget(self.plan, budget_kes)]
        ratio = chosen.expected_net_value_kes / chosen.offer_cost_kes
        return chosen.loc[ratio.sort_values(ascending=False, kind="stable").index]
