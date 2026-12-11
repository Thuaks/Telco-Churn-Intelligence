"""Paths, columns and business assumptions. Change assumptions here only."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "processed" / "customers.csv"
SCORED_CSV = ROOT / "data" / "processed" / "scored_customers.csv"
MODEL_DIR = ROOT / "models" / "saved"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"
REPORT_DIR = ROOT / "reports"
METRICS_JSON = REPORT_DIR / "metrics.json"
REPORT_MD = REPORT_DIR / "model_report.md"

SEED = 42
ID_COL = "customer_id"
TARGET = "churned_90d"
CATEGORICAL = ["region", "plan_type", "handset"]
NUMERIC = [
    "age", "tenure_months", "monthly_spend_kes", "data_gb", "voice_minutes",
    "mpesa_txn_30d", "mpesa_value_30d_kes", "topups_30d",
    "days_since_last_activity", "spend_change_pct_3m", "dropped_call_rate_pct",
    "support_calls_90d", "app_logins_30d",
    "okoa_jahazi_uses_90d", "offers_received_90d", "offers_accepted_90d",
    "competitor_promo_exposure", "dual_sim",
]
FEATURES = CATEGORICAL + NUMERIC
# bonga_points is left out: it is derived from tenure and spend, did not improve
# cross-validation, and split the credit in explanations with the real drivers.
# A real operator may find these two hard to observe; the report shows the cost
# of losing them.
HARD_TO_OBSERVE = ["dual_sim", "competitor_promo_exposure"]


@dataclass(frozen=True)
class Economics:
    """ASSUMPTIONS, not measurements. Replace with real figures if you have them."""
    offer_cost_kes: float = 200.0   # SMS plus incentive, paid for every customer contacted
    save_rate: float = 0.30         # share of would-be churners the offer keeps
    gross_margin: float = 0.50      # share of spend that is margin
    horizon_months: int = 12        # months of margin kept when a customer is saved


# ── Phase 3: segmentation, lifetime value, retention offers ────────────────
SEGMENT_MODEL_PATH = MODEL_DIR / "segments.joblib"
PLAN_CSV = ROOT / "data" / "processed" / "retention_plan.csv"
RETENTION_JSON = REPORT_DIR / "retention.json"
RETENTION_MD = REPORT_DIR / "retention_report.md"


@dataclass(frozen=True)
class Lifetime:
    """ASSUMPTIONS for customer lifetime value."""
    months: int = 36
    monthly_discount: float = 0.01
    high_value_quantile: float = 0.75
    high_risk_probability: float = 0.25


# ── Phase 4: API and mock SMS ──────────────────────────────────────────────
SMS_DB = ROOT / "logs" / "sms.db"   # override with the SMS_DB environment variable
