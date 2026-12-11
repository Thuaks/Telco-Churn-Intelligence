"""Request validation. Bad input is rejected before it reaches the model."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Region = Literal["Nairobi", "Mombasa", "Kisumu", "Nakuru", "Eldoret", "Central",
                 "Western", "Eastern", "North Eastern"]


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "region": "Nakuru", "plan_type": "Prepaid", "handset": "Smartphone", "age": 24,
        "tenure_months": 4, "monthly_spend_kes": 700, "data_gb": 5, "voice_minutes": 150,
        "mpesa_txn_30d": 5, "mpesa_value_30d_kes": 4500, "topups_30d": 3,
        "days_since_last_activity": 12, "spend_change_pct_3m": -35,
        "dropped_call_rate_pct": 4.2, "support_calls_90d": 2, "app_logins_30d": 1,
        "okoa_jahazi_uses_90d": 2, "offers_received_90d": 2, "offers_accepted_90d": 0,
        "competitor_promo_exposure": 1, "dual_sim": 1}})

    region: Region
    plan_type: Literal["Prepaid", "Postpaid", "Home Fibre"]
    handset: Literal["Smartphone", "Feature phone"]
    age: int = Field(ge=18, le=100)
    tenure_months: int = Field(ge=1, le=600)
    monthly_spend_kes: float = Field(gt=0, le=100_000)
    data_gb: float = Field(ge=0, le=2000)
    voice_minutes: float = Field(ge=0, le=45_000)
    mpesa_txn_30d: int = Field(ge=0, le=10_000)
    mpesa_value_30d_kes: float = Field(ge=0, le=100_000_000)
    topups_30d: int = Field(ge=0, le=1000)
    days_since_last_activity: int = Field(ge=0, le=90)
    spend_change_pct_3m: float = Field(ge=-100, le=1000)
    dropped_call_rate_pct: float = Field(ge=0, le=100)
    support_calls_90d: int = Field(ge=0, le=500)
    app_logins_30d: int = Field(ge=0, le=10_000)
    okoa_jahazi_uses_90d: int = Field(ge=0, le=500)
    offers_received_90d: int = Field(ge=0, le=500)
    offers_accepted_90d: int = Field(ge=0, le=500)
    competitor_promo_exposure: Literal[0, 1]
    dual_sim: Literal[0, 1]


class Batch(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=500)


class CampaignRequest(BaseModel):
    campaign_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    budget_kes: float = Field(gt=0, le=100_000_000)
    limit: int = Field(100, ge=1, le=1000, description="Most messages to send in this call")
    dry_run: bool = True
