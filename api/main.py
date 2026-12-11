"""FastAPI scoring service.  Run:  uvicorn api.main:app --reload"""
import churn  # noqa: F401  (pins threads before numpy loads)

import os
import secrets
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import RedirectResponse

from churn.service import ChurnService
from churn.sms import MockSMS

from .schemas import Batch, CampaignRequest, Customer


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = ChurnService()
    app.state.sms = MockSMS()
    yield


app = FastAPI(title="Telco Churn Intelligence API", version="0.4.0", lifespan=lifespan,
              description="All customers and offers are synthetic. SMS is simulated.")


def service(request: Request) -> ChurnService:
    return request.app.state.service


def require_key(x_api_key: str | None = Header(None)) -> None:
    """No key configured means the protected routes stay closed."""
    expected = os.getenv("API_KEY")
    if not expected:
        raise HTTPException(503, "Set the API_KEY environment variable to enable this route.")
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "Missing or wrong X-API-Key header.")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health(svc: ChurnService = Depends(service)):
    return {"status": "ok", "model": svc.bundle["name"], "customers": len(svc.customers)}


@app.get("/customers/{customer_id}")
def customer(customer_id: str, svc: ChurnService = Depends(service)):
    if customer_id not in svc.customers.index:
        raise HTTPException(404, "Unknown customer id.")
    row = svc.customers.loc[[customer_id]]
    profile = row[svc.bundle["features"]].to_dict("records")[0]
    return {"customer_id": customer_id, "profile": profile, **svc.score(row)[0]}


@app.post("/score")
def score(body: Customer, svc: ChurnService = Depends(service)):
    return svc.score(pd.DataFrame([body.model_dump()]))[0]


@app.post("/score/batch")
def score_batch(body: Batch, svc: ChurnService = Depends(service)):
    return {"results": svc.score(pd.DataFrame([c.model_dump() for c in body.customers]))}


@app.get("/campaign/preview")
def preview(budget_kes: float = Query(gt=0, le=100_000_000), svc: ChurnService = Depends(service)):
    chosen = svc.campaign(budget_kes)
    return {"budget_kes": budget_kes, "customers": len(chosen),
            "cost_kes": round(float(chosen.offer_cost_kes.sum()), 2),
            "expected_net_value_kes": round(float(chosen.expected_net_value_kes.sum()), 2),
            "by_offer": chosen.offer.value_counts().to_dict()}


@app.post("/campaign/send", dependencies=[Depends(require_key)])
def send(body: CampaignRequest, request: Request, svc: ChurnService = Depends(service)):
    sms: MockSMS = request.app.state.sms
    done = sms.already_sent(body.campaign_id)
    chosen = svc.campaign(body.budget_kes)
    batch = chosen[~chosen.customer_id.isin(done)].head(body.limit)
    rows = batch[["customer_id", "offer", "sms", "offer_cost_kes"]].to_dict("records")
    sent = 0 if body.dry_run else sms.send(body.campaign_id, rows)
    return {"campaign_id": body.campaign_id, "dry_run": body.dry_run, "selected": len(rows),
            "sent": sent, "previously_sent": len(done), "sample": rows[:5]}


@app.get("/sms/outbox", dependencies=[Depends(require_key)])
def outbox(request: Request, campaign_id: str | None = None,
           limit: int = Query(50, ge=1, le=500)):
    return {"messages": request.app.state.sms.outbox(campaign_id, limit)}
