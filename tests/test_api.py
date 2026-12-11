"""API tests. They need the artefacts from the training and retention scripts."""
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.schemas import Customer

KEY = {"X-API-Key": "test-key"}
EXAMPLE = Customer.model_config["json_schema_extra"]["example"]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SMS_DB", str(tmp_path / "sms.db"))
    monkeypatch.setenv("API_KEY", "test-key")
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_score_returns_explained_result(client):
    body = client.post("/score", json=EXAMPLE).json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["reasons"] and body["segment"]


@pytest.mark.parametrize("change", [{"age": 12}, {"plan_type": "Gold"},
                                    {"monthly_spend_kes": 0}, {"surprise": 1}])
def test_bad_input_is_rejected(client, change):
    assert client.post("/score", json={**EXAMPLE, **change}).status_code == 422


def test_batch_matches_single(client):
    single = client.post("/score", json=EXAMPLE).json()
    batch = client.post("/score/batch", json={"customers": [EXAMPLE, EXAMPLE]}).json()
    assert batch["results"] == [single, single]


def test_live_scores_match_the_saved_plan(client):
    saved = app.state.service.plan.head(25)
    for cid, row in saved.iterrows():
        live = client.get(f"/customers/{cid}").json()
        assert live["churn_probability"] == pytest.approx(row.churn_probability, abs=1e-4)
        assert (live["offer"], live["segment"], live["priority_group"]) == (
            row.offer, row.segment, row.priority_group)


def test_unknown_customer(client):
    assert client.get("/customers/NOPE").status_code == 404


def test_preview_respects_budget(client):
    body = client.get("/campaign/preview", params={"budget_kes": 20_000}).json()
    assert 0 < body["cost_kes"] <= 20_000


def test_protected_routes_need_the_key(client, monkeypatch):
    request = {"campaign_id": "t1", "budget_kes": 1000}
    assert client.post("/campaign/send", json=request).status_code == 401
    assert client.get("/sms/outbox", headers={"X-API-Key": "wrong"}).status_code == 401
    monkeypatch.delenv("API_KEY")
    assert client.post("/campaign/send", json=request, headers=KEY).status_code == 503


def test_dry_run_sends_nothing(client):
    body = client.post("/campaign/send", json={"campaign_id": "t2", "budget_kes": 5000},
                       headers=KEY).json()
    assert body["selected"] > 0 and body["sent"] == 0
    assert client.get("/sms/outbox", headers=KEY).json()["messages"] == []


def test_repeats_never_double_send_or_overspend(client):
    request = {"campaign_id": "t3", "budget_kes": 2000, "limit": 10, "dry_run": False}
    sent = 0
    for _ in range(20):
        step = client.post("/campaign/send", json=request, headers=KEY).json()["sent"]
        sent += step
        if step == 0:
            break
    rows = client.get("/sms/outbox", params={"campaign_id": "t3", "limit": 500},
                      headers=KEY).json()["messages"]
    assert len(rows) == sent == len({r["customer_id"] for r in rows})
    assert sum(r["cost_kes"] for r in rows) <= 2000
