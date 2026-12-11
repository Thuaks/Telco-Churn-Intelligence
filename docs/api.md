# Scoring API (Phase 4)

```bash
export API_KEY="choose-a-secret"
uvicorn api.main:app --reload     # interactive docs at http://127.0.0.1:8000/docs
```

| Route | Key needed | Purpose |
|---|---|---|
| `GET /health` | no | Model loaded and ready |
| `GET /customers/{id}` | no | Profile, risk, reasons and offer for a synthetic customer |
| `POST /score` | no | Score a new customer |
| `POST /score/batch` | no | Up to 500 at once |
| `GET /campaign/preview?budget_kes=` | no | What a budget would buy |
| `POST /campaign/send` | yes | Simulated SMS. `dry_run` is true unless you set it to false |
| `GET /sms/outbox` | yes | What was "sent" |

Protected routes expect an `X-API-Key` header and stay closed if `API_KEY` is not set.

## Behaviour worth knowing
- No SMS is ever transmitted. Messages are rows in `logs/sms.db`.
- Repeating a campaign request never messages a customer twice, and the total stays within the budget.
- Campaigns use `retention_plan.csv`; restart the API after rebuilding it.
- Open routes are acceptable only because the data is synthetic. Real customer data would need authentication on every route, plus rate limiting.
