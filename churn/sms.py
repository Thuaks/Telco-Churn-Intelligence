"""Mock SMS gateway: records messages in SQLite. Nothing is ever transmitted."""
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from . import config as C

SCHEMA = """CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    offer TEXT NOT NULL,
    message TEXT NOT NULL,
    cost_kes REAL NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (campaign_id, customer_id)
)"""


class MockSMS:
    def __init__(self, path=None):
        self.path = Path(path or os.getenv("SMS_DB") or C.SMS_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(SCHEMA)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def already_sent(self, campaign_id: str) -> set[str]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT customer_id FROM outbox WHERE campaign_id = ?", (campaign_id,))
            return {r["customer_id"] for r in rows}

    def send(self, campaign_id: str, rows: list[dict]) -> int:
        """Returns how many were new. The same customer is never messaged twice
        in one campaign, even if the request is repeated."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(self._connect()) as db, db:
            before = db.total_changes
            db.executemany(
                "INSERT OR IGNORE INTO outbox (campaign_id, customer_id, offer, message,"
                " cost_kes, status, created_at) VALUES (?, ?, ?, ?, ?, 'simulated', ?)",
                [(campaign_id, r["customer_id"], r["offer"], r["sms"], r["offer_cost_kes"], now)
                 for r in rows])
            return db.total_changes - before

    def outbox(self, campaign_id: str | None, limit: int) -> list[dict]:
        query, args = "SELECT * FROM outbox", []
        if campaign_id:
            query, args = query + " WHERE campaign_id = ?", [campaign_id]
        with closing(self._connect()) as db:
            return [dict(r) for r in db.execute(query + " ORDER BY id DESC LIMIT ?", args + [limit])]
