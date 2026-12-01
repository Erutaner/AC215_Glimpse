"""User feedback on search results: one row per vote, in a local SQLite file.

Each vote records the request it came from (the request id that also appears
in the service's logs), the query, the photo, the vote, and the index the
photo was ranked by (bundle name and collection version), so feedback stays
interpretable after the index changes.

Locally the file lives in a Docker volume (FEEDBACK_DB in docker-compose.yml).
On Cloud Run the default path is in /tmp, which does not survive an instance
restart; a persistent store (Cloud SQL or Firestore) is the MS5 follow-up.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

COLUMNS = ("id", "created_at", "request_id", "query", "image_id", "image_url", "source", "rank", "vote",
           "index_name", "collection_version")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    request_id TEXT NOT NULL,
    query TEXT NOT NULL,
    image_id TEXT NOT NULL,
    image_url TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    rank INTEGER,
    vote TEXT NOT NULL CHECK (vote IN ('up', 'down')),
    index_name TEXT NOT NULL DEFAULT '',
    collection_version TEXT NOT NULL DEFAULT ''
)
"""


def _now() -> str:
    t = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1000):03d}Z"


class FeedbackStore:
    """A thread-safe append-and-read store (FastAPI runs sync routes in a thread pool)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock, self._db:
            self._db.execute(_SCHEMA)

    def add(self, **vote) -> dict:
        row = {c: vote.get(c) for c in COLUMNS if c != "id"}
        row["created_at"] = row["created_at"] or _now()
        names = ", ".join(row)
        with self._lock, self._db:
            cur = self._db.execute(f"INSERT INTO feedback ({names}) VALUES ({', '.join('?' * len(row))})",
                                   tuple(row.values()))
        return {"id": cur.lastrowid, **row}

    def recent(self, limit: int = 50, request_id: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM feedback", []
        if request_id:
            sql += " WHERE request_id = ?"
            args.append(request_id)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args).fetchall()]

    def counts(self) -> dict:
        with self._lock:
            rows = self._db.execute("SELECT vote, COUNT(*) FROM feedback GROUP BY vote").fetchall()
        out = {"up": 0, "down": 0}
        out.update({v: n for v, n in rows})
        return out

    def close(self) -> None:
        with self._lock:
            self._db.close()
