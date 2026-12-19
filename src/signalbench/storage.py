"""Small SQLite-backed run-history store."""
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class RunStore:
    def __init__(self, path=None):
        self.path = Path(path or os.getenv("SIGNALBENCH_DB_PATH", Path.home() / ".signalbench" / "runs.sqlite3")).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
                workflow TEXT NOT NULL, input_json TEXT NOT NULL, result_json TEXT NOT NULL)""")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def add(self, workflow, payload, result):
        with self._connect() as db:
            cursor = db.execute("INSERT INTO runs(created_at,workflow,input_json,result_json) VALUES(?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(), workflow, json.dumps(payload), json.dumps(result)))
            return int(cursor.lastrowid)

    def list(self, limit=50):
        limit = max(1, min(int(limit), 200))
        with self._connect() as db:
            rows = db.execute("SELECT id,created_at,workflow,input_json,result_json FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"id":r[0], "created_at":r[1], "workflow":r[2], "input":json.loads(r[3]), "result":json.loads(r[4])} for r in rows]
