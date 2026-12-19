"""SQLite-backed run history, immutable dataset versions and experiment registry."""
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
            db.execute("""CREATE TABLE IF NOT EXISTS dataset_versions (
                dataset_name TEXT NOT NULL, dataset_version TEXT NOT NULL,
                content_sha256 TEXT NOT NULL, payload_json TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(dataset_name, dataset_version))""")
            db.execute("""CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                dataset_name TEXT NOT NULL, dataset_version TEXT NOT NULL,
                dataset_sha256 TEXT NOT NULL, model_name TEXT NOT NULL,
                config_json TEXT NOT NULL, metrics_json TEXT NOT NULL, result_json TEXT NOT NULL)""")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def add(self, workflow, payload, result):
        with self._connect() as db:
            cursor = db.execute("INSERT INTO runs(created_at,workflow,input_json,result_json) VALUES(?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(), workflow, json.dumps(payload), json.dumps(result)))
            return int(cursor.lastrowid)

    def list(self, limit=50):
        limit = max(1, min(int(limit), 200))
        with self._connect() as db:
            rows = db.execute("SELECT id,created_at,workflow,input_json,result_json FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"id": r["id"], "created_at": r["created_at"], "workflow": r["workflow"],
                 "input": json.loads(r["input_json"]), "result": json.loads(r["result_json"])} for r in rows]

    def save_experiment(self, result, dataset_snapshot):
        """Persist an experiment and immutable dataset snapshot; return its idempotent ID."""
        dataset = result["dataset"]
        payload_json = json.dumps(dataset_snapshot, sort_keys=True, ensure_ascii=False)
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as db:
            existing = db.execute(
                "SELECT content_sha256 FROM dataset_versions WHERE dataset_name=? AND dataset_version=?",
                (dataset["name"], dataset["version"])).fetchone()
            if existing and existing["content_sha256"] != dataset["sha256"]:
                raise ValueError("dataset version already exists with different content; increment the version")
            db.execute("""INSERT OR IGNORE INTO dataset_versions
                (dataset_name,dataset_version,content_sha256,payload_json,created_at) VALUES(?,?,?,?,?)""",
                (dataset["name"], dataset["version"], dataset["sha256"], payload_json, created_at))
            db.execute("""INSERT OR IGNORE INTO experiments
                (experiment_id,created_at,dataset_name,dataset_version,dataset_sha256,model_name,config_json,metrics_json,result_json)
                VALUES(?,?,?,?,?,?,?,?,?)""",
                (result["experiment_id"], created_at, dataset["name"], dataset["version"], dataset["sha256"],
                 result["model_name"], json.dumps(result["configuration"], sort_keys=True),
                 json.dumps(result["metrics"], sort_keys=True), json.dumps(result, sort_keys=True)))
        return result["experiment_id"]

    def list_experiments(self, limit=25):
        limit = max(1, min(int(limit), 100))
        with self._connect() as db:
            rows = db.execute("""SELECT experiment_id,created_at,dataset_name,dataset_version,dataset_sha256,
                model_name,metrics_json FROM experiments ORDER BY created_at DESC LIMIT ?""", (limit,)).fetchall()
        return [{"experiment_id": r["experiment_id"], "created_at": r["created_at"],
                 "dataset": {"name": r["dataset_name"], "version": r["dataset_version"], "sha256": r["dataset_sha256"]},
                 "model_name": r["model_name"], "metrics": json.loads(r["metrics_json"])} for r in rows]

    def get_experiment(self, experiment_id):
        with self._connect() as db:
            row = db.execute("SELECT created_at,result_json FROM experiments WHERE experiment_id=?", (experiment_id,)).fetchone()
        if not row:
            return None
        result = json.loads(row["result_json"])
        result["created_at"] = row["created_at"]
        return result

    def list_dataset_versions(self):
        with self._connect() as db:
            rows = db.execute("""SELECT dataset_name,dataset_version,content_sha256,created_at
                FROM dataset_versions ORDER BY created_at DESC""").fetchall()
        return [{"name": r["dataset_name"], "version": r["dataset_version"],
                 "sha256": r["content_sha256"], "created_at": r["created_at"]} for r in rows]
