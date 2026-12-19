"""SQLite store with versioned schema, run history, datasets and review records."""
import json
import os
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .adjudication import summarize_annotations


SCHEMA_VERSION = 3


class RunStore:
    def __init__(self, path=None):
        self.path = Path(path or os.getenv("SIGNALBENCH_DB_PATH", Path.home() / ".signalbench" / "runs.sqlite3")).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._migrate()

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def _migrate(self):
        with self._lock, self._connect() as db:
            current = int(db.execute("PRAGMA user_version").fetchone()[0])
            if current > SCHEMA_VERSION:
                raise RuntimeError(f"database schema {current} is newer than supported schema {SCHEMA_VERSION}")
            if current < 1:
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
                db.execute("PRAGMA user_version=1")
                current = 1
            if current < 2:
                db.execute("""CREATE TABLE IF NOT EXISTS annotations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, item_id TEXT NOT NULL,
                    annotator TEXT NOT NULL, label TEXT NOT NULL, rationale TEXT NOT NULL,
                    created_at TEXT NOT NULL)""")
                db.execute("""CREATE TABLE IF NOT EXISTS adjudications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, item_id TEXT NOT NULL,
                    final_label TEXT NOT NULL, adjudicator TEXT NOT NULL, rationale TEXT NOT NULL,
                    created_at TEXT NOT NULL)""")
                db.execute("CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at)")
                db.execute("CREATE INDEX IF NOT EXISTS idx_experiments_created ON experiments(created_at)")
                db.execute("CREATE INDEX IF NOT EXISTS idx_annotations_item ON annotations(item_id, created_at)")
                db.execute("CREATE INDEX IF NOT EXISTS idx_adjudications_item ON adjudications(item_id, created_at)")
                db.execute("PRAGMA user_version=2")
                current = 2
            if current < 3:
                db.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_annotations_unique_rater ON annotations(item_id, annotator)")
                db.execute("PRAGMA user_version=3")

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def add(self, workflow, payload, result):
        with self._lock, self._connect() as db:
            cursor = db.execute("INSERT INTO runs(created_at,workflow,input_json,result_json) VALUES(?,?,?,?)",
                (self._now(), workflow, json.dumps(payload), json.dumps(result)))
            return int(cursor.lastrowid)

    def list(self, limit=50):
        limit = max(1, min(int(limit), 200))
        with self._lock, self._connect() as db:
            rows = db.execute("SELECT id,created_at,workflow,input_json,result_json FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"id": r["id"], "created_at": r["created_at"], "workflow": r["workflow"],
                 "input": json.loads(r["input_json"]), "result": json.loads(r["result_json"])} for r in rows]

    def delete_run(self, run_id):
        with self._lock, self._connect() as db:
            cursor = db.execute("DELETE FROM runs WHERE id=?", (int(run_id),))
            return cursor.rowcount > 0

    def save_experiment(self, result, dataset_snapshot):
        dataset = result["dataset"]
        payload_json = json.dumps(dataset_snapshot, sort_keys=True, ensure_ascii=False)
        created_at = self._now()
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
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
        with self._lock, self._connect() as db:
            rows = db.execute("""SELECT experiment_id,created_at,dataset_name,dataset_version,dataset_sha256,
                model_name,metrics_json FROM experiments ORDER BY created_at DESC LIMIT ?""", (limit,)).fetchall()
        return [{"experiment_id": r["experiment_id"], "created_at": r["created_at"],
                 "dataset": {"name": r["dataset_name"], "version": r["dataset_version"], "sha256": r["dataset_sha256"]},
                 "model_name": r["model_name"], "metrics": json.loads(r["metrics_json"])} for r in rows]

    def get_experiment(self, experiment_id):
        with self._lock, self._connect() as db:
            row = db.execute("SELECT created_at,result_json FROM experiments WHERE experiment_id=?", (experiment_id,)).fetchone()
        if not row:
            return None
        result = json.loads(row["result_json"])
        result["created_at"] = row["created_at"]
        return result

    def delete_experiment(self, experiment_id):
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT dataset_name,dataset_version FROM experiments WHERE experiment_id=?", (experiment_id,)).fetchone()
            if not row:
                return False
            db.execute("DELETE FROM experiments WHERE experiment_id=?", (experiment_id,))
            db.execute("""DELETE FROM dataset_versions WHERE dataset_name=? AND dataset_version=?
                AND NOT EXISTS (SELECT 1 FROM experiments WHERE dataset_name=? AND dataset_version=?)""",
                (row["dataset_name"], row["dataset_version"], row["dataset_name"], row["dataset_version"]))
            return True

    def list_dataset_versions(self):
        with self._lock, self._connect() as db:
            rows = db.execute("""SELECT dataset_name,dataset_version,content_sha256,created_at
                FROM dataset_versions ORDER BY created_at DESC""").fetchall()
        return [{"name": r["dataset_name"], "version": r["dataset_version"],
                 "sha256": r["content_sha256"], "created_at": r["created_at"]} for r in rows]

    def record_annotation(self, item_id, annotator, label, rationale=""):
        if not str(item_id).strip() or not str(annotator).strip() or not str(label).strip():
            raise ValueError("item_id, annotator and label are required")
        with self._lock, self._connect() as db:
            try:
                cursor = db.execute("""INSERT INTO annotations(item_id,annotator,label,rationale,created_at)
                    VALUES(?,?,?,?,?)""", (str(item_id), str(annotator), str(label), str(rationale), self._now()))
            except sqlite3.IntegrityError as exc:
                raise ValueError("annotator has already submitted a label for this item") from exc
            return int(cursor.lastrowid)

    def list_review_items(self, limit=200):
        with self._lock, self._connect() as db:
            rows = db.execute("""SELECT item_id,annotator,label,rationale,created_at
                FROM annotations ORDER BY item_id,created_at""").fetchall()
            finals = db.execute("""SELECT a.item_id,a.final_label,a.adjudicator,a.rationale,a.created_at
                FROM adjudications a INNER JOIN (
                    SELECT item_id,MAX(id) AS max_id FROM adjudications GROUP BY item_id
                ) b ON a.id=b.max_id""").fetchall()
        grouped = {}
        for row in rows:
            grouped.setdefault(row["item_id"], []).append(dict(row))
        adjudicated = {row["item_id"]: dict(row) for row in finals}
        output = []
        for item_id, annotations in grouped.items():
            final = adjudicated.get(item_id)
            if final and final["created_at"] < annotations[-1]["created_at"]:
                final = None  # A newer annotation reopens a previously adjudicated item.
            summary = summarize_annotations(annotations, final["final_label"] if final else None)
            summary["annotations"] = annotations
            if final:
                summary["adjudication"] = final
            output.append(summary)
        output = [row for row in output if row["disagreement"] and row["status"] != "adjudicated"]
        return output[:max(1, min(int(limit), 500))]

    def adjudicate(self, item_id, final_label, adjudicator, rationale):
        item_id, final_label, adjudicator, rationale = map(str, (item_id, final_label, adjudicator, rationale))
        if not item_id.strip() or not final_label.strip() or not adjudicator.strip():
            raise ValueError("item_id, final_label and adjudicator are required")
        if len(rationale.strip()) < 5:
            raise ValueError("adjudication rationale must contain at least five characters")
        with self._lock, self._connect() as db:
            exists = db.execute("SELECT 1 FROM annotations WHERE item_id=? LIMIT 1", (item_id,)).fetchone()
            if not exists:
                raise ValueError("no annotations exist for this item_id")
            cursor = db.execute("""INSERT INTO adjudications(item_id,final_label,adjudicator,rationale,created_at)
                VALUES(?,?,?,?,?)""", (item_id, final_label, adjudicator, rationale, self._now()))
            return int(cursor.lastrowid)

    def adjudication_history(self, item_id):
        with self._lock, self._connect() as db:
            rows = db.execute("""SELECT item_id,final_label,adjudicator,rationale,created_at
                FROM adjudications WHERE item_id=? ORDER BY id""", (str(item_id),)).fetchall()
        return [dict(row) for row in rows]

    def delete_item(self, item_id):
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            a = db.execute("DELETE FROM annotations WHERE item_id=?", (str(item_id),)).rowcount
            b = db.execute("DELETE FROM adjudications WHERE item_id=?", (str(item_id),)).rowcount
            return (a + b) > 0

    def purge_older_than(self, days):
        days = int(days)
        if not 1 <= days <= 3650:
            raise ValueError("days must be between 1 and 3650")
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            runs = db.execute("DELETE FROM runs WHERE created_at < ?", (cutoff,)).rowcount
            experiments = db.execute("DELETE FROM experiments WHERE created_at < ?", (cutoff,)).rowcount
            annotations = db.execute("DELETE FROM annotations WHERE created_at < ?", (cutoff,)).rowcount
            adjudications = db.execute("DELETE FROM adjudications WHERE created_at < ?", (cutoff,)).rowcount
            datasets = db.execute("""DELETE FROM dataset_versions
                WHERE created_at < ? AND NOT EXISTS (
                    SELECT 1 FROM experiments e
                    WHERE e.dataset_name=dataset_versions.dataset_name
                      AND e.dataset_version=dataset_versions.dataset_version)""", (cutoff,)).rowcount
        return {"runs_deleted": runs, "experiments_deleted": experiments,
                "annotations_deleted": annotations, "adjudications_deleted": adjudications,
                "dataset_versions_deleted": datasets}
