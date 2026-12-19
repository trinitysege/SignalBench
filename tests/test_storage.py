import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from signalbench.storage import RunStore


def test_database_schema_migration_from_legacy_runs_table(tmp_path):
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
            workflow TEXT NOT NULL, input_json TEXT NOT NULL, result_json TEXT NOT NULL)""")
        db.execute("PRAGMA user_version=0")
    store = RunStore(path)
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 3
    store.add("test", {"safe": True}, {"status": "ok"})
    assert len(store.list()) == 1


def test_annotation_disagreement_adjudication_and_deletion(tmp_path):
    store = RunStore(tmp_path / "reviews.sqlite3")
    store.record_annotation("item-1", "reviewer-a", "billing", "invoice issue")
    store.record_annotation("item-1", "reviewer-b", "account", "login issue")
    queue = store.list_review_items()
    assert len(queue) == 1
    assert queue[0]["tie"]
    store.adjudicate("item-1", "billing", "senior-reviewer", "Evidence supports billing classification")
    assert store.list_review_items() == []
    assert len(store.adjudication_history("item-1")) == 1
    store.record_annotation("item-1", "reviewer-c", "delivery", "A new second-stage review")
    assert len(store.list_review_items()) == 1
    assert store.delete_item("item-1")
    assert store.list_review_items() == []


def test_duplicate_active_annotation_from_same_annotator_is_rejected(tmp_path):
    store = RunStore(tmp_path / "reviews.sqlite3")
    store.record_annotation("item", "reviewer-a", "billing")
    with pytest.raises(ValueError, match="already submitted"):
        store.record_annotation("item", "reviewer-a", "account")


def test_adjudication_requires_existing_item_and_rationale(tmp_path):
    store = RunStore(tmp_path / "reviews.sqlite3")
    with pytest.raises(ValueError):
        store.adjudicate("missing", "billing", "reviewer", "reason is clear")
    store.record_annotation("item", "reviewer", "billing")
    with pytest.raises(ValueError):
        store.adjudicate("item", "billing", "reviewer", "no")


def test_concurrent_writes_are_serialized(tmp_path):
    store = RunStore(tmp_path / "parallel.sqlite3")
    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(lambda n: store.add("test", {"n": n}, {"ok": True}), range(40)))
    assert len(set(ids)) == 40
    assert len(store.list(100)) == 40


def test_privacy_purge_removes_old_run_and_annotations(tmp_path):
    path = tmp_path / "retention.sqlite3"
    store = RunStore(path)
    store.add("test", {"text": "sample"}, {"status": "ok"})
    store.record_annotation("old-item", "reviewer", "billing")
    old = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()
    with sqlite3.connect(path) as db:
        db.execute("UPDATE runs SET created_at=?", (old,))
        db.execute("UPDATE annotations SET created_at=?", (old,))
    result = store.purge_older_than(1)
    assert result["runs_deleted"] == 1
    assert result["annotations_deleted"] == 1
    assert store.list() == []


def test_privacy_purge_rejects_invalid_days(tmp_path):
    store = RunStore(tmp_path / "retention.sqlite3")
    with pytest.raises(ValueError):
        store.purge_older_than(0)


def test_deleting_experiment_removes_unreferenced_dataset_snapshot(tmp_path):
    store = RunStore(tmp_path / "experiments.sqlite3")
    result = {
        "experiment_id": "exp-1", "dataset": {"name": "d", "version": "1", "sha256": "hash"},
        "model_name": "naive_bayes", "configuration": {}, "metrics": {}
    }
    store.save_experiment(result, {"train": [], "test": []})
    assert len(store.list_dataset_versions()) == 1
    assert store.delete_experiment("exp-1")
    assert store.list_dataset_versions() == []
