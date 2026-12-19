from fastapi.testclient import TestClient
from signalbench.api import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["version"] == "0.3.0"


def test_response_evaluation_and_run_history():
    response = client.post("/v1/responses/evaluate", json={
        "prompt": "reset password", "response": "Open Settings and select Security now",
        "reference_terms": ["Settings", "Security"],
    })
    assert response.status_code == 200
    assert response.json()["dimensions"]["reference_coverage"] == 1.0
    assert client.get("/v1/runs").json()["runs"]


def test_cohen_nominal_and_weighted_endpoints():
    nominal = client.post("/v1/measurement/agreement/cohen", json={
        "rater_a": ["yes", "yes", "no", "no", "yes", "no"],
        "rater_b": ["yes", "no", "no", "no", "yes", "yes"],
    })
    assert nominal.status_code == 200
    assert nominal.json()["value"] == round(1 / 3, 6)
    weighted = client.post("/v1/measurement/agreement/cohen", json={
        "rater_a": ["low", "low", "medium", "medium", "high", "high"],
        "rater_b": ["low", "medium", "medium", "high", "high", "high"],
        "weights": "linear", "categories": ["low", "medium", "high"],
    })
    assert weighted.status_code == 200
    assert weighted.json()["value"] == 0.625


def test_fleiss_endpoint():
    response = client.post("/v1/measurement/agreement/fleiss", json={
        "ratings": [["a", "a", "b"], ["b", "b", "b"], ["a", "a", "a"]]
    })
    assert response.status_code == 200
    assert "category_prevalence" in response.json()


def benchmark_payload():
    return {
        "dataset_name": "api-test-support-intents",
        "dataset_version": "1.0.0",
        "config": {"bootstrap_iterations": 100},
        "train_records": [
            {"text": "invoice payment refund", "label": "billing", "group_id": "g1"},
            {"text": "password login account", "label": "account", "group_id": "g2"},
            {"text": "application error crash", "label": "technical", "group_id": "g3"},
        ],
        "test_records": [
            {"text": "refund an invoice", "label": "billing", "group_id": "g4"},
            {"text": "reset my password", "label": "account", "group_id": "g5"},
        ],
    }


def test_benchmark_and_experiment_registry():
    response = client.post("/v1/benchmark/naive-bayes", json=benchmark_payload())
    assert response.status_code == 200
    data = response.json()
    assert data["metrics"]["naive_bayes"]["macro_f1_bootstrap_95_ci"]
    experiment_id = data["experiment_id"]
    assert client.get("/v1/experiments/" + experiment_id).status_code == 200
    assert client.get("/v1/experiments").status_code == 200
    assert client.get("/v1/datasets/versions").status_code == 200


def test_benchmark_rejects_dataset_version_content_reuse():
    payload = benchmark_payload()
    assert client.post("/v1/benchmark/naive-bayes", json=payload).status_code == 200
    payload["test_records"][0]["text"] = "changed but group-disjoint test record"
    assert client.post("/v1/benchmark/naive-bayes", json=payload).status_code == 409


def test_dataset_group_split_and_validation_endpoints():
    records = [
        {"text": "invoice payment record alpha", "label": "billing", "group_id": "g1"},
        {"text": "refund charge record beta", "label": "billing", "group_id": "g1"},
        {"text": "password reset account gamma", "label": "account", "group_id": "g2"},
        {"text": "account login record delta", "label": "account", "group_id": "g2"},
        {"text": "technical error record epsilon", "label": "technical", "group_id": "g3"},
        {"text": "application crash record zeta", "label": "technical", "group_id": "g3"},
        {"text": "delivery parcel record eta", "label": "delivery", "group_id": "g4"},
        {"text": "package courier record theta", "label": "delivery", "group_id": "g4"},
    ]
    split = client.post("/v1/datasets/split", json={"records": records, "test_fraction": 0.25, "seed": 4})
    assert split.status_code == 200
    assert split.json()["diagnostics"]["group_validation_available"]
    assert split.json()["diagnostics"]["overlapping_groups"] == []
    assert {x["group_id"] for x in split.json()["train_records"]}.isdisjoint(
        {x["group_id"] for x in split.json()["test_records"]})
    checked = client.post("/v1/datasets/validate", json={
        "train_records": split.json()["train_records"],
        "test_records": split.json()["test_records"],
    })
    assert checked.status_code == 200
    assert checked.json()["group_validation_available"]


def test_dataset_validator_detects_group_leakage():
    result = client.post("/v1/datasets/validate", json={
        "train_records": [{"text": "same data item in training", "label": "a", "group_id": "same"}],
        "test_records": [{"text": "different example test data", "label": "b", "group_id": "same"}],
    })
    assert result.status_code == 200
    assert not result.json()["valid"]
    assert result.json()["overlapping_groups"] == ["same"]


def test_adjudication_workflow_and_deletion():
    assert client.post("/v1/reviews/annotations", json={
        "item_id": "ticket-17", "annotator": "rater-a", "label": "billing"
    }).status_code == 200
    assert client.post("/v1/reviews/annotations", json={
        "item_id": "ticket-17", "annotator": "rater-b", "label": "account"
    }).status_code == 200
    queue = client.get("/v1/reviews/disagreements").json()["items"]
    assert queue[0]["item_id"] == "ticket-17"
    result = client.post("/v1/reviews/adjudications", json={
        "item_id": "ticket-17", "final_label": "billing",
        "adjudicator": "senior-reviewer", "rationale": "The account notes show an invoice problem."
    })
    assert result.status_code == 200
    assert client.get("/v1/reviews/disagreements").json()["items"] == []
    assert len(client.get("/v1/reviews/ticket-17/history").json()["history"]) == 1
    # A second rating by the same annotator cannot inflate the consensus vote.
    duplicate = client.post("/v1/reviews/annotations", json={
        "item_id": "ticket-17", "annotator": "rater-a", "label": "technical"
    })
    assert duplicate.status_code == 422
    assert client.delete("/v1/reviews/items/ticket-17").json()["deleted"]


def test_privacy_controls_and_request_limits():
    assert client.post("/v1/privacy/purge", json={"older_than_days": 0}).status_code == 422
    oversized = client.post("/v1/annotation/suggest", content="{}", headers={
        "content-type": "application/json", "content-length": str(2 * 1024 * 1024 + 1)
    })
    assert oversized.status_code == 413
    long_text = client.post("/v1/annotation/suggest", json={"text": "x" * 20001})
    assert long_text.status_code == 422


def test_run_and_experiment_delete():
    run = client.post("/v1/annotation/suggest", json={"text": "refund invoice"})
    assert client.delete(f"/v1/runs/{run.json()['run_id']}").status_code == 200
    benchmark = client.post("/v1/benchmark/naive-bayes", json=benchmark_payload())
    experiment_id = benchmark.json()["experiment_id"]
    assert client.delete("/v1/experiments/" + experiment_id).status_code == 200
