from fastapi.testclient import TestClient
from signalbench.api import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.json()["status"] == "ok"
    assert response.json()["version"] == "0.2.0"


def test_response_evaluation():
    response = client.post("/v1/responses/evaluate", json={
        "prompt": "reset password", "response": "Open Settings and select Security now",
        "reference_terms": ["Settings", "Security"],
    })
    assert response.status_code == 200
    assert response.json()["dimensions"]["reference_coverage"] == 1.0
    assert "run_id" in response.json()


def test_search_evaluation():
    response = client.post("/v1/search/evaluate", json={
        "results": [{"relevance": 3}, {"relevance": 0}, {"relevance": 1}], "k": 3
    })
    assert response.status_code == 200
    assert "ndcg_at_k" in response.json()


def test_annotation_endpoint():
    response = client.post("/v1/annotation/suggest", json={"text": "charged twice for invoice"})
    assert response.json()["label"] == "billing"


def test_ml_train_and_predict():
    trained = client.post("/v1/ml/train", json={
        "texts": ["invoice payment refund", "password login account", "app bug crash"],
        "labels": ["billing", "account", "technical"]
    })
    assert trained.status_code == 200
    prediction = client.post("/v1/ml/predict", json={"texts": ["refund this invoice"]})
    assert prediction.status_code == 200
    assert prediction.json()["predictions"][0]["label"] == "billing"


def test_run_history_endpoint():
    response = client.get("/v1/runs")
    assert response.status_code == 200
    assert "runs" in response.json()


def test_cohen_agreement_endpoint():
    response = client.post("/v1/measurement/agreement/cohen", json={
        "rater_a": ["pass", "fail", "pass", "pass"],
        "rater_b": ["pass", "fail", "fail", "pass"],
    })
    assert response.status_code == 200
    assert response.json()["metric"] == "cohens_kappa"


def test_fleiss_agreement_endpoint():
    response = client.post("/v1/measurement/agreement/fleiss", json={
        "ratings": [["a", "a", "b"], ["b", "b", "b"], ["a", "a", "a"]]
    })
    assert response.status_code == 200
    assert "value" in response.json()


def test_benchmark_endpoint_and_experiment_registry():
    response = client.post("/v1/benchmark/naive-bayes", json={
        "dataset_name": "api-test-support-intents",
        "dataset_version": "1.0.0",
        "train_records": [
            {"text": "invoice payment refund", "label": "billing"},
            {"text": "password login account", "label": "account"},
            {"text": "application error crash", "label": "technical"},
        ],
        "test_records": [
            {"text": "refund an invoice", "label": "billing"},
            {"text": "reset my password", "label": "account"},
        ],
    })
    assert response.status_code == 200
    experiment_id = response.json()["experiment_id"]
    assert client.get("/v1/experiments/" + experiment_id).status_code == 200
    assert client.get("/v1/experiments").status_code == 200
    assert client.get("/v1/datasets/versions").status_code == 200


def test_benchmark_rejects_dataset_version_reuse_with_different_content():
    base = {
        "dataset_name": "api-test-version-conflict",
        "dataset_version": "1.0.0",
        "train_records": [
            {"text": "invoice payment refund", "label": "billing"},
            {"text": "password login account", "label": "account"},
        ],
        "test_records": [{"text": "refund invoice", "label": "billing"}],
    }
    first = client.post("/v1/benchmark/naive-bayes", json=base)
    assert first.status_code == 200
    base["test_records"] = [{"text": "changed record", "label": "billing"}]
    second = client.post("/v1/benchmark/naive-bayes", json=base)
    assert second.status_code == 409
