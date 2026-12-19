from fastapi.testclient import TestClient
from signalbench.api import app

client = TestClient(app)

def test_health():
    assert client.get("/health").json()["status"] == "ok"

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
