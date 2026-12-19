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

def test_search_evaluation():
    response = client.post("/v1/search/evaluate", json={
        "results": [{"relevance": 3}, {"relevance": 0}, {"relevance": 1}], "k": 3
    })
    assert response.status_code == 200
    assert "ndcg_at_k" in response.json()

def test_annotation_endpoint():
    response = client.post("/v1/annotation/suggest", json={"text": "charged twice for invoice"})
    assert response.json()["label"] == "billing"
