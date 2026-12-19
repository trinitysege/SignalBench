"""Local REST API built on FastAPI. Install with pip install -e '.[api]'."""
from typing import Any
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from . import core
from .storage import RunStore
from .local_model import chat as local_chat

app = FastAPI(title="SignalBench API", version="0.1.0",
              description="Local AI data annotation and evaluation workflows")
_store = RunStore()
_classifier = None

class ResponseRequest(BaseModel):
    prompt: str
    response: str
    reference_terms: list[str] = Field(default_factory=list)
    prohibited_terms: list[str] = Field(default_factory=list)
    min_words: int = 5
class SearchRequest(BaseModel):
    results: list[dict[str, Any]]
    k: int = 5
class SpeechRequest(BaseModel):
    segments: list[dict[str, Any]]
class TextRequest(BaseModel):
    text: str
class ChatbotRequest(BaseModel):
    response: str
    required: list[str] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)
    max_words: int = 200
class TicketRequest(BaseModel):
    ticket: dict[str, Any]
class BatchResponseRequest(BaseModel):
    items: list[ResponseRequest] = Field(max_length=500)
class MLTrainRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=5000)
    labels: list[str] = Field(min_length=1, max_length=5000)
class MLPredictRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=500)
class LocalChatRequest(BaseModel):
    model: str
    prompt: str
    system: str | None = None
    timeout: int = Field(default=90, ge=1, le=300)

def _record(workflow: str, request: BaseModel | dict[str, Any], result: dict[str, Any]):
    payload = request.model_dump() if hasattr(request, "model_dump") else request.dict() if hasattr(request, "dict") else request
    run_id = _store.add(workflow, payload, result)
    return {**result, "run_id": run_id}

@app.get("/health")
def health():
    return {"status": "ok", "service": "signalbench"}

@app.get("/v1/runs")
def list_runs(limit: int = Query(default=50, ge=1, le=200)):
    return {"runs": _store.list(limit)}

@app.get("/v1/runs/summary")
def runs_summary():
    runs = _store.list(200)
    return {"run_count": len(runs),
            "workflow_counts": {name: sum(row["workflow"] == name for row in runs)
                                for name in sorted({row["workflow"] for row in runs})}}

@app.post("/v1/annotation/suggest")
def annotation_suggest(request: TextRequest):
    return _record("annotation", request, core.suggest_label(request.text))

@app.post("/v1/responses/evaluate")
def response_evaluate(request: ResponseRequest):
    result = core.evaluate_response(request.prompt, request.response, request.reference_terms,
                                    request.prohibited_terms, request.min_words)
    return _record("response_evaluation", request, result)

@app.post("/v1/responses/evaluate-batch")
def response_batch(request: BatchResponseRequest):
    rows = [core.evaluate_response(x.prompt, x.response, x.reference_terms, x.prohibited_terms, x.min_words)
            for x in request.items]
    return _record("response_batch", request, {"count": len(rows), "results": rows,
                                                "summary": core.analytics_summary(rows)})

@app.post("/v1/search/evaluate")
def search_evaluate(request: SearchRequest):
    try:
        return _record("search_relevance", request, core.evaluate_search(request.results, request.k))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@app.post("/v1/speech/check")
def speech_check(request: SpeechRequest):
    return _record("speech_qa", request, core.check_speech_segments(request.segments))

@app.post("/v1/moderation/scan")
def moderation_scan(request: TextRequest):
    return _record("moderation", request, core.scan_moderation(request.text))

@app.post("/v1/chatbot/test")
def chatbot_test(request: ChatbotRequest):
    return _record("chatbot_test", request, core.run_chatbot_tests(
        request.response, request.required, request.forbidden, request.max_words))

@app.post("/v1/workflows/route")
def workflow_route(request: TicketRequest):
    return _record("workflow", request, core.route_ticket(request.ticket))

@app.post("/v1/analytics/summary")
def analytics(request: dict[str, Any]):
    return _record("analytics", request, core.analytics_summary(request.get("records", [])))

@app.post("/v1/ml/train")
def ml_train(request: MLTrainRequest):
    global _classifier
    if len(request.texts) != len(request.labels):
        raise HTTPException(status_code=422, detail="texts and labels must have equal length")
    _classifier = core.NaiveBayesTextClassifier().fit(request.texts, request.labels)
    result = {"status": "trained", "training_records": len(request.texts),
              "class_count": len(_classifier.labels), "vocabulary_size": len(_classifier.vocabulary),
              "notice": "In-memory baseline model; retrain after restarting the API."}
    return _record("ml_train", request, result)

@app.post("/v1/ml/predict")
def ml_predict(request: MLPredictRequest):
    if _classifier is None:
        raise HTTPException(status_code=409, detail="Train the model first using POST /v1/ml/train")
    result = {"predictions": [{"text": text, "label": _classifier.predict(text)} for text in request.texts]}
    return _record("ml_predict", request, result)

@app.post("/v1/local-model/chat")
def local_model_chat(request: LocalChatRequest):
    try:
        result = local_chat(request.model, request.prompt, request.system, request.timeout)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _record("local_model_chat", request, result)
