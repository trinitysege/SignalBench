"""Local REST API built on FastAPI. Install with pip install -e '.[api]'."""
from typing import Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from . import core

app = FastAPI(title="SignalBench API", version="0.1.0",
              description="Local AI data annotation and evaluation workflows")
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

@app.get("/health")
def health():
    return {"status": "ok", "service": "signalbench"}

@app.post("/v1/annotation/suggest")
def annotation_suggest(request: TextRequest):
    return core.suggest_label(request.text)

@app.post("/v1/responses/evaluate")
def response_evaluate(request: ResponseRequest):
    return core.evaluate_response(request.prompt, request.response, request.reference_terms,
                                  request.prohibited_terms, request.min_words)

@app.post("/v1/responses/evaluate-batch")
def response_batch(request: BatchResponseRequest):
    rows = [core.evaluate_response(x.prompt, x.response, x.reference_terms, x.prohibited_terms, x.min_words)
            for x in request.items]
    return {"count": len(rows), "results": rows, "summary": core.analytics_summary(rows)}

@app.post("/v1/search/evaluate")
def search_evaluate(request: SearchRequest):
    try:
        return core.evaluate_search(request.results, request.k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@app.post("/v1/speech/check")
def speech_check(request: SpeechRequest):
    return core.check_speech_segments(request.segments)

@app.post("/v1/moderation/scan")
def moderation_scan(request: TextRequest):
    return core.scan_moderation(request.text)

@app.post("/v1/chatbot/test")
def chatbot_test(request: ChatbotRequest):
    return core.run_chatbot_tests(request.response, request.required, request.forbidden, request.max_words)

@app.post("/v1/workflows/route")
def workflow_route(request: TicketRequest):
    return core.route_ticket(request.ticket)

@app.post("/v1/analytics/summary")
def analytics(request: dict[str, Any]):
    return core.analytics_summary(request.get("records", []))

@app.post("/v1/ml/train")
def ml_train(request: MLTrainRequest):
    global _classifier
    if len(request.texts) != len(request.labels):
        raise HTTPException(status_code=422, detail="texts and labels must have equal length")
    _classifier = core.NaiveBayesTextClassifier().fit(request.texts, request.labels)
    return {"status": "trained", "training_records": len(request.texts),
            "class_count": len(_classifier.labels), "vocabulary_size": len(_classifier.vocabulary),
            "notice": "In-memory baseline model; retrain after restarting the API."}

@app.post("/v1/ml/predict")
def ml_predict(request: MLPredictRequest):
    if _classifier is None:
        raise HTTPException(status_code=409, detail="Train the model first using POST /v1/ml/train")
    return {"predictions": [{"text": text, "label": _classifier.predict(text)} for text in request.texts]}
