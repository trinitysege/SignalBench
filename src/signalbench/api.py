"""Local REST API built on FastAPI. Install with pip install -e '.[api]'."""
from typing import Any
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from . import core, measurement, benchmark
from .storage import RunStore
from .local_model import chat as local_chat

app = FastAPI(title="SignalBench API", version="0.2.0",
              description="Local AI data annotation, measurement and evaluation workflows")
_store = RunStore()
_classifier = None


class ResponseRequest(BaseModel):
    prompt: str
    response: str
    reference_terms: list[str] = Field(default_factory=list, max_length=200)
    prohibited_terms: list[str] = Field(default_factory=list, max_length=200)
    min_words: int = Field(default=5, ge=0, le=10000)


class SearchRequest(BaseModel):
    results: list[dict[str, Any]] = Field(max_length=10000)
    k: int = Field(default=5, ge=1, le=1000)


class SpeechRequest(BaseModel):
    segments: list[dict[str, Any]] = Field(max_length=10000)


class TextRequest(BaseModel):
    text: str = Field(max_length=100000)


class ChatbotRequest(BaseModel):
    response: str = Field(max_length=100000)
    required: list[str] = Field(default_factory=list, max_length=200)
    forbidden: list[str] = Field(default_factory=list, max_length=200)
    max_words: int = Field(default=200, ge=0, le=100000)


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
    model: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=20000)
    system: str | None = Field(default=None, max_length=10000)
    timeout: int = Field(default=90, ge=1, le=300)


class CohenAgreementRequest(BaseModel):
    rater_a: list[str] = Field(min_length=1, max_length=10000)
    rater_b: list[str] = Field(min_length=1, max_length=10000)


class FleissAgreementRequest(BaseModel):
    ratings: list[list[str]] = Field(min_length=1, max_length=10000)


class TextBenchmarkRequest(BaseModel):
    dataset_name: str = Field(min_length=1, max_length=80)
    dataset_version: str = Field(min_length=1, max_length=40)
    train_records: list[dict[str, Any]] = Field(min_length=1, max_length=10000)
    test_records: list[dict[str, Any]] = Field(min_length=1, max_length=5000)
    config: dict[str, Any] = Field(default_factory=dict)


def _record(workflow: str, request: BaseModel | dict[str, Any], result: dict[str, Any]):
    payload = request.model_dump() if hasattr(request, "model_dump") else request.dict() if hasattr(request, "dict") else request
    run_id = _store.add(workflow, payload, result)
    return {**result, "run_id": run_id}


@app.get("/health")
def health():
    return {"status": "ok", "service": "signalbench", "version": "0.2.0"}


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


@app.post("/v1/measurement/agreement/cohen")
def cohen_agreement(request: CohenAgreementRequest):
    try:
        result = measurement.cohens_kappa(request.rater_a, request.rater_b)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _record("cohens_kappa", request, result)


@app.post("/v1/measurement/agreement/fleiss")
def fleiss_agreement(request: FleissAgreementRequest):
    try:
        result = measurement.fleiss_kappa(request.ratings)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _record("fleiss_kappa", request, result)


@app.post("/v1/benchmark/naive-bayes")
def naive_bayes_benchmark(request: TextBenchmarkRequest):
    try:
        result = benchmark.run_text_classifier_benchmark(
            request.dataset_name, request.dataset_version, request.train_records,
            request.test_records, request.config)
        _store.save_experiment(result, {"train": request.train_records, "test": request.test_records})
    except ValueError as exc:
        code = 409 if "version already exists" in str(exc) else 422
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return _record("classification_benchmark", request, result)


@app.get("/v1/experiments")
def list_experiments(limit: int = Query(default=25, ge=1, le=100)):
    return {"experiments": _store.list_experiments(limit)}


@app.get("/v1/experiments/{experiment_id}")
def get_experiment(experiment_id: str):
    result = _store.get_experiment(experiment_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return result


@app.get("/v1/datasets/versions")
def list_dataset_versions():
    return {"datasets": _store.list_dataset_versions()}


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
