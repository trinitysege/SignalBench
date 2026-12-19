"""Local REST API for evaluation, dataset governance and human review.

By default the service binds to loopback. Do not expose it to untrusted networks
without authentication, TLS and a deployment-specific security review.
"""
import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import benchmark, core, dataset, measurement
from .local_model import chat as local_chat
from .observability import log_event
from .storage import RunStore

app = FastAPI(title="SignalBench API", version="0.3.0",
              description="Local AI data quality, measurement and review workflows")
_store = RunStore()
_classifier = None
logger = logging.getLogger("signalbench")


@app.middleware("http")
async def enforce_request_size(request: Request, call_next):
    limit = 2 * 1024 * 1024
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > limit:
        return JSONResponse(status_code=413, content={"detail": "request body exceeds 2 MiB limit"})
    body = await request.body()
    if len(body) > limit:
        return JSONResponse(status_code=413, content={"detail": "request body exceeds 2 MiB limit"})

    async def replay_body():
        return {"type": "http.request", "body": body, "more_body": False}

    request._receive = replay_body
    return await call_next(request)


class ResponseRequest(BaseModel):
    prompt: str = Field(max_length=20000)
    response: str = Field(max_length=50000)
    reference_terms: list[str] = Field(default_factory=list, max_length=200)
    prohibited_terms: list[str] = Field(default_factory=list, max_length=200)
    min_words: int = Field(default=5, ge=0, le=10000)


class SearchRequest(BaseModel):
    results: list[dict[str, Any]] = Field(max_length=5000)
    k: int = Field(default=5, ge=1, le=1000)


class SpeechRequest(BaseModel):
    segments: list[dict[str, Any]] = Field(max_length=5000)


class TextRequest(BaseModel):
    text: str = Field(max_length=20000)


class ChatbotRequest(BaseModel):
    response: str = Field(max_length=20000)
    required: list[str] = Field(default_factory=list, max_length=200)
    forbidden: list[str] = Field(default_factory=list, max_length=200)
    max_words: int = Field(default=200, ge=0, le=100000)


class TicketRequest(BaseModel):
    ticket: dict[str, Any]


class BatchResponseRequest(BaseModel):
    items: list[ResponseRequest] = Field(max_length=200)


class MLTrainRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=2000)
    labels: list[str] = Field(min_length=1, max_length=2000)


class MLPredictRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=200)


class LocalChatRequest(BaseModel):
    model: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=10000)
    system: str | None = Field(default=None, max_length=5000)
    timeout: int = Field(default=90, ge=1, le=300)


class CohenAgreementRequest(BaseModel):
    rater_a: list[str] = Field(min_length=1, max_length=10000)
    rater_b: list[str] = Field(min_length=1, max_length=10000)
    weights: str | None = None
    categories: list[str] | None = Field(default=None, max_length=100)


class FleissAgreementRequest(BaseModel):
    ratings: list[list[str]] = Field(min_length=1, max_length=5000)


class BenchmarkRecord(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    label: str = Field(min_length=1, max_length=200)
    group_id: str | None = Field(default=None, max_length=200)
    record_id: str | None = Field(default=None, max_length=200)


class TextBenchmarkRequest(BaseModel):
    dataset_name: str = Field(min_length=1, max_length=80)
    dataset_version: str = Field(min_length=1, max_length=40)
    train_records: list[BenchmarkRecord] = Field(min_length=1, max_length=10000)
    test_records: list[BenchmarkRecord] = Field(min_length=1, max_length=5000)
    config: dict[str, Any] = Field(default_factory=dict)


class DatasetValidationRequest(BaseModel):
    train_records: list[BenchmarkRecord] = Field(min_length=1, max_length=10000)
    test_records: list[BenchmarkRecord] = Field(min_length=1, max_length=5000)
    group_field: str = Field(default="group_id", max_length=80)
    near_duplicate_threshold: float = Field(default=0.9, gt=0, le=1)


class DatasetSplitRequest(BaseModel):
    records: list[BenchmarkRecord] = Field(min_length=2, max_length=15000)
    test_fraction: float = Field(default=0.2, gt=0, lt=1)
    seed: int = Field(default=42, ge=0, le=2147483647)
    group_field: str = Field(default="group_id", max_length=80)


class AnnotationRequest(BaseModel):
    item_id: str = Field(min_length=1, max_length=200)
    annotator: str = Field(min_length=1, max_length=120)
    label: str = Field(min_length=1, max_length=200)
    rationale: str = Field(default="", max_length=2000)


class AdjudicationRequest(BaseModel):
    item_id: str = Field(min_length=1, max_length=200)
    final_label: str = Field(min_length=1, max_length=200)
    adjudicator: str = Field(min_length=1, max_length=120)
    rationale: str = Field(min_length=5, max_length=4000)


class RetentionRequest(BaseModel):
    older_than_days: int = Field(ge=1, le=3650)


def _payload(request):
    return request.model_dump() if hasattr(request, "model_dump") else request.dict()


def _record(workflow: str, request: BaseModel | dict[str, Any], result: dict[str, Any]):
    payload = _payload(request) if isinstance(request, BaseModel) else request
    run_id = _store.add(workflow, payload, result)
    log_event("evaluation_saved", workflow=workflow, run_id=run_id)
    return {**result, "run_id": run_id}


def _records(rows):
    return [_payload(row) if isinstance(row, BaseModel) else row for row in rows]


@app.get("/health")
def health():
    return {"status": "ok", "service": "signalbench", "version": "0.3.0"}


@app.get("/v1/runs")
def list_runs(limit: int = Query(default=50, ge=1, le=200)):
    return {"runs": _store.list(limit)}


@app.delete("/v1/runs/{run_id}")
def delete_run(run_id: int):
    if not _store.delete_run(run_id):
        raise HTTPException(status_code=404, detail="Run not found")
    log_event("run_deleted", run_id=run_id)
    return {"deleted": True, "run_id": run_id}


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
        result = measurement.cohens_kappa(request.rater_a, request.rater_b,
                                          request.weights, request.categories)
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
    train, test = _records(request.train_records), _records(request.test_records)
    try:
        result = benchmark.run_text_classifier_benchmark(
            request.dataset_name, request.dataset_version, train, test, request.config)
        _store.save_experiment(result, {"train": train, "test": test})
    except ValueError as exc:
        message = str(exc)
        code = 409 if "version already exists" in message else 422
        raise HTTPException(status_code=code, detail=message) from exc
    run_id = _store.add("classification_benchmark",
        {"dataset_name": request.dataset_name, "dataset_version": request.dataset_version,
         "train_records": len(train), "test_records": len(test)},
        {"experiment_id": result["experiment_id"], "metrics": result["metrics"]})
    log_event("benchmark_saved", run_id=run_id, experiment_id=result["experiment_id"])
    return {**result, "run_id": run_id}


@app.post("/v1/datasets/validate")
def validate_splits(request: DatasetValidationRequest):
    try:
        result = dataset.validate_dataset_splits(
            _records(request.train_records), _records(request.test_records),
            request.group_field, request.near_duplicate_threshold)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _record("dataset_validation", {
        "train_count": len(request.train_records), "test_count": len(request.test_records),
        "group_field": request.group_field}, result)


@app.post("/v1/datasets/split")
def split_dataset(request: DatasetSplitRequest):
    try:
        result = dataset.group_aware_split(
            _records(request.records), request.test_fraction, request.seed, request.group_field)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    diagnostics = result.pop("diagnostics")
    run_id = _store.add("dataset_split", {
        "record_count": len(request.records), "test_fraction": request.test_fraction,
        "seed": request.seed, "group_field": request.group_field}, diagnostics)
    log_event("dataset_split_created", run_id=run_id, records=len(request.records))
    return {**result, "diagnostics": diagnostics, "run_id": run_id}


@app.get("/v1/experiments")
def list_experiments(limit: int = Query(default=25, ge=1, le=100)):
    return {"experiments": _store.list_experiments(limit)}


@app.get("/v1/experiments/{experiment_id}")
def get_experiment(experiment_id: str):
    result = _store.get_experiment(experiment_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return result


@app.delete("/v1/experiments/{experiment_id}")
def delete_experiment(experiment_id: str):
    if not _store.delete_experiment(experiment_id):
        raise HTTPException(status_code=404, detail="Experiment not found")
    log_event("experiment_deleted", experiment_id=experiment_id)
    return {"deleted": True, "experiment_id": experiment_id}


@app.get("/v1/datasets/versions")
def list_dataset_versions():
    return {"datasets": _store.list_dataset_versions()}


@app.post("/v1/reviews/annotations")
def add_annotation(request: AnnotationRequest):
    try:
        annotation_id = _store.record_annotation(
            request.item_id, request.annotator, request.label, request.rationale)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    log_event("annotation_recorded", annotation_id=annotation_id)
    return {"annotation_id": annotation_id, "status": "recorded"}


@app.get("/v1/reviews/disagreements")
def list_disagreements(limit: int = Query(default=200, ge=1, le=500)):
    return {"items": _store.list_review_items(limit)}


@app.post("/v1/reviews/adjudications")
def adjudicate(request: AdjudicationRequest):
    try:
        adjudication_id = _store.adjudicate(
            request.item_id, request.final_label, request.adjudicator, request.rationale)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    log_event("item_adjudicated", adjudication_id=adjudication_id)
    return {"adjudication_id": adjudication_id, "final_label": request.final_label,
            "status": "adjudicated"}


@app.get("/v1/reviews/{item_id}/history")
def adjudication_history(item_id: str):
    return {"history": _store.adjudication_history(item_id)}


@app.delete("/v1/reviews/items/{item_id}")
def delete_review_item(item_id: str):
    if not _store.delete_item(item_id):
        raise HTTPException(status_code=404, detail="Review item not found")
    log_event("review_item_deleted")
    return {"deleted": True}


@app.post("/v1/privacy/purge")
def purge_old_records(request: RetentionRequest):
    result = _store.purge_older_than(request.older_than_days)
    log_event("retention_purge_completed", days=request.older_than_days, **result)
    return {"retention_days": request.older_than_days, **result}


@app.post("/v1/ml/train")
def ml_train(request: MLTrainRequest):
    global _classifier
    if len(request.texts) != len(request.labels):
        raise HTTPException(status_code=422, detail="texts and labels must have equal length")
    if any(len(text) > 20000 for text in request.texts) or any(len(label) > 200 for label in request.labels):
        raise HTTPException(status_code=422, detail="training text or label exceeds allowed size")
    _classifier = core.NaiveBayesTextClassifier().fit(request.texts, request.labels)
    result = {"status": "trained", "training_records": len(request.texts),
              "class_count": len(_classifier.labels), "vocabulary_size": len(_classifier.vocabulary),
              "notice": "In-memory baseline model; retrain after restarting the API."}
    return _record("ml_train", {"training_records": len(request.texts)}, result)


@app.post("/v1/ml/predict")
def ml_predict(request: MLPredictRequest):
    if _classifier is None:
        raise HTTPException(status_code=409, detail="Train the model first using POST /v1/ml/train")
    result = {"predictions": [{"text": text, "label": _classifier.predict(text)} for text in request.texts]}
    return _record("ml_predict", {"prediction_count": len(request.texts)}, result)


@app.post("/v1/local-model/chat")
def local_model_chat(request: LocalChatRequest):
    try:
        result = local_chat(request.model, request.prompt, request.system, request.timeout)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _record("local_model_chat", {"model": request.model, "timeout": request.timeout}, result)
