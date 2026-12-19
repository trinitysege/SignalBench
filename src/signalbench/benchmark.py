"""Reproducible, lightweight text-classification benchmark runner."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any, Sequence

from .core import NaiveBayesTextClassifier
from .measurement import classification_report


def canonical_json(value: Any) -> str:
    """Stable JSON representation used for content and experiment fingerprints."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def run_text_classifier_benchmark(dataset_name: str, dataset_version: str,
                                  train_records: Sequence[dict[str, Any]],
                                  test_records: Sequence[dict[str, Any]],
                                  config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train Naive Bayes and compare it with a majority-class baseline.

    The caller supplies an independent holdout split. The runner records the
    exact dataset fingerprint and configuration for reproducibility.
    """
    name, version = str(dataset_name).strip(), str(dataset_version).strip()
    train, test = list(train_records), list(test_records)
    if not name or len(name) > 80 or not version or len(version) > 40:
        raise ValueError("dataset_name and dataset_version must be non-empty and within their length limits")
    if not train or not test:
        raise ValueError("train_records and test_records must both be non-empty")
    for split_name, records in (("train", train), ("test", test)):
        for index, row in enumerate(records):
            if not isinstance(row, dict) or not str(row.get("text", "")).strip() or not str(row.get("label", "")).strip():
                raise ValueError(f"{split_name} record {index} requires non-empty text and label fields")
    train_texts = [str(row["text"]) for row in train]
    train_labels = [str(row["label"]) for row in train]
    test_texts = [str(row["text"]) for row in test]
    test_labels = [str(row["label"]) for row in test]
    settings = {"classifier": "multinomial_naive_bayes", "baseline": "majority_class",
                "holdout_policy": "caller_supplied", **(config or {})}
    config_sha = sha256_json(settings)
    snapshot = {"train": train, "test": test}
    dataset_sha = sha256_json({"dataset_name": name, "dataset_version": version, "snapshot": snapshot})

    model = NaiveBayesTextClassifier().fit(train_texts, train_labels)
    model_predictions = [model.predict(text) for text in test_texts]
    counts = Counter(train_labels)
    majority_label = sorted(counts, key=lambda label: (-counts[label], label))[0]
    majority_predictions = [majority_label] * len(test_labels)
    labels = sorted(set(train_labels) | set(test_labels) | set(model_predictions))
    model_metrics = classification_report(test_labels, model_predictions, labels)
    baseline_metrics = classification_report(test_labels, majority_predictions, labels)

    train_normalized = {text.strip().casefold() for text in train_texts}
    overlap_count = sum(text.strip().casefold() in train_normalized for text in test_texts)
    warnings = []
    if overlap_count:
        warnings.append("Exact normalized text overlap exists between train and test splits; inspect for leakage.")
    if set(test_labels) - set(train_labels):
        warnings.append("The holdout contains labels absent from training; the model cannot predict unseen classes.")
    metrics = {
        "naive_bayes": model_metrics, "majority_baseline": baseline_metrics,
        "accuracy_delta_vs_majority": round(model_metrics["accuracy"] - baseline_metrics["accuracy"], 6),
        "macro_f1_delta_vs_majority": round(model_metrics["macro_avg"]["f1"] - baseline_metrics["macro_avg"]["f1"], 6),
    }
    descriptor = {"dataset_sha256": dataset_sha, "config_sha256": config_sha,
                  "metrics": metrics, "model_name": "multinomial_naive_bayes"}
    experiment_id = "exp-" + sha256_json(descriptor)[:20]
    return {
        "experiment_id": experiment_id,
        "dataset": {"name": name, "version": version, "train_records": len(train),
                    "test_records": len(test), "sha256": dataset_sha},
        "model_name": "multinomial_naive_bayes", "configuration": settings,
        "configuration_sha256": config_sha, "metrics": metrics,
        "protocol": {"holdout_policy": "caller_supplied",
                     "train_test_exact_text_overlap": overlap_count,
                     "warnings": warnings, "labels": labels},
        "reproducibility": {"deterministic": True, "experiment_id_is_content_derived": True,
                            "dataset_version_is_immutable": True},
        "notice": "Synthetic/demo datasets are illustrative. Evaluate on representative, consented, independently labelled data before drawing real-world conclusions.",
    }
