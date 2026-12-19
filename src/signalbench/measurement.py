"""Statistical measurement utilities for annotation and model evaluation."""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Sequence


def wilson_interval(successes: int, total: int, z: float = 1.96) -> dict[str, float] | None:
    """Return a Wilson score interval for a binomial proportion."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError("require 0 <= successes <= total")
    if total == 0:
        return None
    if not math.isfinite(z) or z <= 0:
        raise ValueError("z must be a positive finite number")
    p, z2 = successes / total, z * z
    denominator = 1 + z2 / total
    centre = (p + z2 / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) / total) + (z2 / (4 * total * total))) / denominator
    return {"lower": round(max(0.0, centre - margin), 6),
            "upper": round(min(1.0, centre + margin), 6),
            "confidence_level": round(1 - math.erfc(z / math.sqrt(2)), 6)}


def cohens_kappa(rater_a: Sequence[str], rater_b: Sequence[str],
                  weights: str | None = None, categories: Sequence[str] | None = None) -> dict:
    """Calculate nominal or weighted Cohen's kappa for two aligned raters.

    weights=None is nominal; 'linear' and 'quadratic' require an explicit
    ordered categories sequence. Category order is semantically significant.
    """
    a, b = [str(x) for x in rater_a], [str(x) for x in rater_b]
    if not a or len(a) != len(b):
        raise ValueError("raters must provide equal, non-empty label vectors")
    observed_categories = set(a) | set(b)
    ordered = [str(x) for x in categories] if categories is not None else []
    if weights is None:
        if categories is not None:
            raise ValueError("categories are only used with weighted kappa")
        ordered = sorted(observed_categories)
    else:
        if weights not in {"linear", "quadratic"}:
            raise ValueError("weights must be None, 'linear' or 'quadratic'")
        if len(ordered) < 2 or len(set(ordered)) != len(ordered):
            raise ValueError("weighted kappa requires at least two unique ordered categories")
        if not observed_categories.issubset(set(ordered)):
            raise ValueError("categories must include every observed rating")
    n, k = len(a), len(ordered)
    positions = {label: index for index, label in enumerate(ordered)}
    a_counts, b_counts = Counter(a), Counter(b)
    if weights is None:
        observed = sum(x == y for x, y in zip(a, b)) / n
        expected = sum((a_counts[c] / n) * (b_counts[c] / n) for c in ordered)
        observed_disagreement, expected_disagreement = 1 - observed, 1 - expected
        weighting = "nominal"
    else:
        power = 1 if weights == "linear" else 2
        def penalty(left: str, right: str) -> float:
            distance = abs(positions[left] - positions[right]) / (k - 1)
            return distance ** power
        observed_disagreement = sum(penalty(x, y) for x, y in zip(a, b)) / n
        expected_disagreement = sum(
            (a_counts[left] / n) * (b_counts[right] / n) * penalty(left, right)
            for left in ordered for right in ordered
        )
        observed, expected = 1 - observed_disagreement, 1 - expected_disagreement
        weighting = weights
    degenerate = math.isclose(expected_disagreement, 0.0)
    value = 1.0 if math.isclose(observed_disagreement, 0.0) else 0.0
    if not degenerate:
        value = 1 - observed_disagreement / expected_disagreement
    agreements = sum(x == y for x, y in zip(a, b))
    return {
        "metric": "cohens_kappa", "weighting": weighting,
        "value": round(max(-1.0, min(1.0, value)), 6),
        "observed_agreement": round(observed, 6),
        "expected_agreement": round(expected, 6),
        "observed_disagreement": round(observed_disagreement, 6),
        "expected_disagreement": round(expected_disagreement, 6),
        "observed_agreement_95_ci": wilson_interval(agreements, n),
        "items": n, "categories": ordered,
        "rater_a_prevalence": {c: round(a_counts[c] / n, 6) for c in ordered},
        "rater_b_prevalence": {c: round(b_counts[c] / n, 6) for c in ordered},
        "degenerate_expected_agreement": degenerate,
        "interpretation": "Chance-corrected agreement; interpret alongside raw agreement and category prevalence.",
    }


def fleiss_kappa(ratings: Sequence[Sequence[str]]) -> dict:
    """Calculate Fleiss' kappa for a fixed number of nominal ratings per item."""
    rows = [[str(value) for value in row] for row in ratings]
    if not rows:
        raise ValueError("ratings must contain at least one item")
    raters_per_item = len(rows[0])
    if raters_per_item < 2 or any(len(row) != raters_per_item for row in rows):
        raise ValueError("each item must have the same number of at least two ratings")
    categories = sorted({label for row in rows for label in row})
    if not categories:
        raise ValueError("at least one category is required")
    item_agreements, category_totals = [], Counter()
    for row in rows:
        counts = Counter(row)
        category_totals.update(counts)
        item_agreements.append((sum(count * count for count in counts.values()) - raters_per_item)
                               / (raters_per_item * (raters_per_item - 1)))
    item_count = len(rows)
    total_ratings = item_count * raters_per_item
    observed = sum(item_agreements) / item_count
    prevalence = {c: category_totals[c] / total_ratings for c in categories}
    expected = sum(value * value for value in prevalence.values())
    degenerate = math.isclose(expected, 1.0)
    value = 1.0 if math.isclose(observed, 1.0) else 0.0
    if not degenerate:
        value = (observed - expected) / (1 - expected)
    return {
        "metric": "fleiss_kappa", "value": round(max(-1.0, min(1.0, value)), 6),
        "mean_observed_agreement": round(observed, 6),
        "expected_agreement": round(expected, 6),
        "items": item_count, "raters_per_item": raters_per_item,
        "categories": categories,
        "category_prevalence": {c: round(v, 6) for c, v in prevalence.items()},
        "degenerate_expected_agreement": degenerate,
        "interpretation": "Chance-corrected nominal agreement for fixed-size multi-rater panels.",
    }


def classification_report(y_true: Sequence[str], y_pred: Sequence[str],
                          labels: Sequence[str] | None = None) -> dict:
    """Return accuracy, per-class metrics, prevalence and a confusion matrix."""
    actual, predicted = [str(x) for x in y_true], [str(x) for x in y_pred]
    if not actual or len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have equal, non-empty lengths")
    label_set = sorted(set(actual) | set(predicted) | set(labels or []))
    per_class = {}
    for label in label_set:
        tp = sum(a == label and p == label for a, p in zip(actual, predicted))
        fp = sum(a != label and p == label for a, p in zip(actual, predicted))
        fn = sum(a == label and p != label for a, p in zip(actual, predicted))
        support = sum(a == label for a in actual)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": round(precision, 6), "recall": round(recall, 6),
                            "f1": round(f1, 6), "support": support,
                            "prevalence": round(support / len(actual), 6)}
    n, correct = len(actual), sum(a == p for a, p in zip(actual, predicted))
    macro = {key: sum(row[key] for row in per_class.values()) / len(label_set)
             for key in ("precision", "recall", "f1")}
    weighted = {key: sum(row[key] * row["support"] for row in per_class.values()) / n
                for key in ("precision", "recall", "f1")}
    matrix = [[sum(a == true_label and p == pred_label for a, p in zip(actual, predicted))
               for pred_label in label_set] for true_label in label_set]
    return {
        "total": n, "correct": correct, "accuracy": round(correct / n, 6),
        "accuracy_95_ci": wilson_interval(correct, n),
        "macro_avg": {key: round(value, 6) for key, value in macro.items()},
        "weighted_avg": {key: round(value, 6) for key, value in weighted.items()},
        "per_class": per_class,
        "confusion_matrix": {"labels": label_set, "rows_true_columns_predicted": matrix},
    }


def bootstrap_macro_f1_interval(y_true: Sequence[str], y_pred: Sequence[str],
                                iterations: int = 1000, confidence: float = 0.95,
                                seed: int = 42) -> dict:
    """Percentile bootstrap CI for macro-F1 using paired, row-wise resampling."""
    actual, predicted = list(y_true), list(y_pred)
    if not actual or len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have equal, non-empty lengths")
    if not 100 <= iterations <= 10000:
        raise ValueError("iterations must be between 100 and 10000")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    rng = random.Random(seed)
    labels = sorted(set(actual) | set(predicted))
    values = []
    for _ in range(iterations):
        indices = [rng.randrange(len(actual)) for _ in actual]
        sample = classification_report([actual[i] for i in indices],
                                       [predicted[i] for i in indices], labels)
        values.append(sample["macro_avg"]["f1"])
    values.sort()
    alpha = (1 - confidence) / 2
    lower_index = max(0, min(len(values) - 1, int(math.floor(alpha * len(values)))))
    upper_index = max(0, min(len(values) - 1, int(math.ceil((1 - alpha) * len(values))) - 1))
    return {"metric": "macro_f1", "method": "paired_percentile_bootstrap",
            "lower": values[lower_index], "upper": values[upper_index],
            "confidence_level": confidence, "iterations": iterations, "seed": seed,
            "warning": "Small or imbalanced holdouts can produce unstable bootstrap intervals."}
