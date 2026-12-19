"""Statistical measurement utilities for annotation and model evaluation."""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence


def wilson_interval(successes: int, total: int, z: float = 1.96) -> dict[str, float] | None:
    """Return a Wilson score interval for a binomial proportion (95% by default)."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError("require 0 <= successes <= total")
    if total == 0:
        return None
    if not math.isfinite(z) or z <= 0:
        raise ValueError("z must be a positive finite number")
    p = successes / total
    z2 = z * z
    denominator = 1 + z2 / total
    centre = (p + z2 / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) / total) + (z2 / (4 * total * total))) / denominator
    return {"lower": round(max(0.0, centre - margin), 6),
            "upper": round(min(1.0, centre + margin), 6), "confidence_level": 0.95}


def _cohen_value(rater_a: Sequence[str], rater_b: Sequence[str]) -> tuple[float, float, float]:
    n = len(rater_a)
    categories = set(rater_a) | set(rater_b)
    a_counts, b_counts = Counter(rater_a), Counter(rater_b)
    observed = sum(a == b for a, b in zip(rater_a, rater_b)) / n
    expected = sum((a_counts[c] / n) * (b_counts[c] / n) for c in categories)
    value = (1.0 if observed == 1.0 else 0.0) if math.isclose(expected, 1.0) else (observed - expected) / (1 - expected)
    return max(-1.0, min(1.0, value)), observed, expected


def cohens_kappa(rater_a: Sequence[str], rater_b: Sequence[str]) -> dict:
    """Calculate nominal Cohen's kappa for two aligned annotator label vectors."""
    a, b = [str(x) for x in rater_a], [str(x) for x in rater_b]
    if not a or len(a) != len(b):
        raise ValueError("raters must provide equal, non-empty label vectors")
    value, observed, expected = _cohen_value(a, b)
    agreements = sum(x == y for x, y in zip(a, b))
    return {
        "metric": "cohens_kappa", "value": round(value, 6),
        "observed_agreement": round(observed, 6),
        "expected_agreement": round(expected, 6),
        "observed_agreement_95_ci": wilson_interval(agreements, len(a)),
        "items": len(a), "categories": sorted(set(a) | set(b)),
        "interpretation": "Chance-corrected nominal agreement; interpret in context of label prevalence and task design.",
        "degenerate_expected_agreement": math.isclose(expected, 1.0),
    }


def fleiss_kappa(ratings: Sequence[Sequence[str]]) -> dict:
    """Calculate Fleiss' kappa from one fixed-size row of ratings per item."""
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
    p_bar = sum(item_agreements) / item_count
    p_categories = {category: category_totals[category] / total_ratings for category in categories}
    p_expected = sum(value * value for value in p_categories.values())
    value = (1.0 if math.isclose(p_bar, 1.0) else 0.0) if math.isclose(p_expected, 1.0) else (p_bar - p_expected) / (1 - p_expected)
    return {
        "metric": "fleiss_kappa", "value": round(max(-1.0, min(1.0, value)), 6),
        "mean_observed_agreement": round(p_bar, 6), "expected_agreement": round(p_expected, 6),
        "items": item_count, "raters_per_item": raters_per_item, "categories": categories,
        "interpretation": "Chance-corrected nominal agreement for multiple raters with a fixed rating count per item.",
        "degenerate_expected_agreement": math.isclose(p_expected, 1.0),
    }


def classification_report(y_true: Sequence[str], y_pred: Sequence[str],
                          labels: Sequence[str] | None = None) -> dict:
    """Return accuracy, per-class precision/recall/F1 and a labelled confusion matrix."""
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
                            "f1": round(f1, 6), "support": support}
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
