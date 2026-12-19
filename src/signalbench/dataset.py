"""Dataset validation and group-aware split helpers."""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from typing import Any, Sequence


def normalize_text(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value).casefold()))


def _tokens(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(value).casefold()))


def validate_dataset_splits(train_records: Sequence[dict[str, Any]],
                            test_records: Sequence[dict[str, Any]],
                            group_field: str = "group_id",
                            near_duplicate_threshold: float = 0.9,
                            max_pair_checks: int = 100000) -> dict:
    """Inspect group leakage, duplicates, missing values and label balance."""
    train, test = list(train_records), list(test_records)
    if not isinstance(group_field, str) or not group_field.strip():
        raise ValueError("group_field must be a non-empty string")
    try:
        near_duplicate_threshold = float(near_duplicate_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("near_duplicate_threshold must be numeric") from exc
    if not 0 < near_duplicate_threshold <= 1:
        raise ValueError("near_duplicate_threshold must be in (0, 1]")
    if not train or not test:
        raise ValueError("train and test splits must both be non-empty")
    for name, rows in (("train", train), ("test", test)):
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"{name} record {index} must be an object")
            if not str(row.get("text", "")).strip() or not str(row.get("label", "")).strip():
                raise ValueError(f"{name} record {index} requires non-empty text and label")

    def group_values(rows):
        return [str(row[group_field]).strip() for row in rows
                if row.get(group_field) is not None and str(row[group_field]).strip()]
    train_group_values, test_group_values = group_values(train), group_values(test)
    train_groups, test_groups = set(train_group_values), set(test_group_values)
    group_overlap = sorted(train_groups & test_groups)
    group_coverage_complete = len(train_group_values) == len(train) and len(test_group_values) == len(test)

    def label_distribution(rows):
        counts = Counter(str(row["label"]) for row in rows)
        total = len(rows)
        return {label: {"count": counts[label], "fraction": round(counts[label] / total, 6)}
                for label in sorted(counts)}

    train_exact = Counter(normalize_text(row["text"]) for row in train)
    test_exact = Counter(normalize_text(row["text"]) for row in test)
    exact_keys = sorted(key for key in train_exact.keys() & test_exact.keys() if key)
    exact_duplicate_count = sum(min(train_exact[key], test_exact[key]) for key in exact_keys)

    near_duplicates = []
    pair_count = len(train) * len(test)
    near_scan_skipped = pair_count > max_pair_checks
    if not near_scan_skipped:
        test_sets = [(index, _tokens(row["text"]), row.get("record_id")) for index, row in enumerate(test)]
        for train_index, train_row in enumerate(train):
            left = _tokens(train_row["text"])
            if len(left) < 3:
                continue
            for test_index, right, right_id in test_sets:
                if right == left or len(right) < 3:
                    continue
                similarity = len(left & right) / max(len(left | right), 1)
                if similarity >= near_duplicate_threshold:
                    near_duplicates.append({
                        "train_record_id": train_row.get("record_id", train_index),
                        "test_record_id": right_id if right_id is not None else test_index,
                        "jaccard_similarity": round(similarity, 4),
                    })
                    if len(near_duplicates) >= 100:
                        break
            if len(near_duplicates) >= 100:
                break

    warnings = []
    if group_overlap:
        warnings.append("Group identifiers occur in both train and test splits.")
    if not group_coverage_complete:
        warnings.append(f"Group field '{group_field}' is missing on one or more records; group leakage cannot be fully assessed.")
    if exact_duplicate_count:
        warnings.append("Exact normalized text duplicates occur across train and test splits.")
    if near_duplicates:
        warnings.append("Near-duplicate text candidates occur across train and test splits.")
    if near_scan_skipped:
        warnings.append("Near-duplicate scan skipped because train/test pair count exceeded the safety limit.")
    return {
        "valid": group_coverage_complete and not group_overlap and exact_duplicate_count == 0
                 and not near_duplicates and not near_scan_skipped,
        "checks_complete": not near_scan_skipped,
        "group_validation_available": group_coverage_complete,
        "train_records": len(train), "test_records": len(test),
        "group_field": group_field,
        "train_group_count": len(train_groups), "test_group_count": len(test_groups),
        "overlapping_groups": group_overlap,
        "exact_duplicate_count": exact_duplicate_count,
        "exact_duplicate_examples": exact_keys[:20],
        "near_duplicate_count": len(near_duplicates),
        "near_duplicate_examples": near_duplicates,
        "near_duplicate_scan_skipped": near_scan_skipped,
        "label_distribution": {"train": label_distribution(train), "test": label_distribution(test)},
        "warnings": warnings,
        "notice": "Automated checks are diagnostic. They do not prove absence of entity leakage, temporal leakage or sampling bias.",
    }


def group_aware_split(records: Sequence[dict[str, Any]], test_fraction: float = 0.2,
                      seed: int = 42, group_field: str = "group_id") -> dict:
    """Create a deterministic split keeping each group wholly in one partition.

    This simple greedy splitter aims for the requested row count. It does not
    guarantee perfect class stratification; inspect returned distributions.
    """
    if not isinstance(group_field, str) or not group_field.strip():
        raise ValueError("group_field must be a non-empty string")
    rows = list(records)
    if len(rows) < 2:
        raise ValueError("at least two records are required")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"record {index} must be an object")
        group = row.get(group_field)
        if group is None or not str(group).strip():
            raise ValueError(f"record {index} is missing required group field '{group_field}'")
        groups[str(group)].append(row)
    if len(groups) < 2:
        raise ValueError("at least two distinct groups are required for a group-aware split")
    target = max(1, min(len(rows) - 1, round(len(rows) * test_fraction)))
    items = list(groups.items())
    random.Random(seed).shuffle(items)
    selected, selected_count = [], 0
    for group, members in items[:-1]:
        if abs((selected_count + len(members)) - target) <= abs(selected_count - target) or not selected:
            selected.append(group)
            selected_count += len(members)
        if selected_count >= target:
            break
    selected_set = set(selected)
    test = [row for row in rows if str(row[group_field]) in selected_set]
    train = [row for row in rows if str(row[group_field]) not in selected_set]
    diagnostics = validate_dataset_splits(train, test, group_field=group_field)
    return {"train_records": train, "test_records": test, "seed": seed,
            "test_fraction_requested": test_fraction,
            "test_fraction_actual": round(len(test) / len(rows), 6),
            "diagnostics": diagnostics}
