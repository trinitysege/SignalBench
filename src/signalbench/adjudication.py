"""Annotation consensus and adjudication helpers."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Sequence


def summarize_annotations(annotations: Sequence[dict], final_label: str | None = None) -> dict:
    """Summarize votes without silently resolving disagreements or ties."""
    if not annotations:
        raise ValueError("at least one annotation is required")
    labels = [str(row.get("label", "")).strip() for row in annotations]
    if any(not value for value in labels):
        raise ValueError("annotation labels must be non-empty")
    votes = Counter(labels)
    max_votes = max(votes.values())
    winners = sorted(label for label, count in votes.items() if count == max_votes)
    consensus = winners[0] if len(winners) == 1 else None
    disagreement = len(votes) > 1
    status = "adjudicated" if final_label else "needs_adjudication" if disagreement else "consensus"
    return {
        "item_id": str(annotations[0].get("item_id", "")),
        "annotation_count": len(annotations),
        "votes": dict(sorted(votes.items())),
        "majority_label": consensus,
        "tie": len(winners) > 1,
        "disagreement": disagreement,
        "final_label": final_label,
        "status": status,
    }


def group_annotations(annotations: Sequence[dict]) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    for row in annotations:
        grouped[str(row["item_id"])].append(row)
    return dict(grouped)
