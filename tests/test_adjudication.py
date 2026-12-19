from signalbench.adjudication import summarize_annotations


def test_majority_consensus_is_visible_but_disagreement_remains():
    rows = [
        {"item_id": "i1", "annotator": "a", "label": "billing"},
        {"item_id": "i1", "annotator": "b", "label": "billing"},
        {"item_id": "i1", "annotator": "c", "label": "account"},
    ]
    result = summarize_annotations(rows)
    assert result["majority_label"] == "billing"
    assert result["disagreement"]


def test_tie_is_not_silently_adjudicated():
    rows = [
        {"item_id": "i1", "annotator": "a", "label": "billing"},
        {"item_id": "i1", "annotator": "b", "label": "account"},
    ]
    result = summarize_annotations(rows)
    assert result["tie"]
    assert result["majority_label"] is None
    assert result["final_label"] is None
