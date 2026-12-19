from signalbench.dataset import group_aware_split, validate_dataset_splits


def test_group_aware_split_never_splits_group():
    records = [
        {"text": "invoice charge payment record one", "label": "billing", "group_id": "c1"},
        {"text": "refund money from invoice record two", "label": "billing", "group_id": "c1"},
        {"text": "account password reset record three", "label": "account", "group_id": "c2"},
        {"text": "login account credentials record four", "label": "account", "group_id": "c2"},
        {"text": "technical app crash failure record five", "label": "technical", "group_id": "c3"},
        {"text": "software error exception record six", "label": "technical", "group_id": "c3"},
        {"text": "shipping parcel courier record seven", "label": "delivery", "group_id": "c4"},
        {"text": "package tracking courier record eight", "label": "delivery", "group_id": "c4"},
    ]
    result = group_aware_split(records, test_fraction=0.25, seed=13)
    assert result["train_records"] and result["test_records"]
    assert result["diagnostics"]["overlapping_groups"] == []
    assert result["diagnostics"]["valid"]
    train_groups = {row["group_id"] for row in result["train_records"]}
    test_groups = {row["group_id"] for row in result["test_records"]}
    assert not train_groups & test_groups


def test_validator_detects_group_and_exact_duplicate_leakage():
    train = [{"record_id": "a", "text": "one two three four five", "label": "x", "group_id": "cust1"}]
    test = [{"record_id": "b", "text": "one two three four five", "label": "x", "group_id": "cust1"}]
    result = validate_dataset_splits(train, test)
    assert result["overlapping_groups"] == ["cust1"]
    assert result["exact_duplicate_count"] == 1
    assert not result["valid"]


def test_validator_flags_near_duplicate_candidates():
    train = [{"text": "the quick brown fox jumps over fence", "label": "x", "group_id": "a"}]
    test = [{"text": "the quick brown fox jumps over wall", "label": "x", "group_id": "b"}]
    result = validate_dataset_splits(train, test, near_duplicate_threshold=0.7)
    assert result["near_duplicate_count"] == 1
    assert not result["valid"]


def test_group_split_requires_group_ids():
    try:
        group_aware_split([{"text": "a", "label": "x"}, {"text": "b", "label": "y"}])
    except ValueError:
        return
    raise AssertionError("group ids are required for a group-aware split")
