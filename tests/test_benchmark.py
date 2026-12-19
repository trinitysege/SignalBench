from signalbench.benchmark import run_text_classifier_benchmark
from signalbench.storage import RunStore


TRAIN = [
    {"text": "invoice payment refund charge", "label": "billing", "group_id": "train-1"},
    {"text": "refund an invoice", "label": "billing", "group_id": "train-2"},
    {"text": "reset password login account", "label": "account", "group_id": "train-3"},
    {"text": "account login credentials", "label": "account", "group_id": "train-4"},
    {"text": "application error crash bug", "label": "technical", "group_id": "train-5"},
    {"text": "software bug error", "label": "technical", "group_id": "train-6"},
]
TEST = [
    {"text": "invoice refund payment", "label": "billing", "group_id": "test-1"},
    {"text": "reset my account password", "label": "account", "group_id": "test-2"},
    {"text": "the application has a bug", "label": "technical", "group_id": "test-3"},
]


def test_benchmark_is_reproducible():
    first = run_text_classifier_benchmark("support-intents", "1.0.0", TRAIN, TEST,
                                          {"bootstrap_iterations": 100})
    second = run_text_classifier_benchmark("support-intents", "1.0.0", TRAIN, TEST,
                                           {"bootstrap_iterations": 100})
    assert first["experiment_id"] == second["experiment_id"]
    assert first["dataset"]["sha256"] == second["dataset"]["sha256"]
    assert first["metrics"] == second["metrics"]


def test_benchmark_reports_comparison_and_bootstrap():
    result = run_text_classifier_benchmark("support-intents", "1.0.0", TRAIN, TEST,
                                           {"bootstrap_iterations": 100})
    assert "majority_baseline" in result["metrics"]
    assert "macro_f1_delta_vs_majority" in result["metrics"]
    assert result["metrics"]["naive_bayes"]["accuracy_95_ci"] is not None
    assert result["metrics"]["naive_bayes"]["macro_f1_bootstrap_95_ci"]["iterations"] == 100


def test_benchmark_flags_train_test_text_overlap():
    overlapping = TEST + [{"text": "invoice payment refund charge", "label": "billing",
                            "group_id": "test-overlap"}]
    result = run_text_classifier_benchmark("support-intents", "1.0.1", TRAIN, overlapping,
                                           {"bootstrap_iterations": 100})
    diagnostics = result["protocol"]["split_diagnostics"]
    assert diagnostics["exact_duplicate_count"] == 1
    assert diagnostics["warnings"]


def test_benchmark_flags_group_overlap():
    test = [dict(TEST[0], group_id="train-1"), TEST[1], TEST[2]]
    result = run_text_classifier_benchmark("support-intents", "1.0.2", TRAIN, test,
                                           {"bootstrap_iterations": 100})
    assert "train-1" in result["protocol"]["split_diagnostics"]["overlapping_groups"]


def test_dataset_version_is_immutable(tmp_path):
    store = RunStore(tmp_path / "bench.sqlite3")
    first = run_text_classifier_benchmark("support-intents", "1.0.0", TRAIN, TEST,
                                          {"bootstrap_iterations": 100})
    store.save_experiment(first, {"train": TRAIN, "test": TEST})
    assert store.get_experiment(first["experiment_id"])["experiment_id"] == first["experiment_id"]
    assert len(store.list_dataset_versions()) == 1

    changed = TEST + [{"text": "new record", "label": "billing", "group_id": "new-group"}]
    second = run_text_classifier_benchmark("support-intents", "1.0.0", TRAIN, changed,
                                           {"bootstrap_iterations": 100})
    try:
        store.save_experiment(second, {"train": TRAIN, "test": changed})
    except ValueError as exc:
        assert "increment the version" in str(exc)
    else:
        raise AssertionError("dataset version content must be immutable")
