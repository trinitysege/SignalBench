from signalbench.benchmark import run_text_classifier_benchmark
from signalbench.storage import RunStore


TRAIN = [
    {"text": "invoice payment refund charge", "label": "billing"},
    {"text": "refund an invoice", "label": "billing"},
    {"text": "reset password login account", "label": "account"},
    {"text": "account login credentials", "label": "account"},
    {"text": "application error crash bug", "label": "technical"},
    {"text": "software bug error", "label": "technical"},
]
TEST = [
    {"text": "invoice refund payment", "label": "billing"},
    {"text": "reset my account password", "label": "account"},
    {"text": "the application has a bug", "label": "technical"},
]


def test_benchmark_is_reproducible():
    first = run_text_classifier_benchmark("support-intents", "1.0.0", TRAIN, TEST)
    second = run_text_classifier_benchmark("support-intents", "1.0.0", TRAIN, TEST)
    assert first["experiment_id"] == second["experiment_id"]
    assert first["dataset"]["sha256"] == second["dataset"]["sha256"]
    assert first["metrics"] == second["metrics"]


def test_benchmark_reports_comparison_and_confidence():
    result = run_text_classifier_benchmark("support-intents", "1.0.0", TRAIN, TEST)
    assert "majority_baseline" in result["metrics"]
    assert "macro_f1_delta_vs_majority" in result["metrics"]
    assert result["metrics"]["naive_bayes"]["accuracy_95_ci"] is not None


def test_benchmark_flags_train_test_text_overlap():
    overlapping = TEST + [{"text": "invoice payment refund charge", "label": "billing"}]
    result = run_text_classifier_benchmark("support-intents", "1.0.1", TRAIN, overlapping)
    assert result["protocol"]["train_test_exact_text_overlap"] == 1
    assert result["protocol"]["warnings"]


def test_dataset_version_is_immutable(tmp_path):
    store = RunStore(tmp_path / "bench.sqlite3")
    first = run_text_classifier_benchmark("support-intents", "1.0.0", TRAIN, TEST)
    store.save_experiment(first, {"train": TRAIN, "test": TEST})
    assert store.get_experiment(first["experiment_id"])["experiment_id"] == first["experiment_id"]
    assert len(store.list_dataset_versions()) == 1

    changed = TEST + [{"text": "new record", "label": "billing"}]
    second = run_text_classifier_benchmark("support-intents", "1.0.0", TRAIN, changed)
    try:
        store.save_experiment(second, {"train": TRAIN, "test": changed})
    except ValueError as exc:
        assert "increment the version" in str(exc)
    else:
        raise AssertionError("dataset version content must be immutable")
