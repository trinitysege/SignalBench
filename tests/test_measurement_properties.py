"""Property-based invariants for statistical metrics."""
from hypothesis import given, settings, strategies as st

from signalbench.measurement import (
    bootstrap_macro_f1_interval, classification_report, cohens_kappa, fleiss_kappa
)


@st.composite
def paired_labels(draw):
    actual = draw(st.lists(st.sampled_from(["a", "b", "c"]), min_size=1, max_size=40))
    predicted = draw(st.lists(st.sampled_from(["a", "b", "c"]), min_size=len(actual), max_size=len(actual)))
    return actual, predicted


@given(paired_labels())
@settings(max_examples=80, deadline=None)
def test_cohen_kappa_is_bounded(data):
    actual, predicted = data
    value = cohens_kappa(actual, predicted)["value"]
    assert -1.0 <= value <= 1.0


@given(paired_labels())
@settings(max_examples=80, deadline=None)
def test_weighted_kappa_is_bounded(data):
    actual, predicted = data
    observed = set(actual) | set(predicted)
    ordered = [label for label in ["a", "b", "c"] if label in observed]
    if len(ordered) >= 2:
        for weight in ("linear", "quadratic"):
            value = cohens_kappa(actual, predicted, weight, ordered)["value"]
            assert -1.0 <= value <= 1.0


@given(paired_labels())
@settings(max_examples=80, deadline=None)
def test_classification_metrics_are_probabilities(data):
    actual, predicted = data
    report = classification_report(actual, predicted)
    assert 0.0 <= report["accuracy"] <= 1.0
    assert 0.0 <= report["macro_avg"]["f1"] <= 1.0
    assert sum(sum(row) for row in report["confusion_matrix"]["rows_true_columns_predicted"]) == len(actual)


@given(st.lists(st.lists(st.sampled_from(["a", "b", "c"]), min_size=3, max_size=3),
                min_size=1, max_size=30))
@settings(max_examples=80, deadline=None)
def test_fleiss_kappa_is_bounded(ratings):
    value = fleiss_kappa(ratings)["value"]
    assert -1.0 <= value <= 1.0


@given(paired_labels())
@settings(max_examples=20, deadline=None)
def test_bootstrap_macro_f1_interval_is_bounded(data):
    actual, predicted = data
    result = bootstrap_macro_f1_interval(actual, predicted, iterations=100, seed=19)
    assert 0.0 <= result["lower"] <= result["upper"] <= 1.0
