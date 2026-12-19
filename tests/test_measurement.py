from signalbench.measurement import (
    bootstrap_macro_f1_interval, classification_report, cohens_kappa, fleiss_kappa, wilson_interval
)


def test_cohen_kappa_perfect_agreement():
    result = cohens_kappa(["yes", "no", "yes", "no"], ["yes", "no", "yes", "no"])
    assert result["value"] == 1.0
    assert result["observed_agreement"] == 1.0


def test_cohen_kappa_reference_vector():
    # Equal marginals, observed agreement 4/6 and expected agreement 1/2.
    result = cohens_kappa(["yes", "yes", "no", "no", "yes", "no"],
                          ["yes", "no", "no", "no", "yes", "yes"])
    assert result["observed_agreement"] == round(4 / 6, 6)
    assert result["expected_agreement"] == 0.5
    assert result["value"] == round(1 / 3, 6)


def test_weighted_cohen_kappa_linear_and_quadratic():
    actual = ["low", "low", "medium", "medium", "high", "high"]
    predicted = ["low", "medium", "medium", "high", "high", "high"]
    linear = cohens_kappa(actual, predicted, "linear", ["low", "medium", "high"])
    quadratic = cohens_kappa(actual, predicted, "quadratic", ["low", "medium", "high"])
    assert linear["weighting"] == "linear"
    assert linear["value"] == 0.625
    assert quadratic["value"] >= linear["value"]


def test_weighted_kappa_requires_explicit_order():
    try:
        cohens_kappa(["low", "high"], ["high", "low"], "linear")
    except ValueError:
        return
    raise AssertionError("ordinal order must be explicitly supplied")


def test_fleiss_kappa_known_perfect_case():
    result = fleiss_kappa([["a", "a", "a"], ["b", "b", "b"], ["a", "a", "a"]])
    assert result["value"] == 1.0
    assert result["raters_per_item"] == 3


def test_agreement_rejects_misaligned_vectors():
    try:
        cohens_kappa(["a"], ["a", "b"])
    except ValueError:
        return
    raise AssertionError("misaligned ratings must be rejected")


def test_fleiss_requires_fixed_rater_count():
    try:
        fleiss_kappa([["a", "b"], ["a", "b", "c"]])
    except ValueError:
        return
    raise AssertionError("inconsistent row lengths must be rejected")


def test_classification_report_contains_confusion_prevalence_and_ci():
    result = classification_report(["cat", "cat", "dog"], ["cat", "dog", "dog"])
    assert result["accuracy"] == round(2 / 3, 6)
    assert result["per_class"]["cat"]["prevalence"] == round(2 / 3, 6)
    assert result["confusion_matrix"]["rows_true_columns_predicted"] == [[1, 1], [0, 1]]
    assert result["accuracy_95_ci"]["lower"] < result["accuracy"]


def test_bootstrap_is_deterministic_and_bounded():
    labels = ["a", "a", "b", "b", "a", "b", "a", "b"]
    preds = ["a", "b", "b", "b", "a", "a", "a", "b"]
    first = bootstrap_macro_f1_interval(labels, preds, iterations=200, seed=7)
    second = bootstrap_macro_f1_interval(labels, preds, iterations=200, seed=7)
    assert first == second
    assert 0 <= first["lower"] <= first["upper"] <= 1


def test_wilson_interval_validation():
    assert wilson_interval(0, 0) is None
    try:
        wilson_interval(2, 1)
    except ValueError:
        return
    raise AssertionError("successes above total must be rejected")
