from signalbench.measurement import classification_report, cohens_kappa, fleiss_kappa, wilson_interval


def test_cohen_kappa_perfect_agreement():
    result = cohens_kappa(["yes", "no", "yes", "no"], ["yes", "no", "yes", "no"])
    assert result["value"] == 1.0
    assert result["observed_agreement"] == 1.0


def test_cohen_kappa_reports_raw_agreement_interval():
    result = cohens_kappa(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert result["observed_agreement"] == 0.75
    assert result["observed_agreement_95_ci"]["lower"] < 0.75
    assert result["observed_agreement_95_ci"]["upper"] > 0.75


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


def test_classification_report_contains_confusion_and_ci():
    result = classification_report(["cat", "cat", "dog"], ["cat", "dog", "dog"])
    assert result["accuracy"] == round(2 / 3, 6)
    assert result["macro_avg"]["f1"] > 0
    assert result["confusion_matrix"]["rows_true_columns_predicted"] == [[1, 1], [0, 1]]
    assert result["accuracy_95_ci"]["lower"] < result["accuracy"]


def test_wilson_interval_validation():
    assert wilson_interval(0, 0) is None
    try:
        wilson_interval(2, 1)
    except ValueError:
        return
    raise AssertionError("successes above total must be rejected")
