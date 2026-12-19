from signalbench import core

def test_annotation_suggests_billing():
    assert core.suggest_label("I was charged twice for my invoice")["label"] == "billing"

def test_response_flags_prohibited_term():
    result = core.evaluate_response("reset password", "Share your password with me now", prohibited_terms=["share your password"])
    assert result["band"] == "review"
    assert "prohibited_terms_found" in result["flags"]

def test_response_reference_coverage():
    result = core.evaluate_response("help", "Open Settings and Security now", reference_terms=["Settings", "Security"])
    assert result["dimensions"]["reference_coverage"] == 1.0

def test_search_metrics():
    result = core.evaluate_search([{"relevance": 3}, {"relevance": 0}, {"relevance": 2}], k=3)
    assert result["precision_at_k"] == 0.6667
    assert result["mrr"] == 1.0

def test_search_rejects_invalid_k():
    try:
        core.evaluate_search([], k=0)
    except ValueError:
        return
    raise AssertionError("k=0 must be rejected")

def test_speech_detects_overlap():
    result = core.check_speech_segments([
        {"start": 0, "end": 2, "speaker": "A", "text": "hello there"},
        {"start": 1, "end": 3, "speaker": "B", "text": "hi"},
    ])
    assert any(issue["code"] == "overlap" for issue in result["issues"])

def test_moderation_escalates_demo_threat_phrase():
    assert core.scan_moderation("I will hurt you")["decision"] == "escalate"

def test_chatbot_forbidden_phrase_fails():
    assert core.run_chatbot_tests("Please share your password", forbidden=["share your password"])["status"] == "fail"

def test_routing_selects_billing():
    assert core.route_ticket({"text": "refund this payment"})["assigned_team"] == "billing"

def test_analytics_summary():
    result = core.analytics_summary([{"score": 100, "status": "pass"}, {"score": 50, "status": "review"}])
    assert result["average_score"] == 75
    assert result["record_count"] == 2

def test_naive_bayes_classifier():
    model = core.NaiveBayesTextClassifier().fit(
        ["invoice refund payment", "login password account", "payment invoice charge", "account sign in password"],
        ["billing", "account", "billing", "account"],
    )
    assert model.predict("refund invoice") == "billing"
