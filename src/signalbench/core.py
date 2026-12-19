"""Explainable, deterministic evaluation primitives for SignalBench."""
from __future__ import annotations
import math
import re
from collections import Counter, defaultdict
from typing import Any, Sequence


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", str(text).lower())


def suggest_label(text: str) -> dict[str, Any]:
    rules = {
        "billing": ("invoice", "payment", "charge", "refund", "subscription"),
        "technical": ("error", "bug", "crash", "broken", "loading"),
        "account": ("password", "login", "account", "sign in", "locked"),
        "delivery": ("delivery", "shipment", "tracking", "package", "courier"),
    }
    normal = text.lower()
    scores = {label: sum(term in normal for term in terms) for label, terms in rules.items()}
    label = max(scores, key=scores.get)
    total = sum(scores.values())
    return {"label": label if scores[label] else "other",
            "confidence": round(scores[label] / total, 3) if total else 0.0,
            "scores": scores, "method": "keyword_baseline_v1",
            "needs_review": not total or scores[label] / total < 0.6}


def evaluate_response(prompt: str, response: str, reference_terms: Sequence[str] = (),
                      prohibited_terms: Sequence[str] = (), min_words: int = 5) -> dict[str, Any]:
    if min_words < 0:
        raise ValueError("min_words cannot be negative")
    response_terms, prompt_terms = set(tokens(response)), set(tokens(prompt))
    required = [str(t).lower() for t in reference_terms]
    covered = [term for term in required if term in response.lower()]
    violations = [str(t) for t in prohibited_terms if str(t).lower() in response.lower()]
    overlap = len(prompt_terms & response_terms) / max(len(prompt_terms), 1)
    coverage = len(covered) / max(len(required), 1)
    length_ok, safe = float(len(tokens(response)) >= min_words), float(not violations)
    score = 100 * (0.25 * overlap + 0.35 * coverage + 0.15 * length_ok + 0.25 * safe)
    flags = []
    if not response.strip(): flags.append("empty_response")
    if len(tokens(response)) < min_words: flags.append("short_response")
    if violations: flags.append("prohibited_terms_found")
    if required and len(covered) < len(required): flags.append("missing_reference_terms")
    return {"score": round(score, 2), "band": "pass" if score >= 75 and not violations else "review",
            "dimensions": {"prompt_overlap": round(overlap, 3), "reference_coverage": round(coverage, 3),
                           "length_adequacy": length_ok, "prohibited_term_check": safe},
            "covered_reference_terms": covered,
            "missing_reference_terms": [x for x in required if x not in covered],
            "prohibited_terms_found": violations, "word_count": len(tokens(response)),
            "flags": flags, "method": "deterministic_heuristic_v1",
            "notice": "Heuristic screening only; use human review for consequential decisions."}


def _dcg(grades: Sequence[float], k: int) -> float:
    return sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades[:k]))


def evaluate_search(results: Sequence[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    if k < 1: raise ValueError("k must be at least one")
    grades = [max(0.0, float(row.get("relevance", 0))) for row in results]
    top = grades[:k]
    total, found = sum(x > 0 for x in grades), sum(x > 0 for x in top)
    first = next((i + 1 for i, x in enumerate(grades) if x > 0), None)
    ideal = _dcg(sorted(grades, reverse=True), k)
    return {"k": k, "precision_at_k": round(found / k, 4),
            "recall_at_k": round(found / total, 4) if total else 0.0,
            "mrr": round(1 / first, 4) if first else 0.0,
            "ndcg_at_k": round(_dcg(grades, k) / ideal, 4) if ideal else 0.0,
            "relevant_found": found, "relevant_total": total}


def check_speech_segments(segments: Sequence[dict[str, Any]]) -> dict[str, Any]:
    issues, speakers, previous_start, previous_end, word_count = [], set(), -1.0, -1.0, 0
    for index, item in enumerate(segments):
        start, end = float(item.get("start", 0)), float(item.get("end", 0))
        text, speaker = str(item.get("text", "")), str(item.get("speaker", "")).strip()
        if start < 0 or end <= start: issues.append({"segment": index, "code": "invalid_timestamp"})
        if start < previous_start: issues.append({"segment": index, "code": "non_monotonic_start"})
        if start < previous_end and end > previous_end: issues.append({"segment": index, "code": "overlap"})
        if not text.strip(): issues.append({"segment": index, "code": "empty_transcript"})
        if not speaker: issues.append({"segment": index, "code": "missing_speaker"})
        else: speakers.add(speaker)
        word_count += len(tokens(text))
        previous_start, previous_end = start, max(previous_end, end)
    duration = max((float(s.get("end", 0)) for s in segments), default=0.0)
    return {"segment_count": len(segments), "speaker_count": len(speakers), "word_count": word_count,
            "duration_seconds": round(duration, 2),
            "words_per_minute": round(word_count / (duration / 60), 2) if duration > 0 else 0.0,
            "issue_count": len(issues), "issues": issues, "status": "pass" if not issues else "review",
            "notice": "Transcript QA only; no automatic speech recognition is performed."}


def scan_moderation(text: str) -> dict[str, Any]:
    lexicon = {"high": ("kill yourself", "i will hurt you", "bomb threat"),
               "medium": ("idiot", "stupid", "shut up")}
    lower = text.lower()
    matches = {level: [term for term in terms if term in lower] for level, terms in lexicon.items()}
    severity = "high" if matches["high"] else "medium" if matches["medium"] else "low"
    return {"severity": severity, "matches": matches,
            "decision": "escalate" if severity == "high" else "review" if severity == "medium" else "allow",
            "method": "demo_keyword_lexicon_v1", "human_review_required": severity != "low",
            "notice": "Keyword triage is not a production moderation policy."}


def run_chatbot_tests(response: str, required: Sequence[str] = (), forbidden: Sequence[str] = (),
                      max_words: int = 200) -> dict[str, Any]:
    checks = ([{"check": "required", "phrase": p, "passed": p.lower() in response.lower()} for p in required]
              + [{"check": "forbidden", "phrase": p, "passed": p.lower() not in response.lower()} for p in forbidden])
    count = len(tokens(response))
    checks.append({"check": "max_words", "limit": max_words, "actual": count, "passed": count <= max_words})
    passed = sum(bool(c["passed"]) for c in checks)
    return {"passed": passed, "total": len(checks), "checks": checks,
            "status": "pass" if passed == len(checks) else "fail"}


def route_ticket(ticket: dict[str, Any]) -> dict[str, Any]:
    text = (str(ticket.get("text", "")) + " " + str(ticket.get("subject", ""))).lower()
    if any(x in text for x in ("refund", "invoice", "payment", "charge")): team, priority = "billing", "normal"
    elif any(x in text for x in ("crash", "error", "bug", "broken")): team, priority = "technical", "high"
    elif any(x in text for x in ("password", "login", "account")): team, priority = "account", "normal"
    elif any(x in text for x in ("delivery", "shipment", "tracking")): team, priority = "logistics", "normal"
    else: team, priority = "general", "low"
    return {"ticket_id": ticket.get("ticket_id"), "assigned_team": team, "priority": priority, "action": "route"}


def analytics_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(r["score"]) for r in records if r.get("score") is not None]
    statuses = Counter(str(r.get("status", "unknown")) for r in records)
    return {"record_count": len(records), "scored_count": len(scores),
            "average_score": round(sum(scores) / len(scores), 2) if scores else None,
            "status_counts": dict(statuses),
            "pass_rate": round(statuses.get("pass", 0) / len(records), 4) if records else 0.0}


class NaiveBayesTextClassifier:
    """Educational multinomial Naive Bayes classifier; standard library only."""
    def __init__(self):
        self.labels, self.vocabulary = set(), set()
        self.label_counts, self.word_counts, self.total_words = Counter(), defaultdict(Counter), Counter()

    def fit(self, texts: Sequence[str], labels: Sequence[str]):
        if len(texts) != len(labels) or not texts: raise ValueError("texts and labels must have equal non-zero length")
        for text, label in zip(texts, labels):
            self.labels.add(str(label)); self.label_counts[str(label)] += 1
            for word in tokens(text):
                self.vocabulary.add(word); self.word_counts[str(label)][word] += 1; self.total_words[str(label)] += 1
        return self

    def predict(self, text: str) -> str:
        if not self.labels: raise RuntimeError("fit the classifier before prediction")
        words, docs, vocab = tokens(text), sum(self.label_counts.values()), max(len(self.vocabulary), 1)
        def score(label):
            total = self.total_words[label] + vocab
            return math.log(self.label_counts[label] / docs) + sum(
                math.log((self.word_counts[label][word] + 1) / total) for word in words)
        return max(self.labels, key=score)

    def evaluate(self, texts: Sequence[str], labels: Sequence[str]) -> dict[str, Any]:
        if len(texts) != len(labels) or not texts: raise ValueError("texts and labels must have equal non-zero length")
        predictions = [self.predict(text) for text in texts]
        correct = sum(a == b for a, b in zip(predictions, labels))
        return {"accuracy": round(correct / len(labels), 4), "total": len(labels), "correct": correct, "predictions": predictions}
