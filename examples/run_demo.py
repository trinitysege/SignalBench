"""Run the sample evaluations without starting the API or desktop UI."""
import json
from pathlib import Path
from signalbench import core

DATA = Path(__file__).parent / "datasets"
response = json.loads((DATA / "response_evaluation.json").read_text(encoding="utf-8"))
search = json.loads((DATA / "search_relevance.json").read_text(encoding="utf-8"))
speech = json.loads((DATA / "speech_segments.json").read_text(encoding="utf-8"))
ml = json.loads((DATA / "ml_training.json").read_text(encoding="utf-8"))

print("Response evaluation:", json.dumps(core.evaluate_response(**response), indent=2))
print("Search relevance:", json.dumps(core.evaluate_search(search["results"], search["k"]), indent=2))
print("Speech QA:", json.dumps(core.check_speech_segments(speech["segments"]), indent=2))
classifier = core.NaiveBayesTextClassifier().fit(ml["train_texts"], ml["train_labels"])
print("ML baseline:", json.dumps(classifier.evaluate(ml["test_texts"], ml["test_labels"]), indent=2))
