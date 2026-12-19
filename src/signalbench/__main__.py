"""SignalBench command-line entry point."""
import argparse
import json
from pathlib import Path

from . import benchmark, core, dataset, measurement


def main():
    parser = argparse.ArgumentParser(prog="signalbench")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("desktop")
    sub.add_parser("api")
    sub.add_parser("demo")
    for name in ("response", "search", "speech", "moderation", "agreement-cohen",
                 "agreement-fleiss", "benchmark", "validate-split", "split-groups"):
        command = sub.add_parser(name)
        command.add_argument("file")
    args = parser.parse_args()

    if args.command == "desktop":
        from .desktop import launch
        launch()
    elif args.command == "api":
        try:
            import uvicorn
        except ImportError as exc:
            raise SystemExit("Install API requirements with: pip install -e '.[api]'") from exc
        uvicorn.run("signalbench.api:app", host="127.0.0.1", port=8000)
    elif args.command == "demo":
        base = Path(__file__).resolve().parents[2] / "examples" / "datasets"
        response = json.loads((base / "response_evaluation.json").read_text(encoding="utf-8"))
        search = json.loads((base / "search_relevance.json").read_text(encoding="utf-8"))
        agreement = json.loads((base / "annotator_agreement.json").read_text(encoding="utf-8"))
        print(json.dumps(core.evaluate_response(**response), indent=2))
        print(json.dumps(core.evaluate_search(search["results"], search.get("k", 5)), indent=2))
        print(json.dumps(measurement.cohens_kappa(agreement["rater_a"], agreement["rater_b"]), indent=2))
    else:
        payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
        if args.command == "response":
            result = core.evaluate_response(**payload)
        elif args.command == "search":
            result = core.evaluate_search(payload["results"], payload.get("k", 5))
        elif args.command == "speech":
            result = core.check_speech_segments(payload["segments"])
        elif args.command == "moderation":
            rows = payload if isinstance(payload, list) else [payload]
            result = [core.scan_moderation(row.get("text", "")) for row in rows]
        elif args.command == "agreement-cohen":
            result = measurement.cohens_kappa(payload["rater_a"], payload["rater_b"],
                                              payload.get("weights"), payload.get("categories"))
        elif args.command == "agreement-fleiss":
            result = measurement.fleiss_kappa(payload["ratings"])
        elif args.command == "benchmark":
            result = benchmark.run_text_classifier_benchmark(
                payload["dataset_name"], payload["dataset_version"],
                payload["train_records"], payload["test_records"], payload.get("config"))
        elif args.command == "validate-split":
            result = dataset.validate_dataset_splits(
                payload["train_records"], payload["test_records"],
                payload.get("group_field", "group_id"),
                payload.get("near_duplicate_threshold", 0.9))
        else:
            result = dataset.group_aware_split(
                payload["records"], payload.get("test_fraction", 0.2),
                payload.get("seed", 42), payload.get("group_field", "group_id"))
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
