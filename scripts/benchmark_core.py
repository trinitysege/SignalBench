"""Measure deterministic response-evaluation throughput and Python peak allocations.

This is a local microbenchmark, not a production capacity claim. Compare runs
only when hardware, Python version, workload and environment are documented.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path

from signalbench.core import evaluate_response


def run_size(size: int) -> dict:
    payload = [
        {
            "prompt": "How do I update my billing details?",
            "response": "Open account settings and choose billing to update your payment details.",
            "reference_terms": ["account settings", "billing", "payment details"],
        }
        for _ in range(size)
    ]
    tracemalloc.start()
    started = time.perf_counter()
    for row in payload:
        evaluate_response(**row)
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "records": size,
        "elapsed_seconds": round(elapsed, 6),
        "records_per_second": round(size / elapsed, 2) if elapsed else None,
        "peak_traced_mb": round(peak / (1024 * 1024), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 1000, 5000])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(size < 1 or size > 100000 for size in args.sizes):
        parser.error("each size must be between 1 and 100000")
    result = {
        "benchmark": "signalbench_response_evaluation_microbenchmark",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "measurements": [run_size(size) for size in args.sizes],
        "limitations": "Single-process local microbenchmark; not a production load test.",
    }
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
