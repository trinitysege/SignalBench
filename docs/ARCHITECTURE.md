# SignalBench architecture

SignalBench is a shared evaluation library with desktop, REST, CLI and reproducible experiment entry points. The application remains usable without a local LLM or GPU.

    Tkinter desktop       FastAPI REST       CLI
           \                  |              /
            \                 |             /
                 Shared Python evaluation core
                 /          |             \
         Workflow checks  Measurement   Naive Bayes
                             |          benchmark
                      SQLite local registry
                      /                 \
             Run history              Dataset versions
                                      + experiments

## Design principles

- **8 GB RAM baseline:** standard-library core, small JSON datasets and no required model download.
- **Shared core:** desktop, API and CLI call the same deterministic functions.
- **Explainability:** per-class metrics, confusion matrices, flags and method labels.
- **Reproducibility:** canonical JSON fingerprints dataset snapshots/configurations; experiment IDs are content-derived.
- **Immutable versions:** a registered dataset name/version cannot silently point to different content.
- **Human oversight:** moderation is triage, not an automatic final enforcement decision.
- **Local-first privacy:** API binds to localhost; submitted inputs/results are stored in local SQLite.

## Modules

- `core.py`: annotation, response checks, ranking metrics, transcript QA, moderation, chatbot checks, routing, analytics and Naive Bayes.
- `measurement.py`: Cohen's kappa, Fleiss' kappa, Wilson intervals and classification reports.
- `benchmark.py`: reproducible train/test evaluation against a majority-class baseline.
- `desktop.py`: Tkinter workbench.
- `api.py`: FastAPI endpoints, request bounds and experiment registry.
- `storage.py`: run history, immutable dataset snapshots and experiment records.
- `__main__.py`: CLI entry point.
- `scripts/benchmark_core.py`: local throughput and traced-allocation microbenchmark.

## Benchmark lifecycle

1. Caller supplies train/test records, dataset name/version and configuration.
2. SignalBench hashes canonical dataset/configuration payloads.
3. Naive Bayes trains on the training split.
4. Model and majority baseline are scored against the same holdout.
5. Metrics, confusion matrix, Wilson interval and split-overlap warnings are returned.
6. SQLite stores the dataset snapshot and experiment. Reusing a version with different content is rejected.
