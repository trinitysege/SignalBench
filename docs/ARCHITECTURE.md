# SignalBench architecture

SignalBench is a shared Python evaluation library with desktop, REST, CLI and experiment workflows. The deterministic core remains usable without a local LLM or GPU.

    Tkinter desktop            FastAPI REST                 CLI
           \                       |                         /
            \                      |                        /
                    Shared evaluation and measurement core
                  /             |              |              \
             Annotation      Statistics      Dataset        Workflow
             adjudication    kappa/F1/CI      integrity      QA/analytics
                  \             |              |              /
                       SQLite local data registry
                   /             |                \
             Run history    Experiment registry    Review history
                            Dataset snapshots

## Design principles

- **Resource-aware:** standard-library core, small datasets and no required model download.
- **Shared logic:** desktop, API and CLI call the same deterministic functions.
- **Human-centred:** majority votes are signals; disagreements are explicitly adjudicated.
- **Statistically explicit:** metric variants, category order, raw agreement, prevalence and confidence intervals are visible.
- **Reproducible:** canonical JSON fingerprints dataset snapshots/configurations; experiment IDs are content-derived.
- **Integrity-aware:** group-aware split helper and duplicate diagnostics surface common leakage paths.
- **Local-first privacy:** submitted text and decisions are stored in local SQLite; API binds to localhost by default.
- **Honest evidence:** heuristic rules and synthetic dataset results are clearly labelled.

## Modules

- core.py: annotation suggestions, response/search checks, transcript QA, moderation triage, chatbot tests, routing, analytics and compact Naive Bayes.
- measurement.py: Cohen's kappa, Fleiss' kappa, Wilson intervals, classification reports and paired bootstrap macro-F1 intervals.
- dataset.py: deterministic group-aware splits, exact/near-duplicate candidates, group leakage and label distribution checks.
- adjudication.py: per-item vote summaries with explicit unresolved ties.
- benchmark.py: reproducible Naive Bayes versus majority-class comparison.
- desktop.py: Tkinter task workbench, agreement/benchmark interfaces and human adjudication.
- api.py: FastAPI request bounds, evaluation, split, experiment, review and privacy endpoints.
- storage.py: SQLite schema migrations, run history, versioned datasets, experiments and review decisions.
- observability.py: structured metadata events without user-submitted text.
- scripts/benchmark_core.py: local throughput/traced-allocation microbenchmark.

## Benchmark lifecycle

1. Caller provides an explicitly labelled train/test split or obtains a deterministic group-aware split.
2. SignalBench checks group identifiers, exact duplicates, bounded near-duplicate candidates and label distributions.
3. Canonical JSON hashes the dataset snapshot and configuration.
4. Naive Bayes and a majority-class baseline are scored against the same holdout.
5. The report includes class metrics, confusion matrix, Wilson accuracy interval, macro-F1 bootstrap interval and warnings.
6. SQLite stores the immutable dataset version and experiment. Reusing a name/version with different content is rejected.

## Human review lifecycle

1. Record each annotation by item ID, annotator, label and rationale.
2. Surface items with disagreement, including ties.
3. A reviewer records the final label and a rationale.
4. Retain the adjudication history; a new annotation after a final decision reopens that item.
5. Allow targeted deletion and age-based retention purge.
