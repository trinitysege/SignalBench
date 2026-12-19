# Measurement and benchmark protocol

Committed fixtures are synthetic and exercise calculations only. They are not estimates of real-world quality or model performance.

## Annotation agreement

- **Cohen's kappa** supports two aligned annotators. The default is nominal; **linear** or **quadratic weighted kappa** can be selected for ordinal labels.
- For weighted kappa, pass an explicit ordered categories list. The order is meaningful. Do not apply ordinal weights to unordered labels.
- **Fleiss' kappa** supports multiple annotators when each item has the same number of ratings.
- Reports include raw/expected agreement and category prevalence. Kappa is sensitive to label prevalence and marginal distributions; interpret it with raw agreement and per-label counts.
- Reference test vectors and property-based invariants are in tests/test_measurement.py and tests/test_measurement_properties.py.

## Human review and adjudication

Annotation records are stored by item ID, annotator, label and optional rationale. The disagreement queue identifies items with multiple labels and does not silently choose a final label on a tie. A designated reviewer records a final label and rationale; the decision history is retained locally. Reviewers should follow a documented rubric and have the authority/training appropriate to the task.

## Group-aware dataset splitting and validation

Use group_id to represent the entity that must not cross partitions (for example, customer, conversation, document family or source). The splitter keeps every group in one partition. Its greedy algorithm aims at the requested test fraction but does not guarantee perfect class stratification; inspect the returned label distributions.

Validation checks:
- Missing group identifiers and group overlap.
- Exact normalized text duplicates across partitions.
- Candidate near-duplicates using token-set Jaccard similarity (bounded scan).
- Label counts and fractions for train and test.

Automated text checks cannot detect every entity, temporal or semantic leakage path. Provide a suitable group key and review split policy. A passing result is not proof of an unbiased or representative dataset.

## Classification benchmark

SignalBench compares a small multinomial Naive Bayes model with a majority-class baseline. It reports accuracy and a Wilson interval, per-class precision/recall/F1, macro/weighted averages, prevalence, confusion matrix, macro-F1 paired bootstrap interval and baseline deltas.

The caller may supply a split or generate a deterministic group-aware split. The benchmark fingerprints the snapshot/configuration and creates a content-derived experiment ID. The SQLite registry treats a dataset name/version as immutable.

Bootstrap intervals are percentile intervals from paired row resampling. They may be unstable with tiny or imbalanced holdouts; do not treat them as a substitute for larger, representative evaluation data.

## Commands

    signalbench agreement-cohen examples/datasets/annotator_agreement.json
    signalbench agreement-fleiss examples/datasets/fleiss_agreement.json
    signalbench benchmark examples/datasets/ml_text_benchmark.json
    signalbench split-groups examples/datasets/grouped_records.json
    signalbench validate-split examples/datasets/split_pair.json

## API routes

- POST /v1/measurement/agreement/cohen
- POST /v1/measurement/agreement/fleiss
- POST /v1/benchmark/naive-bayes
- POST /v1/datasets/split and POST /v1/datasets/validate
- POST /v1/reviews/annotations, GET /v1/reviews/disagreements, POST /v1/reviews/adjudications
- GET /v1/reviews/{item_id}/history
- GET /v1/experiments, GET /v1/experiments/{experiment_id}
- DELETE /v1/runs/{run_id}, DELETE /v1/experiments/{experiment_id}
- DELETE /v1/reviews/items/{item_id}, POST /v1/privacy/purge

## Privacy and storage

SQLite is local-first and may contain submitted text, annotation decisions and labels. Protect the database file and backups. The API binds to loopback by default. Delete individual runs, experiments or review items as appropriate, and configure a retention purge. Avoid logging request content. For untrusted network deployment, add authentication, TLS, rate limits and a deployment-specific security review before exposure.

## Performance measurement

Run python scripts/benchmark_core.py --sizes 100 1000 5000. This records elapsed time, throughput and peak traced Python allocations for deterministic response evaluation. It is a local microbenchmark, not a production load test. Record hardware, OS, Python version and workload when comparing results.
