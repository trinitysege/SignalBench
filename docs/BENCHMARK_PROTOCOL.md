# Measurement and benchmark protocol

SignalBench separates agreement measurement from predictive-model evaluation. The included datasets are synthetic examples that exercise the code paths; their results are not estimates of real-world quality.

## Annotation agreement

- **Cohen's kappa** supports two aligned annotator label vectors with nominal categories. Results include raw observed agreement, chance-expected agreement, item count and a Wilson 95% interval for raw agreement.
- **Fleiss' kappa** supports multiple annotators where every item has the same number of ratings.
- Kappa is sensitive to category prevalence and marginal distributions. Show raw agreement and category counts alongside kappa.
- Weighted Cohen's kappa for ordinal scales is not implemented. Do not use nominal kappa for ordered severity scales without a weighting scheme.

## Text-classification benchmark

The CLI and REST API compare a compact multinomial Naive Bayes classifier with a majority-class baseline.

1. Prepare independently labelled training and holdout splits.
2. Document split policy, dataset version, labelling rules and class definitions.
3. Include non-empty `text` and `label` fields.
4. Review accuracy, Wilson 95% interval, per-class precision/recall/F1, macro and weighted averages, confusion matrix and baseline deltas.
5. Inspect exact normalized text-overlap warnings and labels absent from training.
6. Repeated identical inputs produce the same content-derived experiment ID.

The caller supplies the holdout split; SignalBench does not silently randomize or stratify it. The benchmark cannot certify that data is representative, balanced, unbiased or free of duplicate entities.

## Immutable versions and experiment history

The SQLite registry stores train/test snapshots under `(dataset_name, dataset_version)`. Once registered, a version cannot be reused with different content. The API returns HTTP 409 and asks for a new version. Each experiment stores the dataset hash, configuration, metrics and result.

The local database may contain submitted text and labels. Protect it and keep it local. The API binds to localhost by default.

## Reproduce examples

    signalbench agreement-cohen examples/datasets/annotator_agreement.json
    signalbench agreement-fleiss examples/datasets/fleiss_agreement.json
    signalbench benchmark examples/datasets/ml_text_benchmark.json

API routes: `POST /v1/measurement/agreement/cohen`, `POST /v1/measurement/agreement/fleiss`, `POST /v1/benchmark/naive-bayes`, `GET /v1/experiments`, `GET /v1/experiments/{experiment_id}`, `GET /v1/datasets/versions`.

## Performance microbenchmark

Run `python scripts/benchmark_core.py --sizes 100 1000 5000`. It records elapsed time, throughput and peak traced Python allocations for deterministic response evaluation. This is a local microbenchmark, not a production load test. Record hardware, OS, Python version, workload and conditions when comparing measurements.
