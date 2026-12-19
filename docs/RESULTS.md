# Evaluation and measurement notes

All committed examples are synthetic portfolio fixtures. They demonstrate calculations and software behaviour, not production accuracy, annotation quality or business performance.

## Agreement

Cohen's kappa handles two annotators. Nominal agreement is the default. Linear and quadratic weighted variants require an explicit category order and are intended for ordinal labels. Fleiss' kappa handles fixed-size multi-rater panels. Reports include raw/expected agreement and label prevalence because kappa is sensitive to marginals.

## Dataset integrity

The group-aware splitter keeps records with the same group_id in one partition. It uses a deterministic greedy procedure and does not guarantee perfect class stratification. The validator checks group overlap, exact normalized text duplicates and near-duplicate candidates with a bounded pair scan. These checks cannot detect every semantic, temporal or entity-level leakage path.

## Classification benchmark

Run signalbench benchmark examples/datasets/ml_text_benchmark.json. SignalBench compares a multinomial Naive Bayes baseline with a majority-class baseline and reports accuracy, Wilson interval, per-class metrics, macro/weighted averages, confusion matrix and paired bootstrap interval for macro-F1.

The caller supplies the holdout split. A bootstrap interval from a very small or imbalanced sample can be unstable. Do not quote synthetic benchmark metrics as evidence of real-world model performance. A credible evaluation needs representative data, independent labels, documented split design, group-aware separation and subgroup-error review.

## Human adjudication

The disagreement queue displays label votes and majority suggestions but does not silently turn a majority into the final decision. Ties remain unresolved until a reviewer records a final label and rationale. A later annotation reopens a previously adjudicated item.

## Performance

Run python scripts/benchmark_core.py --sizes 100 1000 5000 to measure response-evaluation throughput and peak traced Python allocations. Compare only runs with documented hardware, operating system, Python version and workload. The script is a local microbenchmark, not a production load test.

## Moderation and responsible use

The keyword lexicon catches only a few explicit sample phrases. It cannot reliably infer context, intent, sarcasm or emerging harmful language. It must not be used as an autonomous production moderation policy.

## ML baseline

Naive Bayes is an educational, CPU-friendly baseline. It is useful for demonstrating an evaluation workflow, not for production decision-making. Human review remains necessary for consequential outcomes.
