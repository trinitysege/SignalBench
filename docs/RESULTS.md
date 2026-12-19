# Evaluation and measurement notes

All committed examples are synthetic portfolio fixtures. Their results demonstrate calculations and software behaviour; they are not claims about production accuracy, annotation quality or business performance.

## Search ranking

The search evaluator calculates Precision@k, Recall@k, MRR and nDCG@k from labelled relevance grades. Results depend on the quality and consistency of the relevance judgements supplied.

## Annotation agreement

The measurement module reports Cohen's kappa for two annotators and Fleiss' kappa for a fixed number of annotators per item. Raw agreement is also shown because kappa can be sensitive to class prevalence and marginal distributions. The implementation is nominal, not weighted ordinal agreement.

## Classification benchmark

Run `signalbench benchmark examples/datasets/ml_text_benchmark.json`. The benchmark reports Naive Bayes beside a majority baseline, per-class precision/recall/F1, macro/weighted averages, a confusion matrix and a Wilson interval for accuracy. The split is caller-supplied; exact text overlap is checked, but representativeness and leakage-free entity splitting are not certified.

Do not quote synthetic benchmark metrics as real-world performance. A credible evaluation needs representative data, independent labels, documented split design, appropriate baselines and subgroup-error review.

## Performance

Run `python scripts/benchmark_core.py --sizes 100 1000 5000` to measure response-evaluation throughput and peak traced Python allocations in the current environment. Compare results only when hardware, runtime and workload are documented.

## Moderation and responsible use

The keyword lexicon catches a few explicit sample phrases. It cannot reliably infer context, intent, sarcasm or emerging harmful language. It must not be used as an autonomous production moderation policy.

## ML baseline

Naive Bayes is an educational CPU-friendly baseline, not a production decision system. Human review remains necessary for consequential outcomes.
