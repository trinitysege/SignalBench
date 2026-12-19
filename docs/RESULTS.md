# Sample evaluation notes

All values are generated from synthetic portfolio examples. They demonstrate how metrics are calculated; they are not claims about production performance.

## Search ranking

The sample query has relevance grades 3, 0, 2 and 1. At k=3, two retrieved results are relevant, so Precision@3 is 2/3. The first relevant result is at rank 1, giving MRR=1.0. nDCG discounts relevant results according to rank.

## Response evaluation

The evaluator reports weighted prompt overlap, reference-term coverage, minimum-length adequacy and prohibited phrase checks. Weights are visible in `core.py`; use a documented rubric and validation set before changing them.

## Moderation triage

The included keyword lexicon catches a few explicit sample phrases. It is intentionally small and cannot reliably infer context, intent, sarcasm or emerging harmful language. It must not be used as an autonomous production moderation policy.

## ML baseline

The included Naive Bayes classifier demonstrates a simple, interpretable supervised text-classification workflow. The train/test records are synthetic and deliberately small. A real assessment should use a larger, representative, stratified dataset and report per-class precision, recall and F1, plus confusion matrices.
