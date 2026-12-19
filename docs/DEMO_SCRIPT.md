# Employer demonstration script (10–12 minutes)

Use only the synthetic sample records. Do not describe demo metrics as production performance.

1. **Launch:** run signalbench desktop. Explain the shared Python evaluation core.
2. **Annotation:** use the annotation tab and show why low-confidence suggestions need review.
3. **Response evaluation:** show reference coverage and prohibited-phrase flags. Explain why lexical scoring is not semantic truth.
4. **Search relevance:** calculate Precision@k, Recall@k, MRR and nDCG.
5. **Agreement:** open Agreement & QA, calculate nominal Cohen's kappa, then weighted kappa with an explicitly ordered severity scale. Show the Fleiss example for more than two annotators.
6. **Adjudication:** create two labels for the same item, inspect the disagreement queue, record a final label and rationale, and inspect the decision history.
7. **Group-aware dataset validation:** load a grouped CSV, generate a split and inspect group-overlap and label-distribution diagnostics.
8. **Reproducible benchmark:** run the sample Naive Bayes benchmark and compare its class metrics/confusion matrix with the majority baseline. Explain the bootstrap interval and its small-sample warning.
9. **Experiment registry:** show dataset hash, immutable dataset version and content-derived experiment ID.
10. **API:** run signalbench api, visit /docs and submit a dataset validation or adjudication request.
11. **Performance:** run the microbenchmark and explain throughput/traced memory; do not present it as production capacity.
12. **Engineering evidence:** show the test suite, cross-platform CI, wheel build and CodeQL workflow.

State that the examples are synthetic, the group splitter is greedy and the application is a portfolio prototype rather than a production service.
