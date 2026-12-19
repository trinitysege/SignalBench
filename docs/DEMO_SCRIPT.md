# Employer demonstration script (7–9 minutes)

1. **Launch:** run `signalbench desktop`. Explain the shared evaluation functions.
2. **Annotation:** run the sample ticket and discuss why low-confidence labels need review.
3. **Response evaluation:** show reference-term coverage and prohibited-phrase checks. Lexical scoring is not semantic truth.
4. **Search relevance:** explain Precision@k, Recall@k, MRR and nDCG.
5. **Annotation agreement:** run the Cohen and Fleiss examples; explain observed versus chance-expected agreement.
6. **Reproducible benchmark:** run `signalbench benchmark examples/datasets/ml_text_benchmark.json`; compare Naive Bayes with majority baseline and inspect class metrics/confusion matrix.
7. **Experiment registry:** show dataset hashes, immutable versions and content-derived IDs.
8. **API:** run `signalbench api`, visit `/docs`, submit agreement or benchmark requests.
9. **Performance:** run the microbenchmark and explain throughput/traced memory; do not present it as a production capacity test.
10. **Tests and CI:** run `pytest -q` and inspect GitHub Actions.

Use only synthetic sample records. Do not describe demo metrics as production performance.
