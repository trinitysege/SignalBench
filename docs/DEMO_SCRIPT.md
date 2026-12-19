# Employer demo script (5–7 minutes)

1. **Launch:** run `signalbench desktop`. Explain that the UI is a thin layer over shared evaluation functions.
2. **Annotation:** run the sample ticket and discuss why a low-confidence label should be reviewed.
3. **Response evaluation:** show reference-term coverage and prohibited phrase checks. Explain that lexical scoring is a baseline, not semantic truth.
4. **Search relevance:** explain Precision@k, Recall@k, MRR and nDCG using the sample ranking.
5. **Speech QA:** show transcript timestamp and speaker validation. Clarify that this module checks existing transcripts, not raw audio.
6. **Moderation:** show keyword flags and human-review routing.
7. **API:** run `signalbench api`, visit `/docs`, and submit a response evaluation.
8. **Tests and CI:** run `pytest -q` and open the GitHub Actions CI workflow.
9. **ML baseline:** explain multinomial Naive Bayes and the labelled synthetic dataset.

Use only the synthetic sample records. Do not describe the demo metrics as production performance.
