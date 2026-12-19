# SignalBench community review and launch kit

This is a request for technical feedback, not evidence of endorsements, users, stars or third-party validation.

## What reviewers can examine

1. Compare nominal and weighted Cohen's kappa against reference test vectors.
2. Check Fleiss' kappa and category prevalence handling.
3. Review group-aware split diagnostics and possible leakage edge cases.
4. Review adjudication history and deletion behaviour.
5. Inspect SQLite migrations and API request limits.
6. Verify cross-platform installation and packaged wheel behaviour.

Please submit reproducible examples, expected outputs and references. Use synthetic or publishable data only.

## Suggested LinkedIn post

> I have been building SignalBench, a lightweight Python workbench for AI data quality and evaluation.
>
> The latest milestone connects annotation agreement, human adjudication, group-aware dataset validation and reproducible model benchmarking in one desktop application and REST API.
>
> It includes nominal and weighted Cohen's kappa, Fleiss' kappa, per-class classification metrics, bootstrap intervals, group-aware splits, a Naive Bayes-versus-majority baseline and an experiment registry.
>
> I am looking for technical feedback on the statistical definitions, split-integrity checks and the trade-offs of keeping the application usable on an 8 GB RAM laptop.
>
> Code, tests and limitations: https://github.com/trinitysege/SignalBench
>
> The included examples are synthetic. I am looking for critique and reproducible test cases, not endorsements.

## Suggested developer-community post

> **Technical review request: lightweight annotation QA and reproducible evaluation workbench**
>
> SignalBench is a Python desktop/API project combining agreement measurement, adjudication, group-aware dataset validation and baseline benchmarking. It includes weighted Cohen's kappa, Fleiss' kappa, macro-F1 bootstrap intervals and an experiment registry.
>
> I would value review of the metric implementation, dataset split checks and API/storage design. Source, test suite and protocol: https://github.com/trinitysege/SignalBench
>
> Sample datasets are synthetic; I am inviting technical critique rather than asking for stars.

## Ethical outreach

- Contact communities where the topic is relevant and feedback requests are allowed.
- Personalize the request and ask specific technical questions.
- Do not mass-message strangers or ask for stars as a substitute for review.
- Thank reviewers and document accepted/rejected suggestions.
- Never describe someone as a user, contributor or endorser without actual participation and permission.

## Release discipline

Publish the test matrix, build results, limitations and performance evidence with each release. Keep the commit history genuine. The tagged Release workflow creates a GitHub Release and attaches source/wheel distributions when a maintainer pushes a version tag after merge.
