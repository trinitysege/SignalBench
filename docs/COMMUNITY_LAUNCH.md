# SignalBench community review and launch kit

This is an outreach kit, not evidence that the project has received endorsements, users, stars or external review.

## What to ask reviewers to examine

1. Are Cohen's and Fleiss' kappa implementations appropriate for nominal ratings and documented edge cases?
2. Are classification metrics and Wilson intervals calculated and labelled appropriately?
3. Is the caller-supplied holdout protocol clear enough to avoid accidental leakage?
4. Is dataset-version immutability understandable and useful?
5. Does the 8 GB RAM baseline remain realistic for the included fixtures and runner?

Ask reviewers to open an issue with the edge case, expected result, actual result and reference.

## Suggested LinkedIn post

> I have been developing SignalBench, a lightweight Python workbench for AI data quality and evaluation.
>
> It brings annotation support, response and search evaluation, speech transcript QA, moderation triage and workflow checks into one desktop app and REST API.
>
> The latest milestone adds Cohen's and Fleiss' kappa, per-class classification metrics, a Naive Bayes-versus-majority benchmark, immutable dataset versions and a local experiment registry.
>
> I am looking for constructive technical feedback, especially on the agreement metrics, benchmark protocol and keeping the core usable on an 8 GB RAM laptop.
>
> Code, tests and limitations: https://github.com/trinitysege/SignalBench
>
> The included datasets are synthetic demonstrations, not evidence of production performance.

## Suggested developer-community post

> **Project feedback request: lightweight AI data-quality and evaluation workbench**
>
> SignalBench is a Python desktop/API project exploring annotation QA, response evaluation, search metrics and workflow review. The latest milestone adds Cohen's/Fleiss' kappa, classification reports, a reproducible Naive Bayes baseline benchmark and immutable local dataset versions.
>
> I would value review of the statistical definitions and reproducibility design. Implementation, tests and benchmark protocol: https://github.com/trinitysege/SignalBench
>
> The fixtures are synthetic. I am looking for technical critique, not endorsements.

## Ethical outreach checklist

- Contact people or communities where project feedback is relevant and permitted.
- Personalize the request and be specific about what should be reviewed.
- Follow community self-promotion rules.
- Do not mass-message strangers or ask for stars as a substitute for review.
- Thank reviewers and document changes.
- Never claim a person is a user, contributor or endorser without consent and actual participation.

## Release discipline

For each meaningful release, publish version, date, changes, test matrix, limitations and upgrade notes. Do not manufacture a backdated commit history or claim continuous development that cannot be verified.
