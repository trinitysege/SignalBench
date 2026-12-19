# Contributing to SignalBench

Thanks for considering a contribution. SignalBench is an open-source portfolio workbench focused on AI data quality, human evaluation and reproducible measurement. Technical reviews, bug reports, documentation improvements and code contributions are welcome.

## Good first contributions

- Add edge-case tests for Cohen's/Fleiss' kappa or classification metrics.
- Review benchmark split design and leakage documentation.
- Add a small, clearly licensed synthetic fixture.
- Improve CLI errors, API validation, desktop accessibility or usability.
- Propose a metric with a clear definition, assumptions and tests.

## Development setup

Python 3.10+; the deterministic core needs no GPU or local LLM.

    python -m venv .venv
    pip install -e ".[api,dev]"
    pytest -q

## Pull request expectations

1. Describe the user problem and smallest useful change.
2. Add tests, including edge cases and invalid inputs.
3. Keep runtime dependencies lightweight; use optional extras.
4. Label results as rule-based, heuristic, human-rated or model-derived.
5. Do not commit personal data, confidential content, API keys or unlicensed datasets.
6. Document assumptions, metric definitions, dataset versions and limitations.
7. Run tests locally and include the result in the PR description.

## Benchmark data rules

Use synthetic, public-domain or explicitly licensed data. Never upload private annotation tasks, user conversations or identifiable data. A dataset name/version is immutable once registered: create a new version when content changes. Keep train/test separation explicit and disclose known limitations.

## Conduct and scope

Be constructive and specific; technical disagreement is welcome. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). SignalBench is a portfolio and learning project, not a production service. Proposals should include a use case, test strategy and resource impact for an 8 GB RAM environment.
