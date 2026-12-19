# Contributing to SignalBench

Thanks for considering a contribution. SignalBench is an open-source workbench focused on AI data quality, annotation QA, human review and reproducible measurement. Technical reviews, bug reports, documentation improvements and code contributions are welcome.

## Good first contributions

- Add published reference test vectors for nominal or weighted agreement metrics.
- Review group-aware splitting, leakage diagnostics and near-duplicate scan boundaries.
- Add a small, explicitly licensed synthetic dataset fixture with group IDs.
- Test adjudication reopening and retention edge cases.
- Improve desktop accessibility/usability or CSV validation.
- Add package installation checks or cross-platform fixes.

## Development setup

Python 3.10 or newer. The deterministic core needs no GPU or local LLM.

    python -m venv .venv
    pip install -e ".[api,dev]"
    pytest -q
    signalbench demo

## Pull request expectations

1. Describe the use case and smallest useful change.
2. Add unit and edge-case tests.
3. Keep runtime dependencies lightweight; use optional extras.
4. Distinguish rule-based, heuristic, human-rated and model-derived outputs.
5. Do not commit personal data, confidential content, API keys or unlicensed datasets.
6. Document assumptions, metric definitions, split policies, dataset versions and limitations.
7. Run tests locally and include results in the pull request description.

## Benchmark data rules

Use synthetic, public-domain or explicitly licensed data. Never upload private annotation tasks or identifiable user records. A dataset name/version is immutable once registered; increment the version when content changes. Keep train/test separation explicit, include suitable group IDs and disclose limitations.

## Review and conduct

Be constructive and specific. Technical disagreement is welcome. See CODE_OF_CONDUCT.md.

SignalBench is a portfolio and learning project, not a production service. Proposals should include a test strategy, data/privacy impact and resource cost for an 8 GB RAM environment.
