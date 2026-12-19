# Changelog

Notable changes to SignalBench are documented here. Dates refer to repository publication, not implied earlier development.

## [0.2.0] - 2026-12-19

### Added
- Cohen's kappa and Fleiss' kappa for nominal annotation labels.
- Wilson intervals for raw agreement and classification accuracy.
- Per-class precision, recall, F1, macro/weighted averages and confusion matrices.
- Reproducible Naive Bayes benchmark against a majority-class baseline.
- Canonical dataset/configuration hashes, content-derived experiment IDs and immutable dataset-version checks.
- SQLite experiment registry and API routes for agreement, benchmark runs, history and dataset versions.
- CLI commands, synthetic fixtures, Hypothesis property-based tests and local performance microbenchmark.
- Contributor guide, code of conduct, benchmark protocol, roadmap and community launch kit.

### Changed
- Updated package/API version to 0.2.0.
- Bounded selected API request sizes and documented local data handling.
- Expanded architecture, results and employer demonstration documentation.

### Limitations
- Agreement metrics are nominal; weighted ordinal kappa is not implemented.
- Benchmark uses caller-supplied holdout split and a small educational Naive Bayes model.
- Synthetic fixture results are not production performance claims.
