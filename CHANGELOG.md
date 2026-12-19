# Changelog

## [0.3.0] - 2026-12-19

### Added
- Desktop Agreement & QA, Benchmark & Experiments and Human Adjudication workflows with JSON/CSV import and report export.
- Nominal, linear-weighted and quadratic-weighted Cohen's kappa; Fleiss' kappa and label prevalence.
- Paired bootstrap confidence intervals for macro-F1.
- Group-aware deterministic splitting, split validation, group overlap detection and bounded duplicate scans.
- Annotation disagreement queue, manual adjudication rationale and decision history; one active annotation per item/annotator.
- SQLite schema version 3 with migrations, unique annotation index, thread-safe write serialisation, targeted deletion and retention purge.
- API request size/field bounds and privacy-conscious structured event logging.
- Linux, Windows and macOS CI, source/wheel build checks and tag-triggered release workflow.

### Changed
- Updated package and API version to 0.3.0.
- Updated desktop demo flow, architecture, benchmark protocol and release documentation.

### Limitations
- Group splitting is greedy and does not guarantee perfect class stratification.
- Near-duplicate scans are bounded; entity/time leakage requires data-specific checks.
- Bootstrap intervals are unstable on small or imbalanced holdouts.
- The desktop screenshot currently depicts the earlier core workbench and should be recaptured after launching 0.3.0.
