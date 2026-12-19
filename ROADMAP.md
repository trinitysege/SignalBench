# SignalBench roadmap

This roadmap describes priorities, not promises or claims that every capability is complete.

## 0.2.0 measurement and reproducibility milestone

- Cohen's and Fleiss' kappa for nominal annotation labels.
- Wilson intervals and class-level precision/recall/F1, macro/weighted averages and confusion matrices.
- Reproducible Naive Bayes benchmark against a majority baseline.
- Dataset/configuration hashes, deterministic experiment IDs and immutable versions.
- SQLite experiment registry, API routes, CLI commands and property-based tests.
- Contributor guidance, benchmark protocol and public issue templates.

## Next priorities

### Measurement quality
- Weighted Cohen's kappa for ordinal labels with explicit weighting schemes.
- Prevalence-aware agreement summaries.
- Bootstrap confidence intervals for macro-F1 with bounded runtime and clear methodology.

### Evaluation depth
- Search-ranking baseline comparisons on labelled query sets.
- Per-slice metrics for datasets with appropriate, non-sensitive attributes.
- Threshold analysis for models exposing calibrated scores.

### Engineering reliability
- Database migration/version tests and structured logging.
- Authentication only if a supported network deployment mode is introduced; localhost remains the safe default.
- Profile before optimizing hot paths; keep resource benchmarks reproducible.

### Open-source collaboration
- Invite independent technical review of metric definitions and benchmark methodology.
- Triage issues and document design decisions.
- Prefer focused PRs and real release notes over artificial commit activity.

## Out of scope for now

- Requiring GPU hardware or large local models.
- Claiming production-grade moderation or semantic factuality scoring from keyword heuristics.
- Publishing synthetic benchmark numbers as real-world accuracy.
- Fabricating stars, forks, endorsements, contributors or release activity.
