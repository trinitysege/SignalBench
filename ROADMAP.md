# SignalBench roadmap

This roadmap records priorities and scope, not promises of production deployment.

## 0.3.0 — quality measurement and human review

- Desktop Agreement & QA, Benchmark & Experiments and Human Adjudication tabs.
- Nominal and weighted Cohen's kappa; Fleiss' kappa; prevalence reporting.
- Wilson accuracy intervals and paired bootstrap intervals for macro-F1.
- Group-aware train/test splitting and split diagnostics.
- Annotation disagreement queues, manual adjudication and decision history.
- SQLite schema versioning, targeted deletion and age-based retention.
- API request bounds, privacy-aware structured event logging and local-only default.
- Cross-platform CI, source/wheel packaging verification and tag-triggered release workflow.

## Next priorities

### Measurement quality
- Add independent reference vectors from multiple trusted implementations and published examples.
- Consider prevalence-aware agreement summaries and weighted Fleiss variants.
- Add subgroup confidence intervals with explicit sample-size warnings.

### Evaluation integrity
- Add entity/group metadata policies and time-aware split options where appropriate.
- Add configurable duplicate-scan budgets and richer near-duplicate review.
- Add search-ranking benchmark fixtures with documented query-level aggregation.

### Human review
- Add configurable annotation rubrics and reviewer role permissions if a multi-user deployment is introduced.
- Add sampling plans for QA review and adjudication workload reports.
- Add auditable export formats with redaction options.

### Engineering reliability
- Add SQLite migration tests across each released schema version.
- Add a bounded background task model only if demonstrated by workload need.
- Continue measuring memory and latency on an 8 GB RAM laptop before optimizing.

## Out of scope

- Requiring GPU hardware or large local models.
- Claiming semantic factuality or production-grade moderation from keyword heuristics.
- Presenting synthetic benchmark values as real-world model performance.
- Fabricating stars, forks, users, endorsements or contributor activity.
