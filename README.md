# SignalBench

**A lightweight AI data-quality and evaluation workbench for annotation QA, human review and reproducible Python tooling.**

![SignalBench desktop application running](docs/screenshots/signalbench-desktop.webp)

*Live SignalBench 0.3 desktop screenshot. The full tab bar includes Agreement & QA, Benchmark & Experiments and Human Adjudication; the Human Adjudication workspace is open.*

SignalBench combines practical review workflows in one Python desktop application and REST API. The deterministic core is designed for an 8 GB RAM laptop and does not require a GPU or local LLM. Optional Ollama inference remains separate.

## End-to-end quality workflow

SignalBench is intended to demonstrate a connected lifecycle rather than another collection of standalone dashboards:

**Annotate → Measure agreement → Resolve disagreements → Validate datasets → Evaluate models → Compare baselines → Retain experiment evidence**

### Desktop workbench

The desktop application now includes:
- Existing task tabs for annotation, response QA, search relevance, transcript QA, moderation triage, chatbot tests, workflow routing, analytics and a compact ML baseline.
- **Agreement & QA:** load JSON or annotation CSV, calculate Cohen's or Fleiss' kappa, add weighted kappa for ordinal labels, review classification metrics and export reports.
- **Benchmark & Experiments:** load train/test JSON or grouped CSV, run the Naive Bayes benchmark, inspect split diagnostics and save experiment snapshots.
- **Human Adjudication:** record annotator labels and rationales, inspect disagreement queues, record final decisions and retain decision history.
- **Run History:** inspect recent local runs.

CSV for agreement requires item_id, annotator and label columns. Benchmark CSV requires text, label and group_id; each group remains wholly in one split.

### Measurement and statistics

- Cohen's kappa for nominal labels and linear/quadratic weighted kappa for ordinal labels with explicit category order.
- Fleiss' kappa for equal-size multi-rater panels.
- Raw and expected agreement, category prevalence and Wilson intervals.
- Per-class precision, recall and F1; macro/weighted averages and confusion matrices.
- Deterministic paired-bootstrap confidence intervals for macro-F1.

### Dataset integrity and reproducible experiments

- Group-aware deterministic train/test splitting.
- Split validation for group overlap, exact duplicate text and bounded near-duplicate candidates.
- Label-distribution diagnostics for train and test partitions.
- Naive Bayes comparison against a majority-class baseline.
- SHA-256 dataset/configuration fingerprints and content-derived experiment IDs.
- Immutable dataset name/version records and an SQLite experiment registry.

Automated leakage checks are diagnostics, not proof that data is representative or free from entity, temporal or semantic leakage. Review dataset design and split policy.

## Quick start

Python 3.10+; 8 GB RAM recommended. Tk support is needed for the desktop UI.

~~~bash
git clone https://github.com/trinitysege/SignalBench.git
cd SignalBench
python -m venv .venv
~~~

Activate the environment, then install:

~~~bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

pip install -e ".[api,dev]"
signalbench desktop
~~~

## Reproduce the included examples

~~~bash
pytest -q
signalbench demo
signalbench agreement-cohen examples/datasets/annotator_agreement.json
signalbench agreement-fleiss examples/datasets/fleiss_agreement.json
signalbench benchmark examples/datasets/ml_text_benchmark.json
python scripts/benchmark_core.py --sizes 100 1000 5000
~~~

All committed datasets are synthetic fixtures for demonstrating software behaviour. Their scores are not evidence of real-world model quality or business performance.

## REST API

Start the local API:

~~~bash
signalbench api
~~~

Open http://127.0.0.1:8000/docs.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | /v1/measurement/agreement/cohen | Nominal or weighted two-rater agreement |
| POST | /v1/measurement/agreement/fleiss | Multiple-rater agreement |
| POST | /v1/datasets/split | Group-aware train/test split |
| POST | /v1/datasets/validate | Group and duplicate leakage diagnostics |
| POST | /v1/benchmark/naive-bayes | Reproducible model/baseline comparison |
| POST | /v1/reviews/annotations | Record annotator judgement |
| GET | /v1/reviews/disagreements | Retrieve unresolved disagreement queue |
| POST | /v1/reviews/adjudications | Record final label and rationale |
| GET | /v1/reviews/{item_id}/history | Retrieve decision history |
| GET | /v1/experiments | List experiments |
| GET | /v1/experiments/{experiment_id} | Retrieve an experiment |
| DELETE | /v1/runs/{run_id} | Delete a saved run |
| DELETE | /v1/experiments/{experiment_id} | Delete an experiment and unreferenced snapshot |
| DELETE | /v1/reviews/items/{item_id} | Delete item annotations and adjudications |
| POST | /v1/privacy/purge | Delete records older than a retention period |

API requests are bounded by field/list limits and a 2 MiB Content-Length check. The deterministic API binds to 127.0.0.1 by default. The local SQLite file can contain prompts, records and annotation decisions; protect it and backups. Do not expose the API to an untrusted network without authentication, TLS, rate limiting and a deployment-specific review.

## Architecture and engineering evidence

- [Architecture](docs/ARCHITECTURE.md)
- [Benchmark and measurement protocol](docs/BENCHMARK_PROTOCOL.md)
- [Sample results and limitations](docs/RESULTS.md)
- [Employer demonstration script](docs/DEMO_SCRIPT.md)
- [Development roadmap](ROADMAP.md)
- [Changelog](CHANGELOG.md)
- [Release checklist](docs/RELEASE_CHECKLIST.md)
- [Contribution guide](CONTRIBUTING.md)
- [Community review kit](docs/COMMUNITY_LAUNCH.md)

### CI and release engineering

GitHub Actions validates Python 3.10, 3.11 and 3.12 on Linux, and Python 3.12 on Windows and macOS. A separate job builds source and wheel distributions and smoke-tests wheel installation. CodeQL runs separately. The manual Performance smoke workflow uploads raw benchmark output as an artifact. Pushing a version tag triggers the Release workflow.

## Resource and performance notes

The deterministic core uses standard-library Python and small payloads. The benchmark script measures response-evaluation throughput and traced Python allocations on the machine where it runs. It is a local microbenchmark, not a production load test; no universal performance claim is made. Record the laptop model, RAM, operating system, Python version and raw output when publishing results.

Optional local LLM inference uses Ollama and has separate model-specific memory requirements. It is not needed for ordinary workflows.

## Responsible use and known limitations

- Weighted Cohen's kappa requires a valid, explicitly ordered category list.
- Fleiss' kappa expects a fixed number of ratings per item.
- Kappa can be sensitive to category prevalence; read it with raw agreement and label distributions.
- Group-aware splitting is greedy and does not guarantee perfect class stratification.
- Near-duplicate scanning is bounded and cannot identify every semantic or entity-level leakage path.
- Bootstrap intervals from small or imbalanced holdouts can be unstable.
- Naive Bayes is an educational baseline, not a production classifier.
- Keyword moderation and lexical response scoring are heuristics, not semantic truth or production policy.
- Speech QA checks existing transcripts; it does not perform speech recognition.
- Human review remains necessary for consequential decisions.

## License

MIT. See LICENSE.
