# SignalBench

**A lightweight, reproducible AI data-quality and evaluation workbench for annotation QA, human review and Python tooling.**

![SignalBench desktop application running](docs/screenshots/signalbench-desktop.webp)

*Actual desktop application screenshot captured from the running SignalBench Tkinter workbench.*

SignalBench combines practical review workflows in one 8 GB RAM-friendly Python desktop app and REST API. The deterministic core runs without a local LLM or GPU; optional Ollama inference is separate.

## What makes this more than a collection of demos?

SignalBench now includes a shared evaluation core plus a measurement and experiment layer:

- **Annotation agreement:** Cohen's kappa for two raters and Fleiss' kappa for fixed-size multi-rater panels.
- **Statistical context:** raw agreement, chance-expected agreement and Wilson 95% intervals.
- **Classification evaluation:** per-class precision, recall and F1, macro/weighted averages, confusion matrices and accuracy intervals.
- **Baseline comparison:** compact multinomial Naive Bayes evaluated against a majority-class baseline.
- **Reproducibility:** canonical dataset/configuration hashes and content-derived experiment IDs.
- **Dataset governance:** immutable dataset name/version records and stored train/test snapshots in SQLite.
- **Experiment history:** queryable local registry and REST API.
- **Operational workflows:** annotation suggestions, response checks, search ranking metrics, transcript QA, moderation triage, chatbot regression, ticket routing and analytics.

## Quick start

Python 3.10+; 8 GB RAM recommended. Tk support is needed for the desktop UI.

```bash
git clone https://github.com/trinitysege/SignalBench.git
cd SignalBench
python -m venv .venv
```

Activate the environment, then:

```bash
# Windows PowerShell activation:
.venv\Scripts\Activate.ps1

# macOS / Linux activation:
# source .venv/bin/activate

pip install -e ".[api,dev]"
signalbench desktop
```

Run tests and the example CLI workflows:

```bash
pytest -q
signalbench agreement-cohen examples/datasets/annotator_agreement.json
signalbench agreement-fleiss examples/datasets/fleiss_agreement.json
signalbench benchmark examples/datasets/ml_text_benchmark.json
python scripts/benchmark_core.py --sizes 100 1000 5000
```

## Reproducible evaluation example

The benchmark expects an explicit training split and holdout split. It does not silently randomize the data.

```bash
signalbench benchmark examples/datasets/ml_text_benchmark.json
```

It reports Naive Bayes and majority-baseline results, per-class precision/recall/F1, macro and weighted averages, confusion matrix, Wilson accuracy interval, exact text-overlap warnings, dataset/configuration hashes and a stable experiment ID.

The example data is synthetic and intentionally small. It demonstrates the workflow, not real-world predictive performance. Review [the benchmark protocol](docs/BENCHMARK_PROTOCOL.md) before using real datasets.

## API

Start the local API:

```bash
signalbench api
```

Open http://127.0.0.1:8000/docs.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/v1/measurement/agreement/cohen` | Two-rater nominal agreement |
| POST | `/v1/measurement/agreement/fleiss` | Multi-rater nominal agreement |
| POST | `/v1/benchmark/naive-bayes` | Reproducible model/baseline comparison |
| GET | `/v1/experiments` | List stored experiments |
| GET | `/v1/experiments/{experiment_id}` | Retrieve experiment result |
| GET | `/v1/datasets/versions` | List immutable dataset versions |
| POST | `/v1/responses/evaluate` | Evaluate one AI response |
| POST | `/v1/search/evaluate` | Precision@k, Recall@k, MRR and nDCG@k |
| GET | `/v1/runs` | Recent local workflow runs |

Completed runs and experiment snapshots are stored in `~/.signalbench/runs.sqlite3`; override with `SIGNALBENCH_DB_PATH`. The database can contain submitted text and labels: protect it as sensitive data. The API binds to localhost by default. Do not expose it to untrusted networks without authentication, request limits and TLS.

## Architecture and engineering evidence

- [Architecture](docs/ARCHITECTURE.md)
- [Benchmark protocol and metric assumptions](docs/BENCHMARK_PROTOCOL.md)
- [Sample results and limitations](docs/RESULTS.md)
- [Employer demonstration script](docs/DEMO_SCRIPT.md)
- [Development roadmap](ROADMAP.md)
- [Changelog](CHANGELOG.md)
- [Contributing guide](CONTRIBUTING.md)
- [Community review and launch kit](docs/COMMUNITY_LAUNCH.md)

## Resource and performance notes

The deterministic core uses standard-library Python and small payloads. Run the included microbenchmark in your target environment to measure throughput and traced Python allocations. It is a single-process microbenchmark, not a production load test; no universal performance claim is made.

Optional local LLM inference uses Ollama and has separate model-specific memory requirements. It is not required for ordinary workflows.

## Responsible use and limitations

- Agreement functions support nominal labels; weighted ordinal kappa is not implemented.
- Kappa is sensitive to category prevalence; interpret alongside raw agreement and category distributions.
- Benchmark splits are caller-supplied. Exact text overlap is checked, but entity-level leakage and representativeness require human review.
- Naive Bayes is an educational baseline, not a production classifier.
- Keyword moderation and lexical response scoring are heuristics, not semantic truth or production policy.
- Speech QA checks existing transcripts; it does not perform speech recognition.
- Sample datasets are synthetic. Do not present their scores as evidence of production quality.
- Human review remains necessary for consequential decisions.

## License

MIT. See [LICENSE](LICENSE).
