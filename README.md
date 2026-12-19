# SignalBench

**A lightweight, 8 GB RAM-friendly Python desktop application and REST API for AI data annotation, LLM response evaluation, search relevance, speech-transcript QA, content moderation, chatbot testing, workflow automation, analytics and machine-learning baselines.**

![SignalBench desktop application running](docs/screenshots/signalbench-desktop.webp)

*Actual desktop application screenshot captured from the running SignalBench Tkinter workbench.*

SignalBench brings practical AI data-quality workflows into one desktop workbench and exposes common checks through a Python API.

> **Hardware note:** The deterministic core and included examples are designed for 8 GB RAM laptops. Core workflows do not require a local language model. Optional local LLM integration uses an Ollama service and adds model-specific memory requirements.

## What it demonstrates

| Area | Practical workflow |
|---|---|
| Data annotation | Label support tickets, validate categories and compare with reference labels |
| AI response evaluation | Score generated answers against prompts, reference terms and prohibited content |
| Search relevance | Calculate Precision@k, Recall@k, MRR and nDCG@k |
| Speech annotation QA | Validate transcript segments, speaker IDs and timestamp ordering |
| Content moderation | Flag text using transparent keyword rules for human review |
| Chatbot testing | Run required phrase, forbidden phrase and response-length regression checks |
| Workflow automation | Apply allow-listed ticket routing and priority rules |
| Analytics | Summarise review outcomes and score distributions |
| ML development | Train and evaluate a compact Naive Bayes text classifier |
| Local AI | Optional Ollama connector for a model hosted on the same laptop |

The supplied datasets are synthetic portfolio examples. Keyword moderation and lexical response scoring are transparent baselines, not production policy decisions. Speech QA checks existing transcripts; it does not perform speech recognition.

## Quick start

Requirements: Python 3.10+, 8 GB RAM recommended, and Tk support for the desktop UI.

```bash
git clone https://github.com/trinitysege/SignalBench.git
cd SignalBench
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install and launch:

```bash
pip install -e ".[api,dev]"
signalbench desktop
```

Start the API:

```bash
signalbench api
```

Open http://127.0.0.1:8000/docs for interactive API documentation.

Run the demo and tests:

```bash
signalbench demo
pytest -q
```

## Optional local model

Install [Ollama](https://ollama.com/) separately and download a compact model that fits the laptop's available memory. Start Ollama before calling the endpoint. The deterministic evaluation tools do not depend on Ollama.

```bash
ollama pull gemma3:1b
```

Example local-model request:

```bash
curl -X POST http://127.0.0.1:8000/v1/local-model/chat \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma3:1b","prompt":"Summarise the purpose of data annotation in two sentences."}'
```

The API calls Ollama at `127.0.0.1:11434` by default. Override the service address with `OLLAMA_BASE_URL`.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service health |
| GET | `/v1/runs` | Read recent local evaluation runs |
| GET | `/v1/runs/summary` | Summarise run counts by workflow |
| POST | `/v1/annotation/suggest` | Suggest a label for text |
| POST | `/v1/responses/evaluate` | Evaluate one AI response |
| POST | `/v1/responses/evaluate-batch` | Evaluate a batch of responses |
| POST | `/v1/search/evaluate` | Calculate search ranking metrics |
| POST | `/v1/speech/check` | Validate transcript segments |
| POST | `/v1/moderation/scan` | Flag content for moderation review |
| POST | `/v1/chatbot/test` | Run chatbot regression assertions |
| POST | `/v1/workflows/route` | Apply safe ticket routing |
| POST | `/v1/analytics/summary` | Summarise score records |
| POST | `/v1/ml/train` | Train the in-memory Naive Bayes baseline |
| POST | `/v1/ml/predict` | Predict with the trained baseline |
| POST | `/v1/local-model/chat` | Call a model through local Ollama |

Example response evaluation:

```bash
curl -X POST http://127.0.0.1:8000/v1/responses/evaluate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"How do I reset my password?","response":"Open Settings and select Security.","reference_terms":["Settings","Security"]}'
```

Completed API and desktop runs are saved to a local SQLite database at `~/.signalbench/runs.sqlite3`; override the location with `SIGNALBENCH_DB_PATH`. The API's run-history endpoints return submitted input and output data. Treat the database as potentially sensitive. The API binds to localhost by default; do not expose it to an untrusted network without authentication, request limits and TLS.

## Repository layout

```text
SignalBench/
├── .github/workflows/     # CI and CodeQL
├── docs/                  # Architecture and employer demo guide
├── examples/datasets/     # Synthetic task datasets
├── src/signalbench/       # Core, API, desktop UI, storage and CLI
├── tests/                 # Automated tests
├── pyproject.toml
└── README.md
```

## Employer demonstration

1. Launch the desktop app and explain the shared evaluation core.
2. Run the annotation example and review the suggested category.
3. Evaluate an AI response and explain score dimensions and flags.
4. Calculate search relevance metrics for a ranked result list.
5. Run transcript timestamp and speaker checks.
6. Review moderation triage output and the human-review notice.
7. Start the API and submit a response using Swagger UI.
8. Train the ML baseline and evaluate its predictions.
9. Show the run-history screen, test suite and GitHub Actions workflow.
10. When available, demonstrate a compact local model through the Ollama connector.

See [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Technical choices

- Python for shared evaluation logic.
- Tkinter for the lightweight desktop interface.
- FastAPI for REST APIs and automatic OpenAPI docs.
- SQLite for persistent local evaluation history.
- Standard-library Naive Bayes baseline to keep memory use low.
- Optional Ollama adapter for local inference; no cloud AI API is required.

## Responsible use and limitations

Metrics depend on labelled data quality. Keyword moderation can miss context, misspellings and new abusive terms. Text overlap is not proof of factual correctness. Search ranking metrics require reliable relevance judgements. The Naive Bayes classifier is an educational baseline, not a production moderation system. Human review is required for consequential decisions.

## License

MIT. See [LICENSE](LICENSE).
