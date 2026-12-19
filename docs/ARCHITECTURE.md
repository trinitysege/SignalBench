# SignalBench architecture

SignalBench separates the user interface from evaluation logic so the desktop application, command line and REST API can share the same deterministic functions.

```text
Desktop UI (Tkinter)      REST API (FastAPI)       CLI
          \                    |                    /
           \                   |                   /
                    Core evaluation library
          /             |              |            \
  Annotation       Evaluation       Workflow      Analytics/ML
                         |
                  SQLite run history
```

## Design principles

- **8 GB RAM baseline:** core workflows use standard-library Python and small JSON payloads.
- **Shared core:** UI and API call the same functions to avoid scoring drift.
- **Explainability:** scores return dimensions, flags and method labels.
- **Human oversight:** moderation is triage, not an automatic final enforcement decision.
- **Optional local AI:** model inference is not part of the required execution path.

## Modules

- `core.py`: annotation, response checks, ranking metrics, transcript QA, moderation, chatbot checks, routing, analytics and Naive Bayes.
- `desktop.py`: Tkinter workbench with task-specific JSON editors.
- `api.py`: FastAPI endpoints and request validation.
- `storage.py`: SQLite run-history primitive.
- `__main__.py`: CLI entry point.
