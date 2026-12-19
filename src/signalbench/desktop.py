"""Tkinter desktop workbench with evaluation history."""
import json
import tkinter as tk
from tkinter import messagebox, ttk
from . import core
from .storage import RunStore

EXAMPLES = {
    "Annotation": {"text": "I was charged twice for my subscription invoice."},
    "Response QA": {"prompt": "How do I reset my password?", "response": "Open Settings, select Security, and choose Reset password.", "reference_terms": ["Settings", "Security"], "prohibited_terms": ["share your password"]},
    "Search": {"results": [{"document_id": "KB-1", "relevance": 3}, {"document_id": "KB-2", "relevance": 0}, {"document_id": "KB-3", "relevance": 2}], "k": 3},
    "Speech QA": {"segments": [{"start": 0, "end": 1.8, "speaker": "S1", "text": "Hello, how can I help?"}, {"start": 2, "end": 3.5, "speaker": "S2", "text": "I need help with an invoice."}]},
    "Moderation": {"text": "I will hurt you if you do not reply."},
    "Chatbot Tests": {"response": "I can help you reset your password in Settings.", "required": ["reset your password"], "forbidden": ["send me your password"], "max_words": 40},
    "Workflow": {"ticket": {"ticket_id": "T-104", "subject": "Payment charged twice", "text": "Please refund the duplicate invoice."}},
    "Analytics": {"records": [{"score": 92, "status": "pass"}, {"score": 61, "status": "review"}, {"score": 88, "status": "pass"}]},
    "ML Baseline": {
        "train_texts": ["invoice refund payment", "subscription renewal invoice", "login password account", "reset account password", "app crash error", "bug broken application"],
        "train_labels": ["billing", "billing", "account", "account", "technical", "technical"],
        "test_texts": ["refund invoice", "password login", "application crash"],
        "test_labels": ["billing", "account", "technical"]
    },
}

def run_ml_demo(payload):
    model = core.NaiveBayesTextClassifier().fit(payload["train_texts"], payload["train_labels"])
    return {"vocabulary_size": len(model.vocabulary),
            "evaluation": model.evaluate(payload["test_texts"], payload["test_labels"]),
            "notice": "Synthetic labelled examples; illustrative baseline only."}

RUNNERS = {
    "Annotation": lambda x: core.suggest_label(x["text"]),
    "Response QA": lambda x: core.evaluate_response(x["prompt"], x["response"], x.get("reference_terms", []), x.get("prohibited_terms", [])),
    "Search": lambda x: core.evaluate_search(x["results"], x.get("k", 5)),
    "Speech QA": lambda x: core.check_speech_segments(x["segments"]),
    "Moderation": lambda x: core.scan_moderation(x["text"]),
    "Chatbot Tests": lambda x: core.run_chatbot_tests(x["response"], x.get("required", []), x.get("forbidden", []), x.get("max_words", 200)),
    "Workflow": lambda x: core.route_ticket(x["ticket"]),
    "Analytics": lambda x: core.analytics_summary(x["records"]),
    "ML Baseline": run_ml_demo,
}

class SignalBenchApp:
    def __init__(self, root):
        self.root, self.store = root, RunStore()
        root.title("SignalBench — AI Data Quality Workbench")
        root.geometry("1050x700")
        root.minsize(820, 540)
        head = ttk.Frame(root, padding=14)
        head.pack(fill="x")
        ttk.Label(head, text="SignalBench", font=("Segoe UI", 20, "bold")).pack(anchor="w")
        ttk.Label(head, text="AI annotation • evaluation • quality operations • analytics").pack(anchor="w")
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=8)
        self.inputs, self.outputs = {}, {}
        for name in RUNNERS:
            self._add_tab(name)
        self._add_history_tab()

    def _add_tab(self, name):
        frame = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(frame, text=name)
        ttk.Label(frame, text="Input JSON", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        source = tk.Text(frame, height=11, wrap="word", font=("Consolas", 10))
        source.pack(fill="x", pady=5)
        source.insert("1.0", json.dumps(EXAMPLES[name], indent=2))
        bar = ttk.Frame(frame)
        bar.pack(fill="x", pady=4)
        ttk.Button(bar, text="Run evaluation", command=lambda n=name: self._run(n)).pack(side="left")
        ttk.Button(bar, text="Load example", command=lambda n=name: self._load(n)).pack(side="left", padx=8)
        ttk.Label(frame, text="Result", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8, 0))
        result = tk.Text(frame, height=15, wrap="word", font=("Consolas", 10), state="disabled")
        result.pack(fill="both", expand=True, pady=5)
        self.inputs[name], self.outputs[name] = source, result

    def _add_history_tab(self):
        frame = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(frame, text="Run History")
        ttk.Label(frame, text="Recent local evaluations", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        ttk.Button(frame, text="Refresh", command=self._refresh_history).pack(anchor="w", pady=6)
        self.history = tk.Text(frame, wrap="word", font=("Consolas", 10), state="disabled")
        self.history.pack(fill="both", expand=True)
        self._refresh_history()

    def _refresh_history(self):
        rows = self.store.list(50)
        text = "\n\n".join(f"#{r['id']}  {r['created_at']}\n{r['workflow']}\n{json.dumps(r['result'], ensure_ascii=False)}" for r in rows)
        self.history.configure(state="normal")
        self.history.delete("1.0", "end")
        self.history.insert("1.0", text or "No evaluations saved yet.")
        self.history.configure(state="disabled")

    def _load(self, name):
        widget = self.inputs[name]
        widget.delete("1.0", "end")
        widget.insert("1.0", json.dumps(EXAMPLES[name], indent=2))

    def _run(self, name):
        try:
            payload = json.loads(self.inputs[name].get("1.0", "end"))
            output_data = RUNNERS[name](payload)
            run_id = self.store.add(name, payload, output_data)
            output_data = {**output_data, "run_id": run_id}
        except (ValueError, KeyError, TypeError) as exc:
            messagebox.showerror("Evaluation error", str(exc))
            return
        output = self.outputs[name]
        output.configure(state="normal")
        output.delete("1.0", "end")
        output.insert("1.0", json.dumps(output_data, indent=2, ensure_ascii=False))
        output.configure(state="disabled")

def launch():
    root = tk.Tk()
    SignalBenchApp(root)
    root.mainloop()
