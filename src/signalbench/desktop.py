"""Tkinter desktop workbench with measurement, benchmarks and adjudication."""
import csv
import json
import tkinter as tk
from collections import defaultdict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import benchmark, core, dataset, measurement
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
        root.geometry("1120x780")
        root.minsize(900, 620)
        head = ttk.Frame(root, padding=14)
        head.pack(fill="x")
        ttk.Label(head, text="SignalBench", font=("Segoe UI", 20, "bold")).pack(anchor="w")
        ttk.Label(head, text="AI data quality • agreement • adjudication • reproducible evaluation").pack(anchor="w")
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=8)
        self.inputs, self.outputs = {}, {}
        for name in RUNNERS:
            self._add_tab(name)
        self._add_agreement_tab()
        self._add_benchmark_tab()
        self._add_adjudication_tab()
        self._add_history_tab()

    def _text_pair(self, parent, default):
        ttk.Label(parent, text="Input JSON", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        source = tk.Text(parent, height=12, wrap="word", font=("Consolas", 10))
        source.pack(fill="x", pady=5)
        source.insert("1.0", json.dumps(default, indent=2))
        ttk.Label(parent, text="Result", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8, 0))
        result = tk.Text(parent, height=14, wrap="word", font=("Consolas", 10), state="disabled")
        result.pack(fill="both", expand=True, pady=5)
        return source, result

    def _add_tab(self, name):
        frame = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(frame, text=name)
        source, result = self._text_pair(frame, EXAMPLES[name])
        bar = ttk.Frame(frame)
        bar.pack(fill="x", pady=4)
        ttk.Button(bar, text="Run evaluation", command=lambda n=name: self._run(n)).pack(side="left")
        ttk.Button(bar, text="Load example", command=lambda n=name: self._load(n)).pack(side="left", padx=8)
        self.inputs[name], self.outputs[name] = source, result

    def _set_output(self, widget, data):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", json.dumps(data, indent=2, ensure_ascii=False, default=str))
        widget.configure(state="disabled")

    def _add_agreement_tab(self):
        frame = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(frame, text="Agreement & QA")
        sample = {"rater_a": ["billing", "account", "technical", "billing"],
                  "rater_b": ["billing", "account", "billing", "billing"]}
        self.agreement_input, self.agreement_output = self._text_pair(frame, sample)
        bar = ttk.Frame(frame)
        bar.pack(fill="x")
        ttk.Button(bar, text="Evaluate agreement", command=self._run_agreement).pack(side="left")
        ttk.Button(bar, text="Load JSON/CSV", command=self._load_agreement_file).pack(side="left", padx=8)
        ttk.Button(bar, text="Export report", command=lambda: self._export(self.agreement_output)).pack(side="left")

    def _agreement_csv(self, path):
        grouped = defaultdict(dict)
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            required = {"item_id", "annotator", "label"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError("agreement CSV needs item_id, annotator and label columns")
            for row in reader:
                item, annotator, label = row["item_id"].strip(), row["annotator"].strip(), row["label"].strip()
                if not item or not annotator or not label:
                    raise ValueError("CSV item_id, annotator and label values cannot be empty")
                if annotator in grouped[item]:
                    raise ValueError(f"duplicate rating for item {item} and annotator {annotator}")
                grouped[item][annotator] = label
        if not grouped:
            raise ValueError("CSV contains no ratings")
        names = sorted({name for values in grouped.values() for name in values})
        if any(set(values) != set(names) for values in grouped.values()):
            raise ValueError("every item must have one rating from every annotator")
        rows = [[grouped[item][name] for name in names] for item in sorted(grouped)]
        if len(names) == 2:
            return {"rater_a": [row[0] for row in rows], "rater_b": [row[1] for row in rows]}
        return {"ratings": rows}

    def _load_agreement_file(self):
        path = filedialog.askopenfilename(filetypes=[("JSON or CSV", "*.json *.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            if path.lower().endswith(".csv"):
                payload = self._agreement_csv(path)
            else:
                with open(path, encoding="utf-8") as handle:
                    payload = json.load(handle)
            self.agreement_input.delete("1.0", "end")
            self.agreement_input.insert("1.0", json.dumps(payload, indent=2))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            messagebox.showerror("Load error", str(exc))

    def _run_agreement(self):
        try:
            payload = json.loads(self.agreement_input.get("1.0", "end"))
            if "rater_a" in payload:
                result = measurement.cohens_kappa(payload["rater_a"], payload["rater_b"],
                                                    payload.get("weights"), payload.get("categories"))
            elif "ratings" in payload:
                result = measurement.fleiss_kappa(payload["ratings"])
            elif "y_true" in payload and "y_pred" in payload:
                result = measurement.classification_report(payload["y_true"], payload["y_pred"])
                result["macro_f1_bootstrap_95_ci"] = measurement.bootstrap_macro_f1_interval(
                    payload["y_true"], payload["y_pred"], payload.get("iterations", 500),
                    seed=payload.get("seed", 42))
            else:
                raise ValueError("provide rater_a/rater_b, ratings, or y_true/y_pred")
            run_id = self.store.add("agreement_quality", {"input_type": "agreement_or_classification"}, result)
            self._set_output(self.agreement_output, {**result, "run_id": run_id})
            self._refresh_history()
        except (ValueError, KeyError, TypeError) as exc:
            messagebox.showerror("Agreement error", str(exc))

    def _add_benchmark_tab(self):
        frame = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(frame, text="Benchmark & Experiments")
        sample_path = Path(__file__).resolve().parents[2] / "examples" / "datasets" / "ml_text_benchmark.json"
        try:
            with open(sample_path, encoding="utf-8") as handle:
                sample = json.load(handle)
        except OSError:
            sample = {
                "dataset_name": "sample-support-intents", "dataset_version": "1.0.0",
                "train_records": [
                    {"text": "invoice payment refund", "label": "billing", "group_id": "train-1"},
                    {"text": "password reset login", "label": "account", "group_id": "train-2"},
                    {"text": "application error crash", "label": "technical", "group_id": "train-3"}
                ],
                "test_records": [
                    {"text": "refund this invoice", "label": "billing", "group_id": "test-1"},
                    {"text": "reset my account password", "label": "account", "group_id": "test-2"},
                    {"text": "software bug error", "label": "technical", "group_id": "test-3"}
                ],
                "config": {"bootstrap_iterations": 100}
            }
        self.benchmark_input, self.benchmark_output = self._text_pair(frame, sample)
        bar = ttk.Frame(frame)
        bar.pack(fill="x")
        ttk.Button(bar, text="Run benchmark", command=self._run_benchmark).pack(side="left")
        ttk.Button(bar, text="Load JSON/CSV", command=self._load_benchmark_file).pack(side="left", padx=8)
        ttk.Button(bar, text="Export report", command=lambda: self._export(self.benchmark_output)).pack(side="left")

    def _load_benchmark_file(self):
        path = filedialog.askopenfilename(filetypes=[("JSON or CSV", "*.json *.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            if path.lower().endswith(".csv"):
                with open(path, newline="", encoding="utf-8-sig") as handle:
                    records = list(csv.DictReader(handle))
                if not records or not {"text", "label", "group_id"}.issubset(records[0]):
                    raise ValueError("benchmark CSV requires text, label and group_id columns")
                split = dataset.group_aware_split(records, test_fraction=0.2, seed=42)
                payload = {"dataset_name": Path(path).stem[:80], "dataset_version": "1.0.0",
                           "train_records": split["train_records"], "test_records": split["test_records"],
                           "config": {"split_method": "group_aware", "seed": 42},
                           "split_diagnostics": split["diagnostics"]}
            else:
                with open(path, encoding="utf-8") as handle:
                    payload = json.load(handle)
            self.benchmark_input.delete("1.0", "end")
            self.benchmark_input.insert("1.0", json.dumps(payload, indent=2))
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            messagebox.showerror("Load error", str(exc))

    def _run_benchmark(self):
        try:
            payload = json.loads(self.benchmark_input.get("1.0", "end"))
            result = benchmark.run_text_classifier_benchmark(
                payload["dataset_name"], payload["dataset_version"],
                payload["train_records"], payload["test_records"], payload.get("config"))
            self.store.save_experiment(result, {"train": payload["train_records"],
                                                 "test": payload["test_records"]})
            run_id = self.store.add("classification_benchmark",
                {"dataset_name": payload["dataset_name"], "dataset_version": payload["dataset_version"]},
                {"experiment_id": result["experiment_id"], "metrics": result["metrics"]})
            self._set_output(self.benchmark_output, {**result, "run_id": run_id})
            self._refresh_history()
        except (ValueError, KeyError, TypeError) as exc:
            messagebox.showerror("Benchmark error", str(exc))

    def _add_adjudication_tab(self):
        frame = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(frame, text="Human Adjudication")
        form = ttk.LabelFrame(frame, text="Record an annotation", padding=8)
        form.pack(fill="x")
        self.review_fields = {}
        for row, (label, key) in enumerate((("Item ID", "item_id"), ("Annotator", "annotator"),
                                             ("Label", "label"), ("Rationale", "rationale"))):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=3)
            entry = ttk.Entry(form, width=72)
            entry.grid(row=row, column=1, sticky="ew", padx=4, pady=3)
            self.review_fields[key] = entry
        form.columnconfigure(1, weight=1)
        ttk.Button(form, text="Save annotation", command=self._save_annotation).grid(
            row=4, column=1, sticky="w", pady=6)
        adjudication = ttk.LabelFrame(frame, text="Adjudicate disagreement", padding=8)
        adjudication.pack(fill="x", pady=8)
        self.adjudication_fields = {}
        for row, (label, key) in enumerate((("Item ID", "item_id"), ("Final label", "final_label"),
                                             ("Adjudicator", "adjudicator"), ("Rationale", "rationale"))):
            ttk.Label(adjudication, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=3)
            entry = ttk.Entry(adjudication, width=72)
            entry.grid(row=row, column=1, sticky="ew", padx=4, pady=3)
            self.adjudication_fields[key] = entry
        ttk.Button(adjudication, text="Save final decision", command=self._save_adjudication).grid(
            row=4, column=1, sticky="w", pady=6)
        ttk.Label(frame, text="Open disagreement queue", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Button(frame, text="Refresh queue", command=self._refresh_reviews).pack(anchor="w", pady=4)
        self.review_queue = tk.Text(frame, height=12, wrap="word", font=("Consolas", 10), state="disabled")
        self.review_queue.pack(fill="both", expand=True)
        self._refresh_reviews()

    def _save_annotation(self):
        values = {key: entry.get().strip() for key, entry in self.review_fields.items()}
        try:
            annotation_id = self.store.record_annotation(
                values["item_id"], values["annotator"], values["label"], values["rationale"])
            messagebox.showinfo("Saved", f"Annotation #{annotation_id} saved.")
            self._refresh_reviews()
        except ValueError as exc:
            messagebox.showerror("Annotation error", str(exc))

    def _save_adjudication(self):
        values = {key: entry.get().strip() for key, entry in self.adjudication_fields.items()}
        try:
            adjudication_id = self.store.adjudicate(
                values["item_id"], values["final_label"], values["adjudicator"], values["rationale"])
            messagebox.showinfo("Saved", f"Final decision #{adjudication_id} saved.")
            self._refresh_reviews()
        except ValueError as exc:
            messagebox.showerror("Adjudication error", str(exc))

    def _refresh_reviews(self):
        try:
            items = self.store.list_review_items()
            text = "\n\n".join(
                f"Item: {row['item_id']} | status: {row['status']} | votes: {json.dumps(row['votes'])}\n"
                f"Majority: {row['majority_label'] or 'TIE — manual decision required'}\n"
                + "\n".join(f"  {a['annotator']}: {a['label']} — {a['rationale']}" for a in row["annotations"])
                for row in items)
            self.review_queue.configure(state="normal")
            self.review_queue.delete("1.0", "end")
            self.review_queue.insert("1.0", text or "No unresolved disagreement items.")
            self.review_queue.configure(state="disabled")
        except Exception as exc:
            messagebox.showerror("Review queue error", str(exc))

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
            run_id = self.store.add(name, {"task": name}, output_data)
            self._set_output(self.outputs[name], {**output_data, "run_id": run_id})
            self._refresh_history()
        except (ValueError, KeyError, TypeError) as exc:
            messagebox.showerror("Evaluation error", str(exc))

    def _export(self, widget):
        path = filedialog.asksaveasfilename(defaultextension=".json",
            filetypes=[("JSON report", "*.json"), ("Text report", "*.txt")])
        if not path:
            return
        try:
            content = widget.get("1.0", "end").strip()
            if not content:
                raise ValueError("There is no report to export yet")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(content + "\n")
            messagebox.showinfo("Export complete", f"Report saved to {path}")
        except OSError as exc:
            messagebox.showerror("Export error", str(exc))


def launch():
    root = tk.Tk()
    SignalBenchApp(root)
    root.mainloop()
