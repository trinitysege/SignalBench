"""Optional Ollama connector. No cloud API is used by this adapter."""
from __future__ import annotations
import json
import os
from urllib.error import URLError
from urllib.request import Request, urlopen


def chat(model: str, prompt: str, system: str | None = None, timeout: int = 90) -> dict:
    """Call a model already installed in a local Ollama service."""
    if not model.strip() or not prompt.strip():
        raise ValueError("model and prompt must not be empty")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = json.dumps({"model": model, "messages": messages, "stream": False}).encode("utf-8")
    request = Request(base_url + "/api/chat", data=payload,
                      headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except URLError as exc:
        raise RuntimeError(
            "Could not reach local Ollama. Start Ollama and confirm the model is installed."
        ) from exc
    except TimeoutError as exc:
        raise RuntimeError("The local model request timed out.") from exc
    content = result.get("message", {}).get("content", "")
    return {"model": result.get("model", model), "response": content,
            "done": result.get("done", True), "source": "local_ollama"}
