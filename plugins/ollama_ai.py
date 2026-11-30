"""Phase 3 Plugin — Local Ollama AI Proofreader (`plugins/ollama_ai.py`).

Zero third-party dependencies. Excludes custom domain Modelfiles (`1564`, `screenplay`, `coder`, `embed`),
strictly enforces `think: false`, `num_ctx: 8192`, `temperature: 0.15`, 45s timeout, and 5% word-diff veto.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

from core.ir import DocumentIR, normalize_text
from plugins._ai_common import (
    DEFAULT_TIMEOUT_SECONDS,
    extract_json_object,
    http_post_json,
    proofread_document_with_caller,
)

EXCLUDED_MODEL_SUBSTRINGS = ("1564", "screenplay", "coder", "embed")
MODEL_PRIORITY = ("gemma4:31b", "qwen3.8:27b", "gemma4", "qwen3", "qwen2.5", "llama3")


def select_ollama_model(models: list[str]) -> str | None:
    eligible = [m for m in models if not any(sub in m.lower() for sub in EXCLUDED_MODEL_SUBSTRINGS)]
    if not eligible:
        return None
    for pref in MODEL_PRIORITY:
        for m in eligible:
            low = m.lower()
            if low == pref or low.startswith(f"{pref}:") or low.startswith(pref):
                return m
    return eligible[0]


def _detect_ollama_model(base_url: str) -> str | None:
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            names = [
                str(e.get("name") or e.get("model") or "").strip()
                for e in (data.get("models") or [])
                if isinstance(e, dict)
            ]
            return select_ollama_model([n for n in names if n])
    except Exception:
        return None


class OllamaAiPlugin:
    id = "ollama_ai"
    name = "Ollama AI (Local)"
    hook = "post_clean"

    def _base_url(self, config: dict[str, Any] | None = None) -> str:
        raw = (config or {}).get("base_url") or os.environ.get("TEXTUAI_OLLAMA_URL") or "http://127.0.0.1:11434"
        return str(raw).strip().rstrip("/")

    def is_available(self) -> bool:
        return _detect_ollama_model(self._base_url()) is not None

    def transform(self, doc: DocumentIR, config: dict[str, Any]) -> DocumentIR:
        base_url = self._base_url(config)
        model = str(config.get("model") or "").strip() or _detect_ollama_model(base_url)
        if not model:
            doc.extensions["ollama_ai"] = {"skipped": "ollama_unavailable"}
            return doc

        def _call(system: str, prompt: str) -> dict[str, Any] | None:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": normalize_text(system)},
                    {"role": "user", "content": normalize_text(prompt)},
                ],
                "stream": False,
                "think": False,
                "format": "json",
                "options": {"num_ctx": 8192, "temperature": 0.15},
            }
            resp = http_post_json(f"{base_url}/api/chat", payload, timeout=DEFAULT_TIMEOUT_SECONDS)
            if not resp:
                return None
            content = (resp.get("message") or {}).get("content", "")
            return extract_json_object(content) if isinstance(content, str) else None

        return proofread_document_with_caller(doc, plugin_id=self.id, model_name=model, call_json_fn=_call)


__all__ = ["OllamaAiPlugin", "select_ollama_model"]
