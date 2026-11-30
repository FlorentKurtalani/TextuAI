"""Phase 3 Plugin — Google Gemini OCR Proofreader (`plugins/google_gemini.py`).

Strictly opt-in (OFF by default). Pure stdlib `urllib.request`, API key from `config["api_key"]`
or `GEMINI_API_KEY` env var (never hardcoded or logged), guarded by the 5% word-diff veto.
"""

from __future__ import annotations

import os
import urllib.parse
from typing import Any

from core.ir import DocumentIR, normalize_text
from plugins._ai_common import (
    DEFAULT_TIMEOUT_SECONDS,
    extract_json_object,
    http_post_json,
    proofread_document_with_caller,
)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class GoogleGeminiPlugin:
    id = "google_gemini"
    name = "Google Gemini"
    hook = "post_clean"

    def is_available(self) -> bool:
        return True

    def transform(self, doc: DocumentIR, config: dict[str, Any]) -> DocumentIR:
        api_key = str(config.get("api_key") or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not api_key:
            doc.extensions[self.id] = {"skipped": "missing_api_key"}
            return doc

        model = str(config.get("model") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        safe_model = urllib.parse.quote(model, safe=".-_")
        url = f"{GEMINI_API_BASE}/{safe_model}:generateContent?key={urllib.parse.quote(api_key, safe='')}"

        def _call(system: str, prompt: str) -> dict[str, Any] | None:
            payload = {
                "system_instruction": {"parts": [{"text": normalize_text(system)}]},
                "contents": [{"role": "user", "parts": [{"text": normalize_text(prompt)}]}],
                "generationConfig": {
                    "temperature": 0.1,
                    "responseMimeType": "application/json",
                },
            }
            resp = http_post_json(url, payload, timeout=DEFAULT_TIMEOUT_SECONDS)
            if not resp:
                return None
            cands = resp.get("candidates") or []
            if not cands or not isinstance(cands[0], dict):
                return None
            parts = ((cands[0].get("content") or {}).get("parts")) or []
            text_parts = [str(p.get("text") or "") for p in parts if isinstance(p, dict)]
            return extract_json_object("\n".join(text_parts))

        return proofread_document_with_caller(doc, plugin_id=self.id, model_name=model, call_json_fn=_call)


__all__ = ["DEFAULT_GEMINI_MODEL", "GoogleGeminiPlugin"]
