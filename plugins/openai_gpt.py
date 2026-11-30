"""Phase 3 Plugin — OpenAI GPT OCR Proofreader (`plugins/openai_gpt.py`).

Strictly opt-in (OFF by default). Pure stdlib `urllib.request`, API key from `config["api_key"]`
or `OPENAI_API_KEY` env var (never hardcoded or logged), guarded by the 5% word-diff veto.
"""

from __future__ import annotations

import os
from typing import Any

from core.ir import DocumentIR, normalize_text
from plugins._ai_common import (
    DEFAULT_TIMEOUT_SECONDS,
    extract_json_object,
    http_post_json,
    proofread_document_with_caller,
)

DEFAULT_GPT_MODEL = "gpt-4o-mini"
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"


class OpenAIGptPlugin:
    id = "openai_gpt"
    name = "OpenAI GPT"
    hook = "post_clean"

    def is_available(self) -> bool:
        return True  # Key can be provided per-request from the Modules drawer or OPENAI_API_KEY

    def transform(self, doc: DocumentIR, config: dict[str, Any]) -> DocumentIR:
        api_key = str(config.get("api_key") or os.environ.get("OPENAI_API_KEY") or "").strip()
        if not api_key:
            doc.extensions[self.id] = {"skipped": "missing_api_key"}
            return doc

        model = str(config.get("model") or DEFAULT_GPT_MODEL).strip() or DEFAULT_GPT_MODEL

        def _call(system: str, prompt: str) -> dict[str, Any] | None:
            payload = {
                "model": model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": normalize_text(system)},
                    {"role": "user", "content": normalize_text(prompt)},
                ],
            }
            resp = http_post_json(
                OPENAI_API_URL,
                payload,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=DEFAULT_TIMEOUT_SECONDS,
            )
            if not resp:
                return None
            choices = resp.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                return None
            content = (choices[0].get("message") or {}).get("content", "")
            return extract_json_object(content) if isinstance(content, str) else None

        return proofread_document_with_caller(doc, plugin_id=self.id, model_name=model, call_json_fn=_call)


__all__ = ["DEFAULT_GPT_MODEL", "OpenAIGptPlugin"]
