"""Phase 3 Plugin — Anthropic Claude OCR Proofreader (`plugins/anthropic_claude.py`).

Strictly opt-in (OFF by default). Pure stdlib `urllib.request`, API key from `config["api_key"]`
or `ANTHROPIC_API_KEY` env var (never hardcoded or logged), guarded by the 5% word-diff veto.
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

DEFAULT_CLAUDE_MODEL = "claude-3-5-haiku-latest"
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"


class AnthropicClaudePlugin:
    id = "anthropic_claude"
    name = "Anthropic Claude"
    hook = "post_clean"

    def is_available(self) -> bool:
        return True

    def transform(self, doc: DocumentIR, config: dict[str, Any]) -> DocumentIR:
        api_key = str(config.get("api_key") or os.environ.get("ANTHROPIC_API_KEY") or "").strip()
        if not api_key:
            doc.extensions[self.id] = {"skipped": "missing_api_key"}
            return doc

        model = str(config.get("model") or DEFAULT_CLAUDE_MODEL).strip() or DEFAULT_CLAUDE_MODEL

        def _call(system: str, prompt: str) -> dict[str, Any] | None:
            payload = {
                "model": model,
                "max_tokens": 4096,
                "temperature": 0.1,
                "system": normalize_text(system),
                "messages": [{"role": "user", "content": normalize_text(prompt)}],
            }
            resp = http_post_json(
                ANTHROPIC_API_URL,
                payload,
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                timeout=DEFAULT_TIMEOUT_SECONDS,
            )
            if not resp:
                return None
            content_list = resp.get("content") or []
            text_parts = [
                str(part.get("text") or "")
                for part in content_list
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            return extract_json_object("\n".join(text_parts))

        return proofread_document_with_caller(doc, plugin_id=self.id, model_name=model, call_json_fn=_call)


__all__ = ["DEFAULT_CLAUDE_MODEL", "AnthropicClaudePlugin"]
