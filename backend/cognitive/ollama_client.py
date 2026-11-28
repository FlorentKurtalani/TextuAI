"""Local Ollama HTTP client for TextuAI v2.0.0 Cognitive Book Engine.

Zero extra dependencies (stdlib `urllib.request` only). Targets local Ollama
(`TEXTUAI_OLLAMA_URL`, default `http://127.0.0.1:11434`) with strict deterministic
settings (`temperature: 0.0`, `think: False`, `stream: False`) and graceful
degradation whenever Ollama is offline, unreachable, or returns malformed data.
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from backend.ir import normalize_text

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
STATUS_TIMEOUT_SECONDS = 0.8
STATUS_CACHE_TTL_SECONDS = 10.0

MODEL_PRIORITY: tuple[str, ...] = (
    "gemma4:31b",
    "qwen3.8:27b",
    "gemma4",
    "qwen3",
    "qwen2.5",
    "llama3",
)

# Domain-specific custom Modelfiles (screenplay, coding, embeddings) excluded from Book Comprehension & EditVeto.
EXCLUDED_MODEL_SUBSTRINGS: tuple[str, ...] = (
    "1564",
    "screenplay",
    "coder",
    "embed",
)

_STATUS_LOCK = threading.Lock()
_STATUS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def get_ollama_url(override_url: str | None = None) -> str:
    """Resolve the active local Ollama base URL dynamically from environment."""
    raw = override_url if override_url is not None else os.environ.get("TEXTUAI_OLLAMA_URL", DEFAULT_OLLAMA_URL)
    cleaned = (raw or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    return cleaned or DEFAULT_OLLAMA_URL


def is_excluded_model(model_name: str) -> bool:
    """Return True if a local Ollama model is domain-specific (1564/screenplay/coder/embed)."""
    low = (model_name or "").strip().lower()
    return any(sub in low for sub in EXCLUDED_MODEL_SUBSTRINGS)


def _select_preferred_model(models: list[str]) -> str | None:
    """Pick the highest-priority general instruction Ollama model, excluding custom domain models."""
    if not models:
        return None
    eligible = [m for m in models if not is_excluded_model(m)]
    if not eligible:
        return None
    lowered = [(m, m.lower()) for m in eligible]
    for prefix in MODEL_PRIORITY:
        # 1. Exact full tag or exact base-name match (e.g. `gemma4:31b`, `qwen3.8:27b`, `gemma4:latest`)
        for orig, low in lowered:
            if low == prefix or low.startswith(f"{prefix}:"):
                return orig
        # 2. Substring/prefix match (e.g. `gemma4-e4b`, `qwen3.8:14b`, `llama3.2:latest`)
        for orig, low in lowered:
            if low.startswith(prefix) or f"/{prefix}" in low:
                return orig
    return eligible[0]


def _extract_json_payload(raw_text: str) -> dict[str, Any] | list[Any] | None:
    """Parse JSON safely from an LLM response, stripping optional markdown fences."""
    text = normalize_text(raw_text).strip()
    if not text:
        return None

    m = _JSON_FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, (dict, list)):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: extract first balanced JSON object from surrounding prose if present.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def detect_ollama_status(
    force_refresh: bool = False,
    *,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Probe local Ollama `/api/tags` with a fast 0.8s timeout and 10s cache TTL.

    Returns ``{"available": bool, "model": str | None, "models": list[str]}``.
    """
    url = get_ollama_url(base_url)
    now = time.monotonic()

    if not force_refresh:
        with _STATUS_LOCK:
            cached = _STATUS_CACHE.get(url)
            if cached is not None and (now - cached[0]) < STATUS_CACHE_TTL_SECONDS:
                return {
                    "available": cached[1]["available"],
                    "model": cached[1]["model"],
                    "models": list(cached[1]["models"]),
                }

    result: dict[str, Any] = {"available": False, "model": None, "models": []}
    req = urllib.request.Request(f"{url}/api/tags", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=STATUS_TIMEOUT_SECONDS) as resp:
            if getattr(resp, "status", 200) == 200:
                body = resp.read().decode("utf-8", errors="replace")
                data = json.loads(body)
                raw_models = data.get("models", []) if isinstance(data, dict) else []
                names: list[str] = []
                for entry in raw_models:
                    if isinstance(entry, dict):
                        name = entry.get("name") or entry.get("model")
                        if isinstance(name, str) and name.strip():
                            names.append(normalize_text(name.strip()))
                    elif isinstance(entry, str) and entry.strip():
                        names.append(normalize_text(entry.strip()))
                result = {
                    "available": True,
                    "model": _select_preferred_model(names),
                    "models": names,
                }
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
        result = {"available": False, "model": None, "models": []}

    with _STATUS_LOCK:
        _STATUS_CACHE[url] = (
            now,
            {
                "available": result["available"],
                "model": result["model"],
                "models": list(result["models"]),
            },
        )
    return result


class OllamaClient:
    """Zero-dependency local Ollama HTTP client enforcing deterministic `temperature=0.0`."""

    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        self._base_url = base_url
        self._explicit_model = model
        self.last_timed_out: bool = False
        self.last_error: str = ""

    @property
    def base_url(self) -> str:
        return get_ollama_url(self._base_url)

    def status(self, force_refresh: bool = False) -> dict[str, Any]:
        return detect_ollama_status(force_refresh=force_refresh, base_url=self._base_url)

    def is_available(self, force_refresh: bool = False) -> bool:
        st = self.status(force_refresh=force_refresh)
        return bool(st.get("available") and (self._explicit_model or st.get("model")))

    def resolve_model(self, model: str | None = None) -> str | None:
        if model:
            return model
        if self._explicit_model:
            return self._explicit_model
        st = self.status()
        if not st.get("available"):
            return None
        return st.get("model")

    def _post_json(
        self,
        endpoint: str,
        payload: dict[str, Any],
        *,
        timeout: float = 45.0,
        max_retries: int = 1,
        wall_clock: bool = False,
    ) -> dict[str, Any] | None:
        url = f"{self.base_url}{endpoint}"
        raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.last_timed_out = False
        self.last_error = ""

        if wall_clock:
            # Socket timeouts can reset as data arrives. Closing this one-shot
            # HTTP connection at the deadline also cancels Ollama's generation.
            try:
                reply = subprocess.run(
                    [
                        "/usr/bin/curl", "--disable", "--silent", "--show-error", "--fail",
                        "--max-time", str(timeout), "--header", "Content-Type: application/json",
                        "--data-binary", "@-", url,
                    ],
                    input=raw_bytes,
                    capture_output=True,
                    timeout=timeout,
                )
                if reply.returncode == 0:
                    parsed = json.loads(reply.stdout)
                    return parsed if isinstance(parsed, dict) else None
                self.last_timed_out = reply.returncode == 28
                self.last_error = reply.stderr.decode("utf-8", errors="replace").strip()
            except subprocess.TimeoutExpired:
                self.last_timed_out = True
                self.last_error = f"timeout:{timeout:.2f}s"
            except (OSError, ValueError) as exc:
                self.last_error = str(exc)
            return None

        attempts = max(1, int(max_retries) + 1)
        for attempt in range(attempts):
            req = urllib.request.Request(
                url,
                data=raw_bytes,
                headers={"Content-Type": "application/json; charset=utf-8"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if getattr(resp, "status", 200) != 200:
                        self.last_error = f"HTTP {getattr(resp, 'status', 'err')}"
                        continue
                    raw_body = resp.read().decode("utf-8", errors="replace")
                    parsed = json.loads(raw_body)
                    if isinstance(parsed, dict):
                        self.last_timed_out = False
                        self.last_error = ""
                        return parsed
            except (TimeoutError, socket.timeout) as exc:
                self.last_timed_out = True
                self.last_error = f"timeout:{exc}"
                logger.warning("Ollama %s timed out after %.1fs (attempt %d/%d)", endpoint, timeout, attempt + 1, attempts)
            except urllib.error.URLError as exc:
                if isinstance(getattr(exc, "reason", None), (TimeoutError, socket.timeout)) or "timed out" in str(exc).lower():
                    self.last_timed_out = True
                self.last_error = str(exc)
                logger.debug("Ollama request to %s failed gracefully (attempt %d/%d): %s", endpoint, attempt + 1, attempts, exc)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                self.last_error = str(exc)
                logger.debug("Ollama request to %s failed gracefully: %s", endpoint, exc)
        return None

    def chat_json(
        self,
        prompt: str,
        system: str = "",
        model: str | None = None,
        timeout: float = 45.0,
        *,
        temperature: float = 0.0,
        num_ctx: int = 8192,
        max_retries: int = 1,
        num_predict: int | None = None,
        wall_clock: bool = False,
        keep_alive: int | None = None,
    ) -> dict[str, Any] | list[Any] | None:
        """Send a JSON-mode chat request to Ollama with strict `think: False`, `num_ctx`, and timeout.

        Never hangs: enforces per-call timeout with at most `max_retries` retries and falls back
        cleanly to `None` (setting `self.last_timed_out = True` on timeout).
        """
        target_model = self.resolve_model(model)
        if not target_model:
            return None

        messages: list[dict[str, str]] = []
        if system.strip():
            messages.append({"role": "system", "content": normalize_text(system)})
        messages.append({"role": "user", "content": normalize_text(prompt)})

        options: dict[str, Any] = {
            "num_ctx": int(num_ctx),
            "temperature": float(temperature),
        }
        if num_predict is not None:
            options["num_predict"] = num_predict

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "think": False,
            "format": "json",
            "options": options,
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if wall_clock:
            data = self._post_json("/api/chat", payload, timeout=timeout, max_retries=0, wall_clock=True)
        else:
            data = self._post_json("/api/chat", payload, timeout=timeout, max_retries=max_retries)
        if data:
            msg = data.get("message")
            content = msg.get("content", "") if isinstance(msg, dict) else ""
            if isinstance(content, str) and content.strip():
                parsed = _extract_json_payload(content)
                if parsed is not None:
                    return parsed

        # Do not burn a second full timeout window if /api/chat already timed out.
        if wall_clock or self.last_timed_out:
            return None

        # Fallback to /api/generate with strict format="json" for Ollama builds where /api/chat omits content.
        gen_payload: dict[str, Any] = {
            "model": target_model,
            "prompt": normalize_text(prompt),
            "stream": False,
            "think": False,
            "format": "json",
            "options": options,
        }
        if system.strip():
            gen_payload["system"] = normalize_text(system)
        gen_data = self._post_json("/api/generate", gen_payload, timeout=timeout, max_retries=0)
        if not gen_data:
            return None
        resp_text = gen_data.get("response")
        if not isinstance(resp_text, str) or not resp_text.strip():
            return None
        return _extract_json_payload(resp_text)

    def generate_text(
        self,
        prompt: str,
        system: str = "",
        model: str | None = None,
        timeout: float = 45.0,
        *,
        temperature: float = 0.0,
        num_ctx: int = 8192,
        max_retries: int = 1,
    ) -> str | None:
        """Send a text generation request to Ollama with strict `think: False`, `num_ctx`, and timeout."""
        target_model = self.resolve_model(model)
        if not target_model:
            return None

        payload: dict[str, Any] = {
            "model": target_model,
            "prompt": normalize_text(prompt),
            "stream": False,
            "think": False,
            "options": {
                "num_ctx": int(num_ctx),
                "temperature": float(temperature),
            },
        }
        if system.strip():
            payload["system"] = normalize_text(system)

        data = self._post_json("/api/generate", payload, timeout=timeout, max_retries=max_retries)
        if not data:
            return None

        resp_text = data.get("response")
        if not isinstance(resp_text, str):
            return None
        cleaned = normalize_text(resp_text).strip()
        return cleaned if cleaned else None


__all__ = [
    "DEFAULT_OLLAMA_URL",
    "MODEL_PRIORITY",
    "OllamaClient",
    "detect_ollama_status",
    "get_ollama_url",
]
