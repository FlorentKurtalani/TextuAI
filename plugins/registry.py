"""Independent Plugin Registry (`plugins/registry.py`) for TextuAI v3.0."""

from __future__ import annotations

from typing import Any

from plugins.anthropic_claude import DEFAULT_CLAUDE_MODEL, AnthropicClaudePlugin
from plugins.auto_cover import AutoCoverPlugin
from plugins.base import TextuPlugin
from plugins.google_gemini import DEFAULT_GEMINI_MODEL, GoogleGeminiPlugin
from plugins.kdp_validator import KdpValidatorPlugin
from plugins.mlx_ocr import MlxOcrPlugin
from plugins.ollama_ai import OllamaAiPlugin
from plugins.openai_gpt import DEFAULT_GPT_MODEL, OpenAIGptPlugin
from plugins.smart_rename import SmartRenamePlugin

INSTALLED_PLUGINS: tuple[TextuPlugin, ...] = (
    AutoCoverPlugin(),
    SmartRenamePlugin(),
    KdpValidatorPlugin(),
    MlxOcrPlugin(),
    OllamaAiPlugin(),
    OpenAIGptPlugin(),
    AnthropicClaudePlugin(),
    GoogleGeminiPlugin(),
)

MODULE_METADATA: dict[str, dict[str, Any]] = {
    "auto_cover": {
        "phase": 2,
        "category": "utility",
        "requires_api_key": False,
        "default_model": "",
        "desc_en": "Minimalist Swiss/Braun EPUB cover generator.",
        "desc_sq": "Gjenerues kopertinash minimaliste Swiss/Braun për EPUB.",
    },
    "smart_rename": {
        "phase": 2,
        "category": "utility",
        "requires_api_key": False,
        "default_model": "",
        "desc_en": "Kindle & custom filename formatting (`Author - Title`).",
        "desc_sq": "Riemërtim i zgjuar për Kindle (`Autori - Titulli`).",
    },
    "kdp_validator": {
        "phase": 2,
        "category": "utility",
        "requires_api_key": False,
        "default_model": "",
        "desc_en": "Post-export Amazon KDP EPUB3 structural validator.",
        "desc_sq": "Validues strukturor EPUB3 pas eksportit për Kindle.",
    },
    "mlx_ocr": {
        "phase": 3,
        "category": "local_ai",
        "requires_api_key": False,
        "default_model": "",
        "desc_en": "Isolated-subprocess Apple MLX VLM low-confidence OCR scanner.",
        "desc_sq": "Skanues OCR Apple MLX në subproces të izoluar për faqet e paqarta.",
    },
    "ollama_ai": {
        "phase": 3,
        "category": "local_ai",
        "requires_api_key": False,
        "default_model": "",
        "model_placeholder": "auto (gemma4:31b / qwen3)",
        "desc_en": "Local Ollama OCR & Albanian ë/ç proofreader (5% diff veto).",
        "desc_sq": "Korrigjim lokal me Ollama për OCR & ë/ç (veto 5% fjalë).",
    },
    "openai_gpt": {
        "phase": 3,
        "category": "cloud_ai",
        "requires_api_key": True,
        "default_model": DEFAULT_GPT_MODEL,
        "key_placeholder": "sk-...",
        "desc_en": "OpenAI GPT minimal-edit OCR & diacritic proofreader.",
        "desc_sq": "Korrigjim OCR & ë/ç me OpenAI GPT (me veto 5% fjalë).",
    },
    "anthropic_claude": {
        "phase": 3,
        "category": "cloud_ai",
        "requires_api_key": True,
        "default_model": DEFAULT_CLAUDE_MODEL,
        "key_placeholder": "sk-ant-...",
        "desc_en": "Anthropic Claude minimal-edit OCR & diacritic proofreader.",
        "desc_sq": "Korrigjim OCR & ë/ç me Anthropic Claude (me veto 5% fjalë).",
    },
    "google_gemini": {
        "phase": 3,
        "category": "cloud_ai",
        "requires_api_key": True,
        "default_model": DEFAULT_GEMINI_MODEL,
        "key_placeholder": "AIza...",
        "desc_en": "Google Gemini minimal-edit OCR & diacritic proofreader.",
        "desc_sq": "Korrigjim OCR & ë/ç me Google Gemini (me veto 5% fjalë).",
    },
}


def get_installed_plugins() -> list[TextuPlugin]:
    return list(INSTALLED_PLUGINS)


def get_module_catalog() -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for p in INSTALLED_PLUGINS:
        meta = MODULE_METADATA.get(p.id, {})
        catalog.append(
            {
                "id": p.id,
                "name": p.name,
                "hook": p.hook,
                "phase": meta.get("phase", 2),
                "category": meta.get("category", "utility"),
                "installed": True,
                "available": p.is_available(),
                "enabled": False,
                "requires_api_key": bool(meta.get("requires_api_key", False)),
                "default_model": meta.get("default_model", ""),
                "model_placeholder": meta.get("model_placeholder", meta.get("default_model", "")),
                "key_placeholder": meta.get("key_placeholder", "API key"),
                "desc_en": meta.get("desc_en", ""),
                "desc_sq": meta.get("desc_sq", ""),
            }
        )
    return catalog


__all__ = ["get_installed_plugins", "get_module_catalog"]
