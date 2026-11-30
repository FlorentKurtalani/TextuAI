"""TextuAI v3.0 Independent Sidecar Plugins package."""

from __future__ import annotations

from plugins.anthropic_claude import AnthropicClaudePlugin
from plugins.auto_cover import AutoCoverPlugin
from plugins.base import PluginHook, TextuPlugin, run_plugins
from plugins.google_gemini import GoogleGeminiPlugin
from plugins.kdp_validator import KdpValidatorPlugin
from plugins.mlx_ocr import MlxOcrPlugin
from plugins.ollama_ai import OllamaAiPlugin
from plugins.openai_gpt import OpenAIGptPlugin
from plugins.registry import get_installed_plugins, get_module_catalog
from plugins.smart_rename import SmartRenamePlugin

__all__ = [
    "AnthropicClaudePlugin",
    "AutoCoverPlugin",
    "GoogleGeminiPlugin",
    "KdpValidatorPlugin",
    "MlxOcrPlugin",
    "OllamaAiPlugin",
    "OpenAIGptPlugin",
    "PluginHook",
    "SmartRenamePlugin",
    "TextuPlugin",
    "get_installed_plugins",
    "get_module_catalog",
    "run_plugins",
]
