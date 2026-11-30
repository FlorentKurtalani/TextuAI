"""Independent Plugin Registry (`plugins/registry.py`) for TextuAI v3.0."""

from __future__ import annotations

from typing import Any

from plugins.auto_cover import AutoCoverPlugin
from plugins.base import TextuPlugin
from plugins.kdp_validator import KdpValidatorPlugin
from plugins.smart_rename import SmartRenamePlugin

INSTALLED_PLUGINS: tuple[TextuPlugin, ...] = (
    AutoCoverPlugin(),
    SmartRenamePlugin(),
    KdpValidatorPlugin(),
)

MODULE_METADATA: dict[str, dict[str, Any]] = {
    "auto_cover": {
        "phase": 2,
        "desc_en": "Minimalist Swiss/Braun EPUB cover generator.",
        "desc_sq": "Gjenerues kopertinash minimaliste Swiss/Braun për EPUB.",
    },
    "smart_rename": {
        "phase": 2,
        "desc_en": "Kindle & custom filename formatting (`Author - Title`).",
        "desc_sq": "Riemërtim i zgjuar për Kindle (`Autori - Titulli`).",
    },
    "kdp_validator": {
        "phase": 2,
        "desc_en": "Post-export Amazon KDP EPUB3 structural validator.",
        "desc_sq": "Validues strukturor EPUB3 pas eksportit për Kindle.",
    },
}

PLANNED_PHASE3_MODULES: list[dict[str, Any]] = [
    {
        "id": "mlx_ocr",
        "name": "Deep MLX OCR",
        "phase": 3,
        "installed": False,
        "enabled": False,
        "desc_en": "Isolated-subprocess Apple MLX VLM OCR.",
        "desc_sq": "OCR i thellë Apple MLX në subproces të izoluar.",
    },
    {
        "id": "ollama_ai",
        "name": "Local Ollama AI",
        "phase": 3,
        "installed": False,
        "enabled": False,
        "desc_en": "Opt-in Book DNA & EditVeto proofreader.",
        "desc_sq": "Book DNA & korrigjim EditVeto sipas kërkesës.",
    },
]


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
                "installed": True,
                "available": p.is_available(),
                "enabled": False,
                "desc_en": meta.get("desc_en", ""),
                "desc_sq": meta.get("desc_sq", ""),
            }
        )
    catalog.extend(PLANNED_PHASE3_MODULES)
    return catalog


__all__ = ["get_installed_plugins", "get_module_catalog"]
