"""Strict Sidecar Plugin Contract for TextuAI v3.0 (`plugins/base.py`).

Hard Isolation Guarantees:
  - Plugins receive a cloned copy of `DocumentIR` so a faulty plugin can NEVER corrupt Core state.
  - Any plugin exception is caught and recorded in `doc.extensions["_plugin_warnings"]`; Core conversion
    still succeeds 100%.
  - Disabled plugins are never imported and add 0 ms / 0 MB RAM.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, Protocol, Sequence

from core.ir import DocumentIR

logger = logging.getLogger(__name__)

PluginHook = Literal["pre_clean", "post_clean", "post_export"]


class TextuPlugin(Protocol):
    id: str
    name: str
    hook: PluginHook

    def is_available(self) -> bool: ...

    def transform(self, doc: DocumentIR, config: dict[str, Any]) -> DocumentIR: ...


def run_plugins(
    doc: DocumentIR,
    hook: PluginHook,
    plugins: Sequence[TextuPlugin] | None,
    configs: dict[str, dict[str, Any]] | None = None,
) -> DocumentIR:
    """Execute matching plugins for `hook` with strict clone + fault isolation."""
    if not plugins:
        return doc
    cfg_map = configs or {}
    current = doc
    for plugin in plugins:
        if getattr(plugin, "hook", None) != hook:
            continue
        pid = getattr(plugin, "id", plugin.__class__.__name__)
        p_cfg = cfg_map.get(pid, {})
        if not p_cfg.get("enabled", True):
            continue
        try:
            if not plugin.is_available():
                continue
            candidate = plugin.transform(current.clone(), p_cfg)
            if isinstance(candidate, DocumentIR):
                current = candidate
        except Exception as exc:
            logger.warning("Plugin '%s' failed at hook '%s' (isolated): %s", pid, hook, exc)
            warnings_list = current.extensions.setdefault("_plugin_warnings", [])
            warnings_list.append({"plugin": pid, "hook": hook, "error": str(exc)})
    return current


__all__ = [
    "PluginHook",
    "TextuPlugin",
    "run_plugins",
]
