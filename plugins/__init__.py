"""TextuAI v3.0 Independent Sidecar Plugins package."""

from __future__ import annotations

from plugins.auto_cover import AutoCoverPlugin
from plugins.base import PluginHook, TextuPlugin, run_plugins
from plugins.kdp_validator import KdpValidatorPlugin
from plugins.registry import get_installed_plugins, get_module_catalog
from plugins.smart_rename import SmartRenamePlugin

__all__ = [
    "AutoCoverPlugin",
    "KdpValidatorPlugin",
    "PluginHook",
    "SmartRenamePlugin",
    "TextuPlugin",
    "get_installed_plugins",
    "get_module_catalog",
    "run_plugins",
]
