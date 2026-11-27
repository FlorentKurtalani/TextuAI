"""Thread-safe persistent local preferences (`prefs.json`) for TextuAI.

Uses atomic temp-file + `os.replace` writes so preferences are never corrupted
and strictly normalizes string values to UTF-8 NFC (preserving Albanian ë/ç/Ë/Ç).
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from backend.ir import normalize_text

DEFAULT_PREFS: dict[str, Any] = {
    "quick_guide_dismissed": False,
}

_PREFS_LOCK = threading.Lock()


def get_prefs_path() -> Path:
    """Resolve the persistent local preferences JSON path without hardcoding user home."""
    env_path = os.environ.get("TEXTUAI_PREFS_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return (Path.home() / "Library" / "Application Support" / "TextuAI" / "prefs.json").resolve()


def _normalize_value(value: Any) -> Any:
    if isinstance(value, str):
        return normalize_text(value)
    if isinstance(value, dict):
        return {normalize_text(str(k)): _normalize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_value(item) for item in value]
    return value


def _load_unlocked() -> dict[str, Any]:
    path = get_prefs_path()
    prefs: dict[str, Any] = dict(DEFAULT_PREFS)
    if not path.is_file():
        return prefs
    try:
        raw = path.read_text(encoding="utf-8")
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            for key, value in parsed.items():
                prefs[normalize_text(str(key))] = _normalize_value(value)
    except Exception:
        # Gracefully fall back to defaults on unreadable or malformed JSON.
        return dict(DEFAULT_PREFS)
    return prefs


def _save_unlocked(data: dict[str, Any]) -> dict[str, Any]:
    path = get_prefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    merged: dict[str, Any] = dict(DEFAULT_PREFS)
    if isinstance(data, dict):
        for key, value in data.items():
            merged[normalize_text(str(key))] = _normalize_value(value)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=".prefs_",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(merged, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return dict(merged)


def load_prefs() -> dict[str, Any]:
    """Load persistent preferences from disk, falling back to defaults if missing/corrupt."""
    with _PREFS_LOCK:
        return _load_unlocked()


def save_prefs(data: dict[str, Any]) -> dict[str, Any]:
    """Atomically persist the full preferences dictionary to disk."""
    with _PREFS_LOCK:
        return _save_unlocked(data)


def update_prefs(patch: dict[str, Any]) -> dict[str, Any]:
    """Atomically merge ``patch`` into existing preferences and persist to disk."""
    with _PREFS_LOCK:
        current = _load_unlocked()
        if isinstance(patch, dict):
            for key, value in patch.items():
                if value is not None:
                    current[normalize_text(str(key))] = _normalize_value(value)
        return _save_unlocked(current)
