"""Deterministic per-book disk checkpoints and macOS unified-RAM telemetry for the 5-stage cascade."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.ir import normalize_text

REPO_ROOT = Path(__file__).resolve().parents[2]

STAGE1_VISION_FILE = "stage1_vision.json"
STAGE1_DRAFT_FILE = "stage1_draft.txt"
STAGE2_MLX_FILE = "stage2_deep_mlx.json"
STAGE3_DNA_FILE = "stage3_book_dna.json"
STAGE4_FUSED_FILE = "stage4_fused.md"
MANIFEST_FILE = "manifest.json"


def get_work_root() -> Path:
    """Resolve the persistent local working directory for 5-stage checkpoints (`work/<book_hash>/`).

    Never hardcodes absolute user home paths: checks `TEXTUAI_WORK_DIR` first, then
    `<repo_root>/work` when running from a writable repo checkout, and falls back to
    `~/Library/Application Support/TextuAI/work` inside read-only `.app` bundles.
    """
    env_dir = os.environ.get("TEXTUAI_WORK_DIR")
    if env_dir:
        root = Path(env_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    repo_work = (REPO_ROOT / "work").resolve()
    try:
        repo_work.mkdir(parents=True, exist_ok=True)
        # Verify writability (packaged .app bundles under /Applications may be read-only).
        probe = repo_work / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return repo_work
    except OSError:
        fallback = (Path.home() / "Library" / "Application Support" / "TextuAI" / "work").resolve()
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def compute_book_hash(
    file_bytes: bytes,
    *,
    page_range: str = "",
    max_pages: int = 0,
) -> str:
    """Compute a deterministic 16-char SHA-256 hash identifying a book + page selection."""
    h = hashlib.sha256()
    h.update(file_bytes)
    scope = f"|range={page_range.strip()}|max={int(max_pages or 0)}".encode("utf-8")
    h.update(scope)
    return h.hexdigest()[:16]


def get_free_ram_mb() -> float:
    """Return available/reclaimable unified RAM in MB on macOS via `vm_stat` (0.0 if unavailable)."""
    try:
        proc = subprocess.run(
            ["/usr/bin/vm_stat"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return 0.0
        out = proc.stdout
        m_ps = re.search(r"page size of\s+(\d+)\s+bytes", out)
        page_size = int(m_ps.group(1)) if m_ps else 16384

        def _pages(label: str) -> int:
            m = re.search(rf"^{re.escape(label)}:\s+(\d+)\.", out, re.MULTILINE)
            return int(m.group(1)) if m else 0

        avail_pages = (
            _pages("Pages free")
            + _pages("Pages inactive")
            + _pages("Pages speculative")
            + _pages("Pages purgeable")
        )
        return round((avail_pages * page_size) / (1024.0 * 1024.0), 1)
    except Exception:
        return 0.0


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(normalize_text(content))
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, data: Any) -> None:
    serialized = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    _atomic_write_text(path, serialized)


class CheckpointManager:
    """Manages atomic per-stage disk checkpoints inside `work/<book_hash>/`."""

    def __init__(self, book_hash: str, work_root: Path | None = None) -> None:
        self.book_hash = re.sub(r"[^a-fA-F0-9_-]", "", book_hash)[:32] or "book"
        self.work_root = (work_root or get_work_root()).resolve()
        self.work_dir = self.work_root / self.book_hash
        self.work_dir.mkdir(parents=True, exist_ok=True)

    @property
    def stage1_vision_path(self) -> Path:
        return self.work_dir / STAGE1_VISION_FILE

    @property
    def stage1_draft_path(self) -> Path:
        return self.work_dir / STAGE1_DRAFT_FILE

    @property
    def stage2_mlx_path(self) -> Path:
        return self.work_dir / STAGE2_MLX_FILE

    @property
    def stage3_dna_path(self) -> Path:
        return self.work_dir / STAGE3_DNA_FILE

    @property
    def stage4_fused_path(self) -> Path:
        return self.work_dir / STAGE4_FUSED_FILE

    @property
    def manifest_path(self) -> Path:
        return self.work_dir / MANIFEST_FILE

    def save_json(self, path: Path, payload: dict[str, Any]) -> None:
        _atomic_write_json(path, payload)

    def save_text(self, path: Path, content: str) -> None:
        _atomic_write_text(path, content)

    def load_json(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def load_text(self, path: Path) -> str | None:
        if not path.is_file():
            return None
        try:
            return normalize_text(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def update_manifest(self, **patch: Any) -> dict[str, Any]:
        cur = self.load_json(self.manifest_path) or {"book_hash": self.book_hash}
        cur.update(patch)
        cur["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.save_json(self.manifest_path, cur)
        return cur

    def highest_completed_stage(self) -> int:
        """Return the highest contiguous completed stage (`0..4`) verified on disk."""
        if not (self.load_json(self.stage1_vision_path) and self.stage1_draft_path.is_file()):
            return 0
        if not self.load_json(self.stage2_mlx_path):
            return 1
        if not self.load_json(self.stage3_dna_path):
            return 2
        if not (self.stage4_fused_path.is_file() and (self.load_text(self.stage4_fused_path) or "").strip()):
            return 3
        return 4

    def status_summary(self) -> dict[str, Any]:
        highest = self.highest_completed_stage()
        manifest = self.load_json(self.manifest_path) or {}
        return {
            "book_hash": self.book_hash,
            "work_dir": str(self.work_dir),
            "exists": highest > 0,
            "highest_stage": highest,
            "next_stage": min(5, highest + 1),
            "filename": manifest.get("filename", ""),
            "updated_at": manifest.get("updated_at", ""),
            "draft_available": self.stage1_draft_path.is_file(),
        }


__all__ = [
    "CheckpointManager",
    "MANIFEST_FILE",
    "STAGE1_DRAFT_FILE",
    "STAGE1_VISION_FILE",
    "STAGE2_MLX_FILE",
    "STAGE3_DNA_FILE",
    "STAGE4_FUSED_FILE",
    "compute_book_hash",
    "get_free_ram_mb",
    "get_work_root",
]
