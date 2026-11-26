"""Thread-safe in-memory job registry and output path management for TextuAI."""

from __future__ import annotations

import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def get_output_dir() -> Path:
    """Resolve the persistent local output folder for converted files."""
    env_dir = os.environ.get("TEXTUAI_OUTPUT_DIR")
    if env_dir:
        out = Path(env_dir).expanduser().resolve()
    else:
        out = (Path.home() / "Library" / "Application Support" / "TextuAI" / "Outputs").resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def sanitize_stem(filename: str) -> str:
    """Preserve Unicode letters (including ë, ç, Ë, Ç) while stripping filesystem hazards."""
    stem = Path(filename).stem.strip() or "document"
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", stem)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._")
    return cleaned[:120] or "document"


def allocate_output_path(source_filename: str, output_format: str, output_dir: Path | None = None) -> Path:
    """Allocate a clean non-colliding output file path."""
    target_dir = output_dir or get_output_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = sanitize_stem(source_filename)
    ext = output_format.lower().lstrip(".")
    candidate = target_dir / f"{stem}.{ext}"
    if not candidate.exists():
        return candidate
    for idx in range(2, 1000):
        numbered = target_dir / f"{stem} ({idx}).{ext}"
        if not numbered.exists():
            return numbered
    return target_dir / f"{stem}_{uuid.uuid4().hex[:6]}.{ext}"


@dataclass
class JobRecord:
    job_id: str
    filename: str
    output_filename: str
    output_path: Path
    output_format: str
    before_text: str
    after_text: str
    stats: dict[str, Any]
    metadata: dict[str, Any]
    duration_ms: int
    detected_author: str = ""
    detected_title: str = ""
    smart_filename: str = ""
    cover_preview_data_url: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_response(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "filename": self.filename,
            "output_filename": self.output_filename,
            "output_path": str(self.output_path),
            "output_format": self.output_format,
            "before_text": self.before_text,
            "after_text": self.after_text,
            "stats": self.stats,
            "metadata": self.metadata,
            "duration_ms": self.duration_ms,
            "detected_author": self.detected_author,
            "detected_title": self.detected_title,
            "smart_filename": self.smart_filename,
            "cover_preview_data_url": self.cover_preview_data_url,
            "created_at": self.created_at,
        }


class JobStore:
    """Thread-safe bounded store of recent conversion jobs."""

    def __init__(self, max_jobs: int = 1000) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._allowed_paths: set[Path] = set()
        self._max_jobs = max_jobs

    def add(self, record: JobRecord) -> JobRecord:
        with self._lock:
            self._jobs[record.job_id] = record
            self._allowed_paths.add(record.output_path.resolve())
            if len(self._jobs) > self._max_jobs:
                oldest_key = next(iter(self._jobs))
                self._jobs.pop(oldest_key, None)
        return record

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def is_allowed_path(self, path: Path) -> bool:
        resolved = path.resolve()
        with self._lock:
            if resolved in self._allowed_paths:
                return True
        out_root = get_output_dir().resolve()
        try:
            resolved.relative_to(out_root)
            return True
        except ValueError:
            return False


job_store = JobStore()
