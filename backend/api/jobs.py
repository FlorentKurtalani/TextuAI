"""Thread-safe in-memory job registry and output path management for TextuAI."""

from __future__ import annotations

import os
import re
import threading
import time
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
    epub_validation: dict[str, Any] | None = None
    ai_audit: dict[str, Any] | None = None
    colophon: dict[str, Any] | None = None
    figure_mode: str = "appendix"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    # Internal fields retained for instant metadata edit & re-export (NOT serialized).
    ir: Any = field(default=None, repr=False)
    preserve_structure: bool = True
    rename_mode: str = "off"
    rename_template: str = "{Author} - {Title}"
    auto_cover: str = "off"
    cover_theme: str = "dark"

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
            "epub_validation": self.epub_validation,
            "ai_audit": self.ai_audit,
            "colophon": self.colophon,
            "figure_mode": self.figure_mode,
            "created_at": self.created_at,
        }


class JobStore:
    """Thread-safe bounded store of recent conversion jobs."""

    MAX_RETAINED_IR = 20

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
            # Cap retained DocumentIR references to the most recent 20 jobs to keep memory bounded.
            retained = [rec for rec in self._jobs.values() if rec.ir is not None]
            if len(retained) > self.MAX_RETAINED_IR:
                for old in retained[: -self.MAX_RETAINED_IR]:
                    old.ir = None
        return record

    def register_allowed_path(self, path: Path) -> None:
        with self._lock:
            self._allowed_paths.add(path.resolve())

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


@dataclass
class RunProgress:
    """Live per-page conversion progress & cancellation handle."""

    run_id: str
    filename: str
    book_index: int = 1
    total_books: int = 1
    current_page: int = 0
    total_pages: int = 0
    completed_pages: int = 0
    stage: str = "starting"
    status: str = "running"  # running | cancelling | cancelled | done | error
    active_engine: str = "digital"
    fallback_pages: int = 0
    started_at: float = field(default_factory=time.perf_counter)
    avg_sec_per_page: float = 0.0
    eta_seconds: float = 0.0
    percent: float = 0.0
    error: str | None = None
    # v2.1.0 5-Stage Cascade telemetry
    cascade_mode: bool = False
    stage_index: int = 0  # 1..5 in cascade mode
    stage_detail: str = ""
    draft_ready: bool = False
    draft_text: str = ""
    stage3_metadata: dict[str, Any] | None = None
    book_hash: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "filename": self.filename,
            "book_index": self.book_index,
            "total_books": self.total_books,
            "current_page": self.current_page,
            "total_pages": self.total_pages,
            "completed_pages": self.completed_pages,
            "stage": self.stage,
            "status": self.status,
            "active_engine": self.active_engine,
            "fallback_pages": self.fallback_pages,
            "avg_sec_per_page": round(self.avg_sec_per_page, 2),
            "eta_seconds": round(self.eta_seconds, 1),
            "percent": round(self.percent, 1),
            "elapsed_seconds": round(max(0.0, time.perf_counter() - self.started_at), 1),
            "error": self.error,
            "cascade_mode": self.cascade_mode,
            "stage_index": self.stage_index,
            "stage_detail": self.stage_detail,
            "draft_ready": self.draft_ready,
            "stage3_metadata": self.stage3_metadata,
            "book_hash": self.book_hash,
        }


class ProgressStore:
    """Thread-safe registry for real-time per-page conversion telemetry and cancellation."""

    def __init__(self, max_runs: int = 128) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, RunProgress] = {}
        self._max_runs = max_runs

    def start(
        self,
        run_id: str,
        filename: str,
        *,
        book_index: int = 1,
        total_books: int = 1,
        active_engine: str = "digital",
    ) -> RunProgress:
        with self._lock:
            existing = self._runs.get(run_id)
            cancel_ev = existing.cancel_event if existing is not None else threading.Event()
            run = RunProgress(
                run_id=run_id,
                filename=filename,
                book_index=max(1, book_index),
                total_books=max(1, total_books),
                active_engine=active_engine,
                cancel_event=cancel_ev,
            )
            if cancel_ev.is_set():
                run.status = "cancelling"
            self._runs[run_id] = run
            if len(self._runs) > self._max_runs:
                oldest = next(iter(self._runs))
                if oldest != run_id:
                    self._runs.pop(oldest, None)
            return run

    def update(
        self,
        run_id: str,
        *,
        current_page: int,
        total_pages: int,
        stage: str,
        active_engine: str | None = None,
        fallback_pages: int | None = None,
    ) -> None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return
            run.current_page = max(0, current_page)
            run.total_pages = max(1, total_pages)
            run.stage = stage
            if stage == "page_done":
                run.completed_pages = max(run.completed_pages, current_page)
            if active_engine:
                run.active_engine = active_engine
            if fallback_pages is not None:
                run.fallback_pages = fallback_pages

            elapsed = max(0.001, time.perf_counter() - run.started_at)
            done = run.completed_pages
            if done > 0:
                run.avg_sec_per_page = elapsed / float(done)
                remaining = max(0, run.total_pages - done)
                run.eta_seconds = remaining * run.avg_sec_per_page
            else:
                run.avg_sec_per_page = 0.0
                run.eta_seconds = 0.0

            if stage == "done":
                run.percent = 100.0
            elif stage == "exporting":
                run.percent = 96.0
            elif stage == "cleaning":
                run.percent = 92.0
            else:
                # Map page completion into 2%..90% smoothly
                frac = min(1.0, float(done) / float(max(1, run.total_pages)))
                run.percent = max(2.0, min(90.0, frac * 90.0))

    def finish(self, run_id: str, *, status: str = "done", error: str | None = None) -> None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return
            run.status = status
            run.error = error
            if status == "done":
                run.stage = "done"
                run.percent = 100.0
                run.eta_seconds = 0.0

    def cancel(self, run_id: str) -> bool:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                # Pre-register cancelled event so an in-flight startup aborts immediately
                cancelled = RunProgress(run_id=run_id, filename="", status="cancelling")
                cancelled.cancel_event.set()
                self._runs[run_id] = cancelled
                return True
            run.cancel_event.set()
            if run.status == "running":
                run.status = "cancelling"
            return True

    def update_cascade_stage(
        self,
        run_id: str,
        *,
        stage_index: int,
        stage_label: str,
        current: int,
        total: int,
        detail: str = "",
        book_hash: str = "",
    ) -> None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return
            run.cascade_mode = True
            run.stage_index = max(1, min(5, int(stage_index)))
            run.stage = stage_label
            run.stage_detail = detail
            run.current_page = max(0, int(current))
            run.total_pages = max(1, int(total))
            if book_hash:
                run.book_hash = book_hash

            engine_map = {
                1: "vision",
                2: "mlx",
                3: "ollama",
                4: "rover+ollama",
                5: "export",
            }
            run.active_engine = engine_map.get(run.stage_index, "cascade")

            # Smooth stage-weighted percentage across the 5 stages
            stage_bands = {
                1: (2.0, 25.0),
                2: (25.0, 55.0),
                3: (55.0, 70.0),
                4: (70.0, 93.0),
                5: (93.0, 99.0),
            }
            lo, hi = stage_bands.get(run.stage_index, (2.0, 95.0))
            frac = min(1.0, float(run.current_page) / float(max(1, run.total_pages)))
            run.percent = round(lo + (hi - lo) * frac, 1)

            elapsed = max(0.05, time.perf_counter() - run.started_at)
            if run.percent > 3.0 and run.percent < 99.0:
                run.eta_seconds = round(elapsed * ((100.0 - run.percent) / run.percent), 1)
            else:
                run.eta_seconds = 0.0

    def set_draft(self, run_id: str, draft_text: str) -> None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return
            run.draft_text = draft_text
            run.draft_ready = bool(draft_text.strip())

    def get_draft(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return {"run_id": run_id, "draft_ready": False, "draft_text": ""}
            return {
                "run_id": run_id,
                "draft_ready": run.draft_ready,
                "draft_text": run.draft_text,
            }

    def set_stage3_metadata(self, run_id: str, metadata: dict[str, Any]) -> None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return
            run.stage3_metadata = dict(metadata)

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            run = self._runs.get(run_id)
            return run.to_dict() if run is not None else None


job_store = JobStore()
progress_store = ProgressStore()
