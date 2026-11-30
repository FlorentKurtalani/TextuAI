"""TextuAI v3.0 Core FastAPI Server (`core/api.py`).

Zero AI dependencies. Serves the minimalist Braun/Apple 2030 Studio UI (`frontend_v3/`)
and executes ONE linear Core pipeline (`core.pipeline.convert_file`) with live progress & cancel.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from core import (
    ConversionCancelled,
    SUPPORTED_INPUT_EXTENSIONS,
    SUPPORTED_OUTPUT_FORMATS,
    convert_file,
    normalize_text,
)
from core.vision_ocr import is_vision_available

APP_VERSION = "3.0.0-core"
REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_V3_DIR = REPO_ROOT / "frontend_v3"
ASSETS_DIR = REPO_ROOT / "frontend" / "assets"

MODULE_CATALOG: list[dict[str, Any]] = [
    {"id": "auto_cover", "name": "Swiss/Braun Auto Cover", "phase": 2, "installed": False, "enabled": False, "desc_en": "Minimalist EPUB & PDF book cover generator.", "desc_sq": "Gjenerues kopertinash minimaliste për EPUB & PDF."},
    {"id": "smart_rename", "name": "Smart Rename", "phase": 2, "installed": False, "enabled": False, "desc_en": "Kindle & custom filename templates.", "desc_sq": "Shabllone riemërtimi për Kindle & të personalizuara."},
    {"id": "kdp_validator", "name": "Kindle KDP Validator", "phase": 2, "installed": False, "enabled": False, "desc_en": "Post-export EPUB3 structural check.", "desc_sq": "Kontroll strukturor EPUB3 pas eksportit."},
    {"id": "mlx_ocr", "name": "Deep MLX OCR", "phase": 3, "installed": False, "enabled": False, "desc_en": "Isolated-subprocess Apple MLX VLM OCR.", "desc_sq": "OCR i thellë Apple MLX në subproces të izoluar."},
    {"id": "ollama_ai", "name": "Local Ollama AI", "phase": 3, "installed": False, "enabled": False, "desc_en": "Opt-in Book DNA & EditVeto proofreader.", "desc_sq": "Book DNA & korrigjim EditVeto sipas kërkesës."},
]


def _get_output_dir() -> Path:
    env_dir = os.environ.get("TEXTUAI_OUTPUT_DIR")
    out = Path(env_dir).expanduser().resolve() if env_dir else (Path.home() / "Library" / "Application Support" / "TextuAI" / "Outputs").resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def _allocate_output_path(source_filename: str, fmt: str) -> Path:
    out_dir = _get_output_dir()
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", Path(source_filename).stem).strip(" ._")[:120] or "document"
    ext = fmt.lower().lstrip(".")
    cand = out_dir / f"{stem}.{ext}"
    if not cand.exists():
        return cand
    for i in range(2, 1000):
        nxt = out_dir / f"{stem} ({i}).{ext}"
        if not nxt.exists():
            return nxt
    return out_dir / f"{stem}_{uuid.uuid4().hex[:6]}.{ext}"


@dataclass
class _RunProgress:
    run_id: str
    filename: str
    current_page: int = 0
    total_pages: int = 0
    stage: str = "starting"
    status: str = "running"
    percent: float = 2.0
    started_at: float = field(default_factory=time.perf_counter)
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "filename": self.filename,
            "current_page": self.current_page,
            "total_pages": self.total_pages,
            "stage": self.stage,
            "status": self.status,
            "percent": round(self.percent, 1),
            "elapsed_seconds": round(max(0.0, time.perf_counter() - self.started_at), 1),
        }


_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}
_runs: dict[str, _RunProgress] = {}

app = FastAPI(title="TextuAI Core v3.0", version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def api_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": APP_VERSION,
        "vision_available": is_vision_available(),
        "supported_inputs": sorted(SUPPORTED_INPUT_EXTENSIONS),
        "supported_outputs": list(SUPPORTED_OUTPUT_FORMATS),
        "modules": MODULE_CATALOG,
    }


@app.get("/api/modules")
async def api_modules() -> dict[str, Any]:
    return {"modules": MODULE_CATALOG}


@app.get("/api/progress/{run_id}")
async def api_progress(run_id: str) -> dict[str, Any]:
    with _lock:
        r = _runs.get(run_id)
        if r is None:
            return {"run_id": run_id, "status": "pending", "current_page": 0, "total_pages": 0, "percent": 0.0}
        return r.to_dict()


@app.post("/api/cancel/{run_id}")
async def api_cancel(run_id: str) -> dict[str, Any]:
    with _lock:
        r = _runs.get(run_id)
        if r is None:
            r = _RunProgress(run_id=run_id, filename="", status="cancelling")
            _runs[run_id] = r
        r.cancel_event.set()
        if r.status == "running":
            r.status = "cancelling"
    return {"ok": True, "run_id": run_id, "status": "cancelling"}


@app.post("/api/convert")
async def api_convert(
    file: UploadFile = File(...),
    output_format: str = Form("md"),
    clean_book_text: bool = Form(True),
    albanian_fix: bool = Form(True),
    ocr_enabled: bool = Form(True),
    preserve_structure: bool = Form(True),
    page_range: str = Form(""),
    max_pages: int = Form(0),
    run_id: str = Form(""),
) -> dict[str, Any]:
    raw = await file.read()
    filename = normalize_text(file.filename or "document.txt")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_INPUT_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported input format '{suffix or 'unknown'}'.")
    fmt = output_format.lower().strip().lstrip(".")
    if fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise HTTPException(status_code=400, detail=f"Unsupported output format '{output_format}'.")

    rid = run_id.strip() or uuid.uuid4().hex[:12]
    with _lock:
        existing = _runs.get(rid)
        cancel_ev = existing.cancel_event if existing is not None else threading.Event()
        run_obj = _RunProgress(run_id=rid, filename=filename, cancel_event=cancel_ev)
        _runs[rid] = run_obj

    def _run_sync() -> dict[str, Any]:
        tmp_in: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as fh:
                fh.write(raw)
                tmp_in = Path(fh.name)

            out_path = _allocate_output_path(filename, fmt)

            def _on_prog(cur: int, tot: int, stage: str) -> None:
                with _lock:
                    run_obj.current_page = cur
                    run_obj.total_pages = max(1, tot)
                    run_obj.stage = stage
                    run_obj.percent = max(4.0, min(92.0, (cur / max(1, tot)) * 90.0))

            res = convert_file(
                tmp_in,
                output_format=fmt,
                output_path=out_path,
                ocr_enabled=ocr_enabled,
                clean_book_text=clean_book_text,
                albanian_fix=albanian_fix,
                preserve_structure=preserve_structure,
                page_range=page_range.strip() or None,
                max_pages=max_pages if max_pages > 0 else None,
                progress_callback=_on_prog,
                cancel_event=cancel_ev,
            )
            res.doc.metadata.source_filename = filename

            job_id = uuid.uuid4().hex[:12]
            payload = {
                "job_id": job_id,
                "filename": filename,
                "output_filename": out_path.name,
                "output_path": str(out_path),
                "output_format": fmt,
                "before_text": res.before_text,
                "after_text": res.after_text,
                "stats": res.doc.stats.to_dict(),
                "metadata": res.doc.metadata.to_dict(),
                "duration_ms": res.elapsed_ms,
            }
            with _lock:
                _jobs[job_id] = payload
                run_obj.status = "done"
                run_obj.stage = "done"
                run_obj.percent = 100.0
            return payload
        except ConversionCancelled:
            with _lock:
                run_obj.status = "cancelled"
            raise
        finally:
            if tmp_in is not None:
                tmp_in.unlink(missing_ok=True)

    try:
        return await anyio.to_thread.run_sync(_run_sync)
    except ConversionCancelled as exc:
        raise HTTPException(status_code=499, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        with _lock:
            run_obj.status = "error"
        raise HTTPException(status_code=500, detail=f"Conversion failed: {exc}") from exc


@app.get("/api/download/{job_id}")
async def api_download(job_id: str) -> FileResponse:
    with _lock:
        rec = _jobs.get(job_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Job not found.")
    path = Path(rec["output_path"])
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Output file missing.")
    return FileResponse(path=str(path), filename=rec["output_filename"])


@app.post("/api/reveal/{job_id}")
async def api_reveal(job_id: str) -> dict[str, Any]:
    with _lock:
        rec = _jobs.get(job_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Job not found.")
    path = Path(rec["output_path"]).resolve()
    try:
        path.relative_to(_get_output_dir().resolve())
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Path outside output directory.") from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Output file missing.")
    subprocess.Popen(["/usr/bin/open", "-R", str(path)])
    return {"ok": True}


if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

if FRONTEND_V3_DIR.is_dir():
    @app.get("/", response_class=HTMLResponse)
    async def serve_index() -> HTMLResponse:
        return HTMLResponse((FRONTEND_V3_DIR / "index.html").read_text(encoding="utf-8"))

    app.mount("/", StaticFiles(directory=str(FRONTEND_V3_DIR)), name="frontend_v3")
