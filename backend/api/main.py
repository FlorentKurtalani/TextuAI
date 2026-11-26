"""FastAPI application for TextuAI — 100% local Apple Silicon studio server."""

from __future__ import annotations

import functools
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import anyio
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from backend.api.jobs import JobRecord, allocate_output_path, job_store
from backend.cleaner import clean_document
from backend.formats import (
    SUPPORTED_INPUT_EXTENSIONS,
    SUPPORTED_OUTPUT_FORMATS,
    export_document,
    ingest_file,
)
from backend.ir import normalize_text
from backend.ocr import is_vision_available, make_ocr_callback, model_manager

APP_VERSION = "1.0.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "frontend"

MIME_TYPES: dict[str, str] = {
    "txt": "text/plain; charset=utf-8",
    "md": "text/markdown; charset=utf-8",
    "pdf": "application/pdf",
    "epub": "application/epub+zip",
    "rtf": "application/rtf",
}

app = FastAPI(title="TextuAI", version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@functools.lru_cache(maxsize=1)
def _hardware_info() -> dict[str, Any]:
    chip = "Apple Silicon"
    memory_gb = 0
    try:
        out = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            timeout=2,
        ).strip()
        if out:
            chip = out
    except Exception:
        pass
    try:
        mem = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "hw.memsize"],
            text=True,
            timeout=2,
        ).strip()
        memory_gb = max(1, round(int(mem) / (1024**3)))
    except Exception:
        pass
    return {"chip": chip, "memory_gb": memory_gb}


class ModelRequest(BaseModel):
    model_id: str


class RevealRequest(BaseModel):
    path: str | None = None
    job_id: str | None = None


def _run_conversion_sync(
    file_bytes: bytes,
    original_filename: str,
    output_format: str,
    clean_book_text: bool,
    ocr_mode: str,
    preserve_structure: bool,
    mlx_polish: bool,
) -> JobRecord:
    t0 = time.perf_counter()
    fmt = output_format.lower().strip().lstrip(".")
    if fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported output format '{output_format}'. Choose from: {', '.join(SUPPORTED_OUTPUT_FORMATS)}"
        )

    suffix = Path(original_filename).suffix.lower()
    if suffix not in SUPPORTED_INPUT_EXTENSIONS:
        raise ValueError(f"Unsupported input file type '{suffix or 'unknown'}'.")

    tmp_in: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(file_bytes)
            tmp_in = Path(handle.name)

        ocr_enabled = ocr_mode.lower() != "off"
        ocr_callback = None
        engines_used: list[str] = []
        if ocr_enabled:
            ocr_callback, engines_used = make_ocr_callback(mode=ocr_mode.lower())

        ir = ingest_file(tmp_in, ocr_callback=ocr_callback, ocr_enabled=ocr_enabled)
        ir.metadata.source_filename = normalize_text(original_filename)
        if not ir.metadata.title:
            ir.metadata.title = Path(original_filename).stem
        if engines_used:
            ir.metadata.ocr_engine_used = "mlx" if "mlx" in engines_used else engines_used[-1]

        before_text = ir.snapshot_raw()

        if clean_book_text:
            ir = clean_document(ir, enable_polish=mlx_polish)

        ir.refresh_language()

        if fmt == "txt":
            after_text = ir.to_plain_text(preserve_structure=preserve_structure)
        else:
            after_text = ir.to_markdown(preserve_structure=preserve_structure)

        out_path = allocate_output_path(original_filename, fmt)
        export_document(ir, fmt, out_path, preserve_structure=preserve_structure)

        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        record = JobRecord(
            job_id=uuid.uuid4().hex[:12],
            filename=normalize_text(original_filename),
            output_filename=out_path.name,
            output_path=out_path,
            output_format=fmt,
            before_text=before_text,
            after_text=after_text,
            stats=ir.clean_stats.to_dict(),
            metadata=ir.metadata.to_dict(),
            duration_ms=elapsed_ms,
        )
        return job_store.add(record)
    finally:
        if tmp_in is not None:
            tmp_in.unlink(missing_ok=True)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    hw = _hardware_info()
    active_model = model_manager.active_model_id
    return {
        "status": "ok",
        "version": APP_VERSION,
        "chip": hw["chip"],
        "memory_gb": hw["memory_gb"],
        "mlx_available": model_manager.is_mlx_available(),
        "vision_available": is_vision_available(),
        "active_model": active_model,
        "model_downloaded": model_manager.is_model_downloaded(active_model),
        "native": os.environ.get("TEXTUAI_NATIVE") == "1",
    }


@app.get("/api/models")
async def list_models() -> dict[str, Any]:
    return {
        "active_model": model_manager.active_model_id,
        "mlx_available": model_manager.is_mlx_available(),
        "vision_available": is_vision_available(),
        "models": model_manager.list_models(),
    }


@app.post("/api/models/download")
async def download_model(req: ModelRequest) -> dict[str, Any]:
    try:
        return model_manager.start_download(req.model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models/status/{model_id:path}")
async def model_status(model_id: str) -> dict[str, Any]:
    try:
        return model_manager.get_download_status(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/models/select")
async def select_model(req: ModelRequest) -> dict[str, Any]:
    try:
        selected = model_manager.select_model(req.model_id)
        return {
            "active_model": model_manager.active_model_id,
            "selected": selected,
            "models": model_manager.list_models(),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/convert")
async def convert_single(
    file: UploadFile = File(...),
    output_format: str = Form("md"),
    clean_book_text: bool = Form(True),
    ocr_mode: str = Form("auto"),
    preserve_structure: bool = Form(True),
    mlx_polish: bool = Form(False),
) -> dict[str, Any]:
    raw = await file.read()
    filename = file.filename or "document.txt"
    try:
        record = await anyio.to_thread.run_sync(
            _run_conversion_sync,
            raw,
            filename,
            output_format,
            clean_book_text,
            ocr_mode,
            preserve_structure,
            mlx_polish,
        )
        return record.to_response()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Conversion failed: {exc}") from exc


@app.post("/api/batch")
async def convert_batch(
    files: list[UploadFile] = File(...),
    output_format: str = Form("md"),
    clean_book_text: bool = Form(True),
    ocr_mode: str = Form("auto"),
    preserve_structure: bool = Form(True),
    mlx_polish: bool = Form(False),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    for upload in files:
        raw = await upload.read()
        filename = upload.filename or "document.txt"
        try:
            record = await anyio.to_thread.run_sync(
                _run_conversion_sync,
                raw,
                filename,
                output_format,
                clean_book_text,
                ocr_mode,
                preserve_structure,
                mlx_polish,
            )
            item = record.to_response()
            item["ok"] = True
            results.append(item)
        except Exception as exc:
            results.append(
                {
                    "ok": False,
                    "filename": normalize_text(filename),
                    "error": str(exc),
                }
            )
    return {
        "batch_id": uuid.uuid4().hex[:10],
        "results": results,
        "total_duration_ms": int(round((time.perf_counter() - t0) * 1000)),
    }


@app.get("/api/download/{job_id}")
async def download_output(job_id: str) -> FileResponse:
    record = job_store.get(job_id)
    if record is None or not record.output_path.exists():
        raise HTTPException(status_code=404, detail="Converted file not found.")
    media_type = MIME_TYPES.get(record.output_format, "application/octet-stream")
    return FileResponse(
        path=record.output_path,
        media_type=media_type,
        filename=record.output_filename,
    )


@app.post("/api/reveal")
async def reveal_in_finder(req: RevealRequest) -> dict[str, Any]:
    target: Path | None = None
    if req.job_id:
        record = job_store.get(req.job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        target = record.output_path
    elif req.path:
        target = Path(req.path).expanduser().resolve()
    else:
        raise HTTPException(status_code=400, detail="Provide job_id or path.")

    if not job_store.is_allowed_path(target):
        raise HTTPException(status_code=403, detail="Path outside TextuAI output workspace.")
    if not target.exists():
        raise HTTPException(status_code=404, detail="File no longer exists on disk.")

    subprocess.Popen(["/usr/bin/open", "-R", str(target)])
    return {"ok": True, "revealed": str(target)}


# --- Frontend SPA Routes (zero npm/bundler bloat) ---


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=503, detail="Frontend assets not ready.")
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


@app.get("/{asset_name:path}")
async def serve_frontend_asset(asset_name: str) -> FileResponse:
    if asset_name.startswith("api/"):
        raise HTTPException(status_code=404, detail="Not found.")
    candidate = (FRONTEND_DIR / asset_name).resolve()
    try:
        candidate.relative_to(FRONTEND_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Forbidden.") from exc
    if candidate.is_file():
        return FileResponse(candidate)
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path, media_type="text/html; charset=utf-8")
    raise HTTPException(status_code=404, detail="Not found.")
