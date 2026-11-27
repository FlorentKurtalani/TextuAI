"""FastAPI application for TextuAI v1.1.0 — 100% local Apple Silicon studio server."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import anyio
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from backend.api.jobs import JobRecord, allocate_output_path, job_store, progress_store
from backend.cleaner import clean_document
from backend.estimator import estimate_batch, get_hardware_telemetry, recommended_workers
from backend.formats import (
    SUPPORTED_INPUT_EXTENSIONS,
    SUPPORTED_OUTPUT_FORMATS,
    export_document,
    ingest_file,
)
from backend.ir import ConversionCancelled, normalize_text
from backend.metadata import (
    extract_author_title,
    format_smart_filename,
    generate_cover_thumbnail_data_url,
    generate_minimal_cover,
)
from backend.ocr import is_vision_available, make_ocr_callback, model_manager
from backend.updater import check_for_updates, download_and_install_update

APP_VERSION = "1.1.1"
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


class ModelRequest(BaseModel):
    model_id: str


class RevealRequest(BaseModel):
    path: str | None = None
    job_id: str | None = None


class CoverPreviewRequest(BaseModel):
    title: str
    author: str = ""
    theme: str = "dark"
    accent_index: int | None = None


class UpdateInstallRequest(BaseModel):
    download_url: str
    sha256: str
    relaunch: bool = True


def _run_conversion_sync(
    file_bytes: bytes,
    original_filename: str,
    output_format: str,
    clean_book_text: bool,
    ocr_mode: str,
    preserve_structure: bool,
    mlx_polish: bool,
    rename_mode: str = "off",
    rename_template: str = "{Author} - {Title}",
    custom_filename: str = "",
    auto_cover: str = "off",
    cover_theme: str = "dark",
    run_id: str = "",
    book_index: int = 1,
    total_books: int = 1,
    max_pages: int = 0,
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

    active_run_id = run_id.strip() or uuid.uuid4().hex[:12]
    initial_engine = (
        "digital"
        if ocr_mode.lower() == "off"
        else ("vision" if ocr_mode.lower() == "vision" else "mlx")
    )
    run_state = progress_store.start(
        active_run_id,
        normalize_text(original_filename),
        book_index=book_index,
        total_books=total_books,
        active_engine=initial_engine,
    )
    cancel_event = run_state.cancel_event

    tmp_in: Path | None = None
    try:
        if cancel_event.is_set():
            raise ConversionCancelled("Conversion cancelled by user.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(file_bytes)
            tmp_in = Path(handle.name)

        ocr_enabled = ocr_mode.lower() != "off"
        ocr_callback = None
        engines_used: list[str] = []
        fallback_counter: list[int] = []
        if ocr_enabled:
            ocr_callback, engines_used = make_ocr_callback(
                mode=ocr_mode.lower(),
                cancel_event=cancel_event,
                fallback_counter=fallback_counter,
            )

        def _on_page_progress(cur_page: int, tot_pages: int, stage: str) -> None:
            eng = engines_used[-1] if engines_used else ("digital" if stage != "ocr" else initial_engine)
            progress_store.update(
                active_run_id,
                current_page=cur_page,
                total_pages=tot_pages,
                stage=stage,
                active_engine=eng,
                fallback_pages=len(fallback_counter),
            )

        ir = ingest_file(
            tmp_in,
            ocr_callback=ocr_callback,
            ocr_enabled=ocr_enabled,
            progress_callback=_on_page_progress,
            cancel_event=cancel_event,
            max_pages=max_pages if max_pages > 0 else None,
        )
        if cancel_event.is_set():
            raise ConversionCancelled("Conversion cancelled by user.")

        ir.metadata.source_filename = normalize_text(original_filename)
        if engines_used:
            ir.metadata.ocr_engine_used = "mlx" if "mlx" in engines_used else engines_used[-1]
        if fallback_counter:
            ir.clean_stats.ocr_fallback_pages += len(fallback_counter)

        before_text = ir.snapshot_raw()

        progress_store.update(
            active_run_id,
            current_page=ir.metadata.page_count or 1,
            total_pages=ir.metadata.page_count or 1,
            stage="cleaning",
            active_engine=ir.metadata.ocr_engine_used if ir.metadata.ocr_engine_used != "none" else "digital",
            fallback_pages=ir.clean_stats.ocr_fallback_pages,
        )

        if clean_book_text:
            ir = clean_document(ir, enable_polish=mlx_polish)

        ir.refresh_language()

        # Smart Author & Title detection (deterministic first, optional MLX fallback when renaming)
        rmode = (rename_mode or "off").strip().lower()
        use_mlx_rename = rmode in ("kindle", "custom") and ocr_mode.lower() == "mlx"
        detected_author, detected_title = extract_author_title(
            ir,
            source_filename=original_filename,
            use_mlx_fallback=use_mlx_rename,
        )
        if detected_title and (not ir.metadata.title or rmode in ("kindle", "custom")):
            ir.metadata.title = detected_title
        if detected_author and (not ir.metadata.author or rmode in ("kindle", "custom")):
            ir.metadata.author = detected_author
        if not ir.metadata.title:
            ir.metadata.title = Path(original_filename).stem

        # Resolve target output filename (inline override > smart rename > source stem)
        cleaned_inline = normalize_text(custom_filename).strip()
        if cleaned_inline:
            target_stem = Path(cleaned_inline).stem if cleaned_inline.lower().endswith(f".{fmt}") else cleaned_inline
        elif rmode in ("kindle", "custom"):
            target_stem = format_smart_filename(
                detected_author,
                detected_title,
                mode=rmode,
                template=rename_template or "{Author} - {Title}",
                fallback_stem=Path(original_filename).stem,
            )
        else:
            target_stem = Path(original_filename).stem

        # Minimalist Swiss/Braun Auto-Cover generation for EPUB / PDF
        cover_preview_url: str | None = None
        cover_mode = (auto_cover or "off").strip().lower()
        should_generate_cover = fmt in ("epub", "pdf") and (
            cover_mode == "always"
            or (cover_mode == "missing" and not ir.has_existing_cover)
        )
        if should_generate_cover:
            cover_bytes = generate_minimal_cover(
                title=ir.metadata.title or target_stem,
                author=ir.metadata.author or detected_author,
                theme="light" if (cover_theme or "dark").strip().lower() == "light" else "dark",
                output_format="png",
            )
            ir.cover_bytes = cover_bytes
            ir.cover_mime = "image/png"
            cover_preview_url = generate_cover_thumbnail_data_url(cover_bytes, width=160)

        if fmt == "txt":
            after_text = ir.to_plain_text(preserve_structure=preserve_structure)
        else:
            after_text = ir.to_markdown(preserve_structure=preserve_structure)

        # Ensure Before/After are never empty when blocks exist (e.g., scanned PDFs)
        if not before_text and after_text:
            before_text = after_text

        progress_store.update(
            active_run_id,
            current_page=ir.metadata.page_count or 1,
            total_pages=ir.metadata.page_count or 1,
            stage="exporting",
            active_engine=ir.metadata.ocr_engine_used if ir.metadata.ocr_engine_used != "none" else "digital",
            fallback_pages=ir.clean_stats.ocr_fallback_pages,
        )

        out_path = allocate_output_path(f"{target_stem}.{fmt}", fmt)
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
            detected_author=detected_author,
            detected_title=detected_title,
            smart_filename=out_path.name,
            cover_preview_data_url=cover_preview_url,
        )
        progress_store.finish(active_run_id, status="done")
        return job_store.add(record)
    except ConversionCancelled:
        progress_store.finish(active_run_id, status="cancelled")
        raise
    except Exception as exc:
        progress_store.finish(active_run_id, status="error", error=str(exc))
        raise
    finally:
        if tmp_in is not None:
            tmp_in.unlink(missing_ok=True)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    hw = get_hardware_telemetry()
    active_model = model_manager.active_model_id
    return {
        "status": "ok",
        "version": APP_VERSION,
        "chip": hw["chip"],
        "cores": hw["cores"],
        "memory_gb": hw["total_ram_gb"],
        "free_memory_gb": hw["free_ram_gb"],
        "recommended_workers": hw["recommended_workers"],
        "hardware_status": hw["status"],
        "mlx_available": model_manager.is_mlx_available(),
        "vision_available": is_vision_available(),
        "active_model": active_model,
        "model_downloaded": model_manager.is_model_downloaded(active_model),
        "native": os.environ.get("TEXTUAI_NATIVE") == "1",
    }


@app.post("/api/estimate")
async def estimate_files(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    payload: list[tuple[str, bytes]] = []
    for upload in files:
        data = await upload.read()
        payload.append((normalize_text(upload.filename or "document.txt"), data))
    return await anyio.to_thread.run_sync(estimate_batch, payload)


@app.post("/api/cover-preview")
async def cover_preview(req: CoverPreviewRequest) -> dict[str, Any]:
    def _build() -> dict[str, Any]:
        png = generate_minimal_cover(
            title=req.title or "Untitled",
            author=req.author or "",
            theme="light" if req.theme == "light" else "dark",
            accent_index=req.accent_index,
            output_format="png",
        )
        return {
            "thumbnail_data_url": generate_cover_thumbnail_data_url(png, width=180),
            "width": 1600,
            "height": 2560,
        }

    return await anyio.to_thread.run_sync(_build)


@app.get("/api/updates/check")
async def api_check_updates() -> dict[str, Any]:
    return await anyio.to_thread.run_sync(check_for_updates, APP_VERSION)


@app.post("/api/updates/install")
async def api_install_update(req: UpdateInstallRequest) -> dict[str, Any]:
    try:
        return await anyio.to_thread.run_sync(
            lambda: download_and_install_update(
                req.download_url,
                req.sha256,
                relaunch=req.relaunch,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Update failed: {exc}") from exc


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


@app.get("/api/progress/{run_id}")
async def get_conversion_progress(run_id: str) -> dict[str, Any]:
    snap = progress_store.get(run_id)
    if snap is None:
        return {
            "run_id": run_id,
            "status": "pending",
            "current_page": 0,
            "total_pages": 0,
            "percent": 0.0,
        }
    return snap


@app.post("/api/cancel/{run_id}")
async def cancel_conversion(run_id: str) -> dict[str, Any]:
    progress_store.cancel(run_id)
    return {"ok": True, "run_id": run_id, "status": "cancelling"}


@app.post("/api/convert")
async def convert_single(
    file: UploadFile = File(...),
    output_format: str = Form("md"),
    clean_book_text: bool = Form(True),
    ocr_mode: str = Form("auto"),
    preserve_structure: bool = Form(True),
    mlx_polish: bool = Form(False),
    rename_mode: str = Form("off"),
    rename_template: str = Form("{Author} - {Title}"),
    custom_filename: str = Form(""),
    auto_cover: str = Form("off"),
    cover_theme: str = Form("dark"),
    run_id: str = Form(""),
    book_index: int = Form(1),
    total_books: int = Form(1),
    max_pages: int = Form(0),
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
            rename_mode,
            rename_template,
            custom_filename,
            auto_cover,
            cover_theme,
            run_id,
            book_index,
            total_books,
            max_pages,
        )
        return record.to_response()
    except ConversionCancelled as exc:
        raise HTTPException(status_code=499, detail=str(exc)) from exc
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
    rename_mode: str = Form("off"),
    rename_template: str = Form("{Author} - {Title}"),
    custom_filenames_json: str = Form("{}"),
    auto_cover: str = Form("off"),
    cover_theme: str = Form("dark"),
) -> dict[str, Any]:
    """Memory-safe unlimited streaming batch conversion with adaptive Apple Silicon concurrency."""
    t0 = time.perf_counter()
    try:
        custom_map: dict[str, str] = json.loads(custom_filenames_json or "{}")
        if not isinstance(custom_map, dict):
            custom_map = {}
    except Exception:
        custom_map = {}

    workers = recommended_workers(ocr_mode.lower())
    chunk_size = max(1, workers * 2)
    results: list[dict[str, Any]] = []

    def _process_one(item: tuple[str, bytes]) -> dict[str, Any]:
        fname, data = item
        try:
            inline_name = str(custom_map.get(fname, "") or "")
            record = _run_conversion_sync(
                data,
                fname,
                output_format,
                clean_book_text,
                ocr_mode,
                preserve_structure,
                mlx_polish,
                rename_mode,
                rename_template,
                inline_name,
                auto_cover,
                cover_theme,
            )
            res = record.to_response()
            res["ok"] = True
            return res
        except Exception as exc:
            return {
                "ok": False,
                "filename": normalize_text(fname),
                "error": str(exc),
            }

    # Stream through arbitrarily large queues in bounded memory chunks.
    for start in range(0, len(files), chunk_size):
        slice_uploads = files[start : start + chunk_size]
        chunk_data: list[tuple[str, bytes]] = []
        for upload in slice_uploads:
            raw = await upload.read()
            chunk_data.append((normalize_text(upload.filename or "document.txt"), raw))

        def _run_chunk(items: list[tuple[str, bytes]]) -> list[dict[str, Any]]:
            if workers <= 1 or len(items) <= 1:
                return [_process_one(it) for it in items]
            with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
                return list(pool.map(_process_one, items))

        chunk_results = await anyio.to_thread.run_sync(_run_chunk, chunk_data)
        results.extend(chunk_results)
        chunk_data.clear()
        gc.collect()

    return {
        "batch_id": uuid.uuid4().hex[:10],
        "workers_used": workers,
        "count": len(results),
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
