"""FastAPI application for TextuAI v1.2.0 — 100% local Apple Silicon studio server."""

from __future__ import annotations

import dataclasses
import gc
import inspect
import json
import logging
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
from pydantic import BaseModel, ConfigDict

from backend.api.jobs import JobRecord, allocate_output_path, job_store, progress_store
from backend.cascade import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    CheckpointManager,
    compute_book_hash,
    run_five_stage_cascade,
)
from backend.cleaner import clean_albanian_document, clean_document
from backend.cognitive import detect_ollama_status, run_cognitive_pipeline
from backend.estimator import estimate_batch, get_hardware_telemetry, recommended_workers
from backend.formats import (
    SUPPORTED_INPUT_EXTENSIONS,
    SUPPORTED_OUTPUT_FORMATS,
    export_document,
    ingest_file,
)
from backend.ir import ConversionCancelled, DocumentIR, normalize_text
from backend.metadata import (
    extract_author_title,
    extract_full_book_metadata,
    format_author_sort,
    format_smart_filename,
    generate_cover_thumbnail_data_url,
    generate_minimal_cover,
    strip_book_metadata,
)
from backend.ocr import is_vision_available, make_ocr_callback, model_manager
from backend.prefs import load_prefs, update_prefs
from backend.updater import check_for_updates, download_and_install_update

logger = logging.getLogger(__name__)

APP_VERSION = "2.1.1"
REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "frontend"

_EDITABLE_METADATA_FIELDS: tuple[str, ...] = (
    "title",
    "subtitle",
    "author",
    "author_sort",
    "language",
    "publisher",
    "year",
    "series",
    "description",
)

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


class PrefsUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    quick_guide_dismissed: bool | None = None


class MetadataApplyRequest(BaseModel):
    job_id: str
    action: str = "apply"
    metadata: dict[str, Any] | None = None
    regenerate_cover: bool = True


def _call_ingest_file(
    path: Path,
    *,
    ocr_callback: Any = None,
    ocr_enabled: bool = True,
    progress_callback: Any = None,
    cancel_event: Any = None,
    max_pages: int | None = None,
    page_range: str = "",
    use_vision_boxes: bool = False,
) -> DocumentIR:
    """Invoke `ingest_file` passing optional v1.2/v2.0 keyword args only if supported."""
    params = inspect.signature(ingest_file).parameters
    kwargs: dict[str, Any] = {
        "ocr_callback": ocr_callback,
        "ocr_enabled": ocr_enabled,
        "progress_callback": progress_callback,
        "cancel_event": cancel_event,
        "max_pages": max_pages,
    }
    cleaned_range = normalize_text(page_range or "").strip()
    if "page_range" in params and cleaned_range:
        kwargs["page_range"] = cleaned_range
    if "use_vision_boxes" in params and use_vision_boxes:
        kwargs["use_vision_boxes"] = True
    return ingest_file(path, **kwargs)


def _call_clean_document(
    ir: DocumentIR,
    *,
    enable_polish: bool = False,
    albanian_fix: bool = True,
    ocr_proofread: bool = False,
) -> DocumentIR:
    """Invoke `clean_document` passing optional v1.2.0 keyword args only if supported."""
    params = inspect.signature(clean_document).parameters
    kwargs: dict[str, Any] = {"enable_polish": enable_polish}
    if "albanian_fix" in params:
        kwargs["albanian_fix"] = albanian_fix
    elif "albanian_diacritic_fix" in params:
        kwargs["albanian_diacritic_fix"] = albanian_fix
    if "ocr_proofread" in params:
        kwargs["ocr_proofread"] = ocr_proofread
    return clean_document(ir, **kwargs)


def _validate_epub_if_available(out_path: Path) -> dict[str, Any] | None:
    """Run EPUB3 structural validation if `backend.formats.epub_validator` is available."""
    try:
        from backend.formats.epub_validator import validate_epub
    except ImportError:
        return None
    try:
        result = validate_epub(out_path)
        if isinstance(result, dict):
            return result
        if hasattr(result, "to_dict") and callable(result.to_dict):
            return result.to_dict()
        if dataclasses.is_dataclass(result):
            return dataclasses.asdict(result)
        return {"valid": bool(result)}
    except Exception as exc:
        logger.warning("EPUB validation failed for %s: %s", out_path, exc)
        return {"valid": False, "errors": [str(exc)], "warnings": []}


def _parse_metadata_override(raw_json: str) -> dict[str, Any]:
    if not raw_json or not raw_json.strip():
        return {}
    try:
        parsed = json.loads(raw_json)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _apply_full_metadata_to_ir(
    ir: DocumentIR,
    full_meta: dict[str, str],
    *,
    overwrite_core: bool = False,
) -> None:
    """Populate `ir.metadata` cleanly from `extract_full_book_metadata` output."""
    if full_meta.get("title") and (overwrite_core or not ir.metadata.title):
        ir.metadata.title = normalize_text(full_meta["title"])
    if full_meta.get("author") and (overwrite_core or not ir.metadata.author):
        ir.metadata.author = normalize_text(full_meta["author"])
    if full_meta.get("subtitle") and (overwrite_core or not ir.metadata.subtitle):
        ir.metadata.subtitle = normalize_text(full_meta["subtitle"])
    if full_meta.get("publisher") and (overwrite_core or not ir.metadata.publisher):
        ir.metadata.publisher = normalize_text(full_meta["publisher"])
    if full_meta.get("year") and (overwrite_core or not ir.metadata.year):
        ir.metadata.year = normalize_text(full_meta["year"])
    if full_meta.get("series") and (overwrite_core or not ir.metadata.series):
        ir.metadata.series = normalize_text(full_meta["series"])
    if full_meta.get("description") and (overwrite_core or not ir.metadata.description):
        ir.metadata.description = normalize_text(full_meta["description"])
    if full_meta.get("language") and (overwrite_core or not ir.metadata.language):
        ir.metadata.language = normalize_text(full_meta["language"])

    if full_meta.get("author_sort") and (overwrite_core or not ir.metadata.author_sort):
        ir.metadata.author_sort = normalize_text(full_meta["author_sort"])
    elif ir.metadata.author and not ir.metadata.author_sort:
        ir.metadata.author_sort = format_author_sort(ir.metadata.author)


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
    albanian_diacritic_fix: bool = True,
    ocr_proofread: bool = False,
    page_range: str = "",
    metadata_override_json: str = "",
    pipeline_mode: str = "fast",
    figure_mode: str = "appendix",
    ui_mode: str = "custom",
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    force_all_mlx: bool = False,
    resume: bool = True,
) -> JobRecord:
    t0 = time.perf_counter()
    umode = (ui_mode or "custom").strip().lower()
    if umode not in ("default", "custom"):
        umode = "custom"
    pmode = (pipeline_mode or "fast").strip().lower()
    if pmode not in ("fast", "cognitive", "cascade"):
        pmode = "fast"
    fmode = "inline" if (figure_mode or "appendix").strip().lower() == "inline" else "appendix"
    fmt = output_format.lower().strip().lstrip(".")
    if fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported output format '{output_format}'. Choose from: {', '.join(SUPPORTED_OUTPUT_FORMATS)}"
        )

    suffix = Path(original_filename).suffix.lower()
    if suffix not in SUPPORTED_INPUT_EXTENSIONS:
        raise ValueError(f"Unsupported input file type '{suffix or 'unknown'}'.")

    custom_force_mlx = umode == "custom" and force_all_mlx and ocr_mode.lower() != "off"
    use_five_stage = (umode == "default" or pmode == "cascade" or custom_force_mlx) and suffix == ".pdf"

    active_run_id = run_id.strip() or uuid.uuid4().hex[:12]
    initial_engine = (
        "vision"
        if use_five_stage
        else (
            "digital"
            if ocr_mode.lower() == "off"
            else ("vision" if ocr_mode.lower() == "vision" else "mlx")
        )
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

        if use_five_stage:
            book_hash = compute_book_hash(file_bytes, page_range=page_range, max_pages=max_pages)
            cascade_out = run_five_stage_cascade(
                tmp_in,
                file_bytes,
                source_filename=normalize_text(original_filename),
                page_range=page_range,
                max_pages=max_pages,
                confidence_threshold=max(0.50, min(0.99, float(confidence_threshold))),
                force_all_mlx=custom_force_mlx,
                default_mode=umode == "default",
                albanian_fix=bool(albanian_diacritic_fix),
                enable_mlx=custom_force_mlx or ocr_mode.lower() not in ("vision", "off"),
                use_ollama=True,
                resume=bool(resume),
                on_stage_progress=lambda s_idx, s_lbl, cur, tot, det: progress_store.update_cascade_stage(
                    active_run_id,
                    stage_index=s_idx,
                    stage_label=s_lbl,
                    current=cur,
                    total=tot,
                    detail=det,
                    book_hash=book_hash,
                ),
                on_draft_ready=lambda txt: progress_store.set_draft(active_run_id, txt),
                on_metadata_ready=lambda meta: progress_store.set_stage3_metadata(active_run_id, meta),
                cancel_event=cancel_event,
            )
            ir = cascade_out["ir"]
            ir.figure_mode = fmode
            before_text = cascade_out["before_text"]
        else:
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

            ir = _call_ingest_file(
                tmp_in,
                ocr_callback=ocr_callback,
                ocr_enabled=ocr_enabled,
                progress_callback=_on_page_progress,
                cancel_event=cancel_event,
                max_pages=max_pages if max_pages > 0 else None,
                page_range=page_range,
                use_vision_boxes=(pmode == "cognitive" and ocr_enabled),
            )
            if cancel_event.is_set():
                raise ConversionCancelled("Conversion cancelled by user.")

            ir.figure_mode = fmode
            ir.ai_audit.mode = pmode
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

            if pmode == "cognitive":
                if clean_book_text:
                    ir = _call_clean_document(
                        ir,
                        enable_polish=mlx_polish,
                        albanian_fix=False,
                        ocr_proofread=False,
                    )
                progress_store.update(
                    active_run_id,
                    current_page=ir.metadata.page_count or 1,
                    total_pages=ir.metadata.page_count or 1,
                    stage="cognitive",
                    active_engine="cognitive",
                    fallback_pages=ir.clean_stats.ocr_fallback_pages,
                )
                ir = run_cognitive_pipeline(
                    ir,
                    pdf_path=tmp_in if suffix == ".pdf" else None,
                    enable_mlx_reread=(ocr_enabled and ocr_mode.lower() != "vision"),
                    use_ollama=True,
                    cancel_event=cancel_event,
                )
                if clean_book_text and albanian_diacritic_fix:
                    clean_albanian_document(ir, enabled=True)
            else:
                if clean_book_text:
                    ir = _call_clean_document(
                        ir,
                        enable_polish=mlx_polish,
                        albanian_fix=albanian_diacritic_fix,
                        ocr_proofread=ocr_proofread,
                    )

        ir.refresh_language()

        # Full Dublin Core / EPUB3 Metadata extraction (deterministic first, optional MLX fallback)
        rmode = (rename_mode or "off").strip().lower()
        use_mlx_rename = rmode in ("kindle", "custom") and ocr_mode.lower() == "mlx"
        full_meta = extract_full_book_metadata(
            ir,
            source_filename=original_filename,
            use_mlx_fallback=use_mlx_rename,
        )
        detected_author = full_meta.get("author", "")
        detected_title = full_meta.get("title", "")

        _apply_full_metadata_to_ir(
            ir,
            full_meta,
            overwrite_core=(rmode in ("kindle", "custom")),
        )

        # Optional user metadata overrides / strip_all applied BEFORE filename, cover & export
        override = _parse_metadata_override(metadata_override_json)
        stripped_all = bool(override.get("strip_all"))
        if stripped_all:
            strip_book_metadata(ir)
            detected_author = ""
            detected_title = ""
        elif override:
            old_author = ir.metadata.author
            for key in _EDITABLE_METADATA_FIELDS:
                if key in override and override[key] is not None:
                    setattr(ir.metadata, key, normalize_text(str(override[key])).strip())
            if "author" in override and override["author"] is not None:
                detected_author = ir.metadata.author
                explicit_sort = (
                    normalize_text(str(override["author_sort"])).strip()
                    if override.get("author_sort") is not None
                    else ""
                )
                if ir.metadata.author and (
                    not ir.metadata.author_sort or (ir.metadata.author != old_author and not explicit_sort)
                ):
                    ir.metadata.author_sort = format_author_sort(ir.metadata.author)
                elif not ir.metadata.author and not explicit_sort:
                    ir.metadata.author_sort = ""
            if "title" in override and override["title"] is not None:
                detected_title = ir.metadata.title

        if not stripped_all and not ir.metadata.title:
            ir.metadata.title = Path(original_filename).stem
        if not stripped_all and ir.metadata.author and not ir.metadata.author_sort:
            ir.metadata.author_sort = format_author_sort(ir.metadata.author)

        # Resolve target output filename (inline override > smart rename > source stem)
        effective_author = ir.metadata.author or detected_author
        effective_title = ir.metadata.title or detected_title
        cleaned_inline = normalize_text(custom_filename).strip()
        if cleaned_inline:
            target_stem = Path(cleaned_inline).stem if cleaned_inline.lower().endswith(f".{fmt}") else cleaned_inline
        elif rmode in ("kindle", "custom"):
            target_stem = format_smart_filename(
                effective_author if not stripped_all else "",
                effective_title if not stripped_all else "",
                mode=rmode,
                template=rename_template or "{Author} - {Title}",
                fallback_stem=Path(original_filename).stem,
            )
        else:
            target_stem = Path(original_filename).stem

        # Minimalist Swiss/Braun Auto-Cover generation for EPUB / PDF
        cover_preview_url: str | None = None
        cover_mode = (auto_cover or "off").strip().lower()
        normalized_cover_theme = "light" if (cover_theme or "dark").strip().lower() == "light" else "dark"
        should_generate_cover = fmt in ("epub", "pdf") and (
            cover_mode == "always"
            or (cover_mode == "missing" and not ir.has_existing_cover)
        )
        if should_generate_cover:
            cover_bytes = generate_minimal_cover(
                title=ir.metadata.title or target_stem,
                author=ir.metadata.author,
                theme=normalized_cover_theme,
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

        epub_validation: dict[str, Any] | None = None
        if fmt == "epub":
            epub_validation = _validate_epub_if_available(out_path)
            if isinstance(epub_validation, dict):
                ir.ai_audit.toc_links_verified = int(epub_validation.get("toc_links_verified", 0) or 0)
                ir.ai_audit.toc_links_total = int(epub_validation.get("toc_links_total", 0) or 0)
                if epub_validation.get("figures_verified"):
                    ir.ai_audit.figures_linked = max(
                        ir.ai_audit.figures_linked, int(epub_validation.get("figures_verified", 0) or 0)
                    )
        else:
            ir.ai_audit.figures_linked = len(ir.figures)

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
            epub_validation=epub_validation,
            ai_audit=ir.ai_audit.to_dict(),
            colophon=ir.colophon.to_dict() if ir.colophon else None,
            figure_mode=fmode,
            ir=ir,
            preserve_structure=preserve_structure,
            rename_mode=rmode,
            rename_template=rename_template or "{Author} - {Title}",
            auto_cover=cover_mode,
            cover_theme=normalized_cover_theme,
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
    ollama = await anyio.to_thread.run_sync(detect_ollama_status)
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
        "ollama_available": bool(ollama.get("available", False)),
        "ollama_model": ollama.get("model"),
        "ollama_models": ollama.get("models", []),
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


@app.get("/api/progress/{run_id}/draft")
async def get_conversion_draft(run_id: str) -> dict[str, Any]:
    return progress_store.get_draft(run_id)


@app.post("/api/checkpoint/status")
async def check_checkpoint_status(
    file: UploadFile = File(...),
    page_range: str = Form(""),
    max_pages: int = Form(0),
) -> dict[str, Any]:
    raw = await file.read()
    book_hash = compute_book_hash(raw, page_range=page_range, max_pages=max_pages)
    ckpt = CheckpointManager(book_hash)
    return ckpt.status_summary()


@app.post("/api/cancel/{run_id}")
async def cancel_conversion(run_id: str) -> dict[str, Any]:
    progress_store.cancel(run_id)
    return {"ok": True, "run_id": run_id, "status": "cancelling"}


@app.get("/api/prefs")
async def api_get_prefs() -> dict[str, Any]:
    return await anyio.to_thread.run_sync(load_prefs)


@app.post("/api/prefs")
async def api_update_prefs(req: PrefsUpdateRequest) -> dict[str, Any]:
    patch = req.model_dump(exclude_unset=True)
    cleaned_patch = {k: v for k, v in patch.items() if v is not None}
    return await anyio.to_thread.run_sync(update_prefs, cleaned_patch)


@app.post("/api/metadata/extract")
async def api_extract_metadata(
    job_id: str = Form(""),
    file: UploadFile | None = File(None),
) -> dict[str, Any]:
    clean_job_id = job_id.strip()
    if clean_job_id:
        record = job_store.get(clean_job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found.")

        def _from_job() -> dict[str, str]:
            if record.ir is not None:
                return extract_full_book_metadata(record.ir, source_filename=record.filename)
            raw_meta = record.metadata or {}
            author = normalize_text(str(raw_meta.get("author") or "")).strip()
            author_sort = normalize_text(str(raw_meta.get("author_sort") or "")).strip() or format_author_sort(author)
            return {
                "title": normalize_text(str(raw_meta.get("title") or "")).strip(),
                "subtitle": normalize_text(str(raw_meta.get("subtitle") or "")).strip(),
                "author": author,
                "author_sort": author_sort,
                "language": normalize_text(str(raw_meta.get("language") or "en")).strip() or "en",
                "publisher": normalize_text(str(raw_meta.get("publisher") or "")).strip(),
                "year": normalize_text(str(raw_meta.get("year") or "")).strip(),
                "series": normalize_text(str(raw_meta.get("series") or "")).strip(),
                "description": normalize_text(str(raw_meta.get("description") or "")).strip(),
            }

        meta = await anyio.to_thread.run_sync(_from_job)
        return {"metadata": meta}

    if file is not None:
        raw = await file.read()
        filename = normalize_text(file.filename or "document.txt")
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_INPUT_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported input file type '{suffix or 'unknown'}'.",
            )

        def _from_upload() -> dict[str, str]:
            tmp_in: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
                    handle.write(raw)
                    tmp_in = Path(handle.name)
                ir = _call_ingest_file(
                    tmp_in,
                    ocr_callback=None,
                    ocr_enabled=False,
                    max_pages=8,
                )
                ir.metadata.source_filename = filename
                ir.refresh_language()
                return extract_full_book_metadata(ir, source_filename=filename)
            finally:
                if tmp_in is not None:
                    tmp_in.unlink(missing_ok=True)

        try:
            meta = await anyio.to_thread.run_sync(_from_upload)
            return {"metadata": meta}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Metadata extraction failed: {exc}") from exc

    raise HTTPException(status_code=400, detail="Provide either job_id or file.")


@app.post("/api/metadata/apply")
async def api_apply_metadata(req: MetadataApplyRequest) -> dict[str, Any]:
    record = job_store.get(req.job_id.strip())
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if record.ir is None:
        raise HTTPException(
            status_code=409,
            detail="Job document is no longer cached in memory; please re-convert the file.",
        )

    action = (req.action or "apply").strip().lower()
    if action not in ("apply", "strip", "regenerate"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported metadata action '{req.action}'. Choose from: apply, strip, regenerate.",
        )

    def _apply_and_reexport() -> dict[str, Any]:
        ir: DocumentIR = record.ir

        if action == "strip":
            strip_book_metadata(ir)
            record.detected_author = ""
            record.detected_title = ""
        elif action == "regenerate":
            fresh = extract_full_book_metadata(ir, source_filename=record.filename)
            for key in _EDITABLE_METADATA_FIELDS:
                setattr(ir.metadata, key, normalize_text(fresh.get(key, "")))
            record.detected_author = ir.metadata.author
            record.detected_title = ir.metadata.title
        else:
            edits = req.metadata or {}
            old_author = ir.metadata.author
            for key in _EDITABLE_METADATA_FIELDS:
                if key in edits and edits[key] is not None:
                    setattr(ir.metadata, key, normalize_text(str(edits[key])).strip())
            new_author = ir.metadata.author
            explicit_sort = (
                normalize_text(str(edits["author_sort"])).strip()
                if "author_sort" in edits and edits["author_sort"] is not None
                else ""
            )
            if new_author and (
                not ir.metadata.author_sort or (new_author != old_author and not explicit_sort)
            ):
                ir.metadata.author_sort = format_author_sort(new_author)
            elif not new_author and "author" in edits and not explicit_sort:
                ir.metadata.author_sort = ""
            record.detected_author = ir.metadata.author
            record.detected_title = ir.metadata.title

        # Update output filename if Smart Rename is active and title/author exist.
        if record.rename_mode in ("kindle", "custom") and (ir.metadata.title or ir.metadata.author):
            new_stem = format_smart_filename(
                ir.metadata.author,
                ir.metadata.title,
                mode=record.rename_mode,
                template=record.rename_template or "{Author} - {Title}",
                fallback_stem=Path(record.filename).stem,
            )
            desired_name = f"{new_stem}.{record.output_format}"
            if desired_name != record.output_filename:
                out_dir = record.output_path.parent
                new_path = allocate_output_path(desired_name, record.output_format, output_dir=out_dir)
                old_path = record.output_path
                if old_path.exists() and old_path != new_path:
                    old_path.unlink(missing_ok=True)
                record.output_path = new_path
                record.output_filename = new_path.name
                record.smart_filename = new_path.name
                job_store.register_allowed_path(new_path)

        # Refresh minimalist Swiss/Braun Auto-Cover if active or previously generated.
        should_refresh_cover = (
            record.output_format in ("epub", "pdf")
            and req.regenerate_cover
            and (record.auto_cover != "off" or record.cover_preview_data_url is not None)
        )
        if should_refresh_cover:
            cover_bytes = generate_minimal_cover(
                title=ir.metadata.title or Path(record.output_filename).stem,
                author=ir.metadata.author,
                theme="light" if record.cover_theme == "light" else "dark",
                output_format="png",
            )
            ir.cover_bytes = cover_bytes
            ir.cover_mime = "image/png"
            record.cover_preview_data_url = generate_cover_thumbnail_data_url(cover_bytes, width=160)

        # Instant re-export to disk without re-running OCR!
        export_document(
            ir,
            record.output_format,
            record.output_path,
            preserve_structure=record.preserve_structure,
        )
        job_store.register_allowed_path(record.output_path)

        if record.output_format == "epub":
            record.epub_validation = _validate_epub_if_available(record.output_path)

        record.metadata = ir.metadata.to_dict()
        return record.to_response()

    try:
        return await anyio.to_thread.run_sync(_apply_and_reexport)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Metadata apply failed: {exc}") from exc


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
    albanian_diacritic_fix: bool = Form(True),
    ocr_proofread: bool = Form(False),
    page_range: str = Form(""),
    metadata_override_json: str = Form(""),
    pipeline_mode: str = Form("fast"),
    figure_mode: str = Form("appendix"),
    ui_mode: str = Form("custom"),
    confidence_threshold: float = Form(DEFAULT_CONFIDENCE_THRESHOLD),
    force_all_mlx: bool = Form(False),
    resume: bool = Form(True),
) -> dict[str, Any]:
    raw = await file.read()
    filename = file.filename or "document.txt"
    try:
        record = await anyio.to_thread.run_sync(
            lambda: _run_conversion_sync(
                raw,
                filename,
                output_format,
                clean_book_text,
                ocr_mode,
                preserve_structure,
                mlx_polish,
                rename_mode=rename_mode,
                rename_template=rename_template,
                custom_filename=custom_filename,
                auto_cover=auto_cover,
                cover_theme=cover_theme,
                run_id=run_id,
                book_index=book_index,
                total_books=total_books,
                max_pages=max_pages,
                albanian_diacritic_fix=albanian_diacritic_fix,
                ocr_proofread=ocr_proofread,
                page_range=page_range,
                metadata_override_json=metadata_override_json,
                pipeline_mode=pipeline_mode,
                figure_mode=figure_mode,
                ui_mode=ui_mode,
                confidence_threshold=confidence_threshold,
                force_all_mlx=force_all_mlx,
                resume=resume,
            )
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
    albanian_diacritic_fix: bool = Form(True),
    ocr_proofread: bool = Form(False),
    page_range: str = Form(""),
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
                rename_mode=rename_mode,
                rename_template=rename_template,
                custom_filename=inline_name,
                auto_cover=auto_cover,
                cover_theme=cover_theme,
                albanian_diacritic_fix=albanian_diacritic_fix,
                ocr_proofread=ocr_proofread,
                page_range=page_range,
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
