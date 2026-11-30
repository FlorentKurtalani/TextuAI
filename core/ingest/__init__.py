"""Core format ingestion dispatcher (`core/ingest/__init__.py`)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from core.ingest.ebooks import ingest_epub, ingest_mobi
from core.ingest.images import ingest_image
from core.ingest.pdf import ingest_pdf
from core.ingest.text_docs import ingest_fdx, ingest_md, ingest_rtf, ingest_txt
from core.ir import DocumentIR

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".heic", ".heif", ".tif", ".tiff", ".webp"})
SUPPORTED_INPUT_EXTENSIONS = frozenset(
    {".pdf", ".epub", ".mobi", ".azw3", ".rtf", ".txt", ".md", ".markdown", ".fdx"} | IMAGE_EXTENSIONS
)


def ingest_file(
    path: Path,
    *,
    ocr_enabled: bool = True,
    page_range: str | None = None,
    max_pages: int | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> DocumentIR:
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED_INPUT_EXTENSIONS:
        raise ValueError(f"Unsupported input format '{ext or 'unknown'}'.")
    if ext == ".pdf":
        return ingest_pdf(
            p,
            ocr_enabled=ocr_enabled,
            page_range=page_range,
            max_pages=max_pages,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
    if ext == ".epub":
        return ingest_epub(p)
    if ext in (".mobi", ".azw3"):
        return ingest_mobi(p)
    if ext == ".rtf":
        return ingest_rtf(p)
    if ext == ".txt":
        return ingest_txt(p)
    if ext in (".md", ".markdown"):
        return ingest_md(p)
    if ext == ".fdx":
        return ingest_fdx(p)
    return ingest_image(p, ocr_enabled=ocr_enabled)


__all__ = [
    "IMAGE_EXTENSIONS",
    "SUPPORTED_INPUT_EXTENSIONS",
    "ingest_file",
]
