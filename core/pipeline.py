"""TextuAI v3.0 Single Linear Core Pipeline (`core/pipeline.py`).

Flow: `Ingest -> [pre_clean plugins] -> Deterministic Clean -> [post_clean plugins] -> Export -> [post_export plugins]`.
Zero AI dependencies required.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from core.clean import clean_document
from core.export import export_document
from core.ingest import ingest_file
from core.ir import DocumentIR
from plugins.base import TextuPlugin, run_plugins


@dataclass
class CoreConversionResult:
    doc: DocumentIR
    before_text: str
    after_text: str
    output_path: Path | None
    elapsed_ms: int


def convert_file(
    input_path: Path,
    *,
    source_filename: str | None = None,
    output_format: str = "md",
    output_path: Path | None = None,
    ocr_enabled: bool = True,
    clean_book_text: bool = True,
    albanian_fix: bool = True,
    preserve_structure: bool = True,
    page_range: str | None = None,
    max_pages: int | None = None,
    plugins: Sequence[TextuPlugin] | None = None,
    plugin_configs: dict[str, dict[str, Any]] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> CoreConversionResult:
    """Execute the untouchable Core linear pipeline with optional fault-isolated plugins."""
    t0 = time.perf_counter()

    doc = ingest_file(
        Path(input_path),
        ocr_enabled=ocr_enabled,
        page_range=page_range,
        max_pages=max_pages,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
    if source_filename:
        doc.metadata.source_filename = source_filename
    before_text = doc.snapshot_raw()

    doc = run_plugins(doc, "pre_clean", plugins, plugin_configs)
    doc = clean_document(doc, clean_book_text=clean_book_text, albanian_fix=albanian_fix)
    doc = run_plugins(doc, "post_clean", plugins, plugin_configs)

    after_text = (
        doc.to_plain_text(preserve_structure=preserve_structure)
        if output_format.lower().strip().lstrip(".") == "txt"
        else doc.to_markdown(preserve_structure=preserve_structure)
    )

    exported: Path | None = None
    if output_path is not None:
        exported = export_document(doc, output_format, Path(output_path), preserve_structure=preserve_structure)
        doc.extensions["_output_path"] = str(exported)
        doc = run_plugins(doc, "post_export", plugins, plugin_configs)

    return CoreConversionResult(
        doc=doc,
        before_text=before_text,
        after_text=after_text,
        output_path=exported,
        elapsed_ms=int((time.perf_counter() - t0) * 1000),
    )


__all__ = ["CoreConversionResult", "convert_file"]
