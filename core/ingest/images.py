"""Core image ingestion (`.png`, `.jpg`, `.heic`, `.tiff`, `.webp`) via native Apple Vision OCR."""

from __future__ import annotations

from pathlib import Path

from core.ir import Block, DocumentIR, Metadata
from core.vision_ocr import ocr_image_lines


def ingest_image(path: Path, *, ocr_enabled: bool = True) -> DocumentIR:
    ir = DocumentIR(
        metadata=Metadata(
            source_format=path.suffix.lower().lstrip("."),
            source_filename=path.name,
            page_count=1,
        )
    )
    if not ocr_enabled:
        return ir
    lines, rot_fixed = ocr_image_lines(path)
    ir.stats.ocr_pages = 1
    if rot_fixed:
        ir.stats.rotated_pages_fixed = 1
    ir.metadata.ocr_engine = "vision"
    for vl in lines:
        ir.blocks.append(
            Block(
                kind="paragraph",
                text=vl.text,
                page=1,
                bbox=vl.bbox,
                font_size=round((vl.bbox[3] - vl.bbox[1]) * 600.0, 2),
                is_ocr=True,
                confidence=vl.confidence,
            )
        )
    ir.refresh_language()
    return ir


__all__ = ["ingest_image"]
