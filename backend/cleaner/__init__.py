"""Book & PDF body-text cleaner module (Pass 1 spatial + Albanian + footnotes + Pass 2 polish)."""

from __future__ import annotations

from backend.cleaner.albanian import clean_albanian_document, normalize_albanian_diacritics
from backend.cleaner.footnotes import extract_and_link_footnotes
from backend.cleaner.polish import polish_document, proofread_ocr_document
from backend.cleaner.spatial import clean_document_spatial
from backend.ir import DocumentIR


def clean_document(
    ir: DocumentIR,
    enable_polish: bool = False,
    *,
    albanian_fix: bool = True,
    ocr_proofread: bool = False,
) -> DocumentIR:
    """Run Pass 1 spatial/frequency book cleaning, Albanian normalization, Pass 2 polish, and optional OCR proofreading."""
    clean_document_spatial(ir, albanian_fix=albanian_fix)
    polish_document(ir, use_mlx=enable_polish)
    if ocr_proofread:
        proofread_ocr_document(ir, enabled=True)
    return ir


__all__ = [
    "clean_albanian_document",
    "clean_document",
    "clean_document_spatial",
    "extract_and_link_footnotes",
    "normalize_albanian_diacritics",
    "polish_document",
    "proofread_ocr_document",
]
