"""Book & PDF body-text cleaner module (Pass 1 spatial + Pass 2 polish)."""

from __future__ import annotations

from backend.cleaner.polish import polish_document
from backend.cleaner.spatial import clean_document_spatial
from backend.ir import DocumentIR


def clean_document(ir: DocumentIR, enable_polish: bool = False) -> DocumentIR:
    """Run Pass 1 spatial/frequency book cleaning and Pass 2 polish on ``ir``."""
    clean_document_spatial(ir)
    polish_document(ir, use_mlx=enable_polish)
    return ir


__all__ = [
    "clean_document",
    "clean_document_spatial",
    "polish_document",
]
