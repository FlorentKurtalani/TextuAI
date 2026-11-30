"""Core deterministic cleaner entrypoint (`core/clean/__init__.py`)."""

from __future__ import annotations

from core.clean.albanian import apply_albanian_hygiene, dehyphenate_text, fix_albanian_diacritics
from core.clean.margins import strip_margins
from core.clean.reflow import reflow_and_structure
from core.ir import DocumentIR


def clean_document(
    doc: DocumentIR,
    *,
    clean_book_text: bool = True,
    albanian_fix: bool = True,
) -> DocumentIR:
    """Single authoritative deterministic Core cleaning pipeline."""
    if not clean_book_text:
        return doc
    strip_margins(doc)
    reflow_and_structure(doc)
    apply_albanian_hygiene(doc, albanian_fix=albanian_fix)
    doc.refresh_language()
    return doc


__all__ = [
    "apply_albanian_hygiene",
    "clean_document",
    "dehyphenate_text",
    "fix_albanian_diacritics",
    "reflow_and_structure",
    "strip_margins",
]
