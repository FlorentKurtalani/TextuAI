"""AI Smart Rename & Minimalist Swiss/Braun Cover Generator for TextuAI."""

from __future__ import annotations

from backend.metadata.cover import (
    BRAND_ACCENTS,
    COVER_HEIGHT,
    COVER_WIDTH,
    generate_cover_thumbnail_data_url,
    generate_minimal_cover,
)
from backend.metadata.rename import (
    MESSY_FILENAME_RE,
    extract_author_title,
    extract_full_book_metadata,
    format_author_sort,
    format_smart_filename,
    is_messy_stem,
    make_file_as,
    sanitize_filename_part,
    strip_book_metadata,
)

__all__ = [
    "BRAND_ACCENTS",
    "COVER_HEIGHT",
    "COVER_WIDTH",
    "MESSY_FILENAME_RE",
    "extract_author_title",
    "extract_full_book_metadata",
    "format_author_sort",
    "format_smart_filename",
    "generate_cover_thumbnail_data_url",
    "generate_minimal_cover",
    "is_messy_stem",
    "make_file_as",
    "sanitize_filename_part",
    "strip_book_metadata",
]
