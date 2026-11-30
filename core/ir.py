"""TextuAI v3.0 Core Intermediate Representation (`core/ir.py`).

Zero AI dependencies. Strict UTF-8 NFC normalization (preserving Albanian `ë`, `ç`, `Ë`, `Ç`).
Plugins attach optional payloads strictly inside `doc.extensions[plugin_id]`, keeping Core immutable.
"""

from __future__ import annotations

import copy
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal

BlockKind = Literal[
    "heading",
    "paragraph",
    "footnote",
    "list_item",
    "ordered_list_item",
    "blockquote",
    "code",
    "hr",
    "scene_heading",
    "action",
    "character",
    "dialogue",
    "parenthetical",
    "transition",
]

_SQ_STOPWORDS = frozenset(
    {
        "dhe", "është", "një", "për", "në", "të", "me", "nga", "që", "por",
        "ose", "nuk", "këtë", "atë", "si", "më", "edhe", "çdo", "shumë", "njerëz",
    }
)
_EN_STOPWORDS = frozenset(
    {
        "the", "and", "that", "with", "for", "from", "this", "have", "were",
        "which", "their", "about", "would", "there", "could", "other", "these",
    }
)


class ConversionCancelled(RuntimeError):
    """Raised when a conversion is cancelled cooperatively via `cancel_event`."""


def normalize_text(text: str) -> str:
    """Normalize text to strict UTF-8 NFC without dropping Albanian diacritics."""
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    return unicodedata.normalize("NFC", s)


def detect_language(text: str) -> str:
    """Fast deterministic Albanian (`sq`) / English (`en`) / `bilingual` detector."""
    sample = normalize_text(text).lower()
    if not sample.strip():
        return "en"
    words = re.findall(r"[a-zëç]+", sample)
    if not words:
        return "en"
    sq_hits = sum(1 for w in words if w in _SQ_STOPWORDS) + sample.count("ë") + sample.count("ç")
    en_hits = sum(1 for w in words if w in _EN_STOPWORDS)
    if sq_hits >= 4 and en_hits >= 4 and min(sq_hits, en_hits) / max(1, max(sq_hits, en_hits)) >= 0.35:
        return "bilingual"
    return "sq" if sq_hits >= en_hits else "en"


@dataclass
class Block:
    """Atomic document block with optional normalized `[x0, y0, x1, y1]` (0..1) page geometry."""

    kind: BlockKind = "paragraph"
    text: str = ""
    level: int = 0
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None  # normalized 0..1 [x0, y0, x1, y1]
    font_size: float | None = None
    is_bold: bool = False
    is_ocr: bool = False
    confidence: float = 1.0

    def __post_init__(self) -> None:
        self.text = normalize_text(self.text)


@dataclass
class Metadata:
    source_format: str = ""
    source_filename: str = ""
    title: str = ""
    subtitle: str = ""
    author: str = ""
    author_sort: str = ""
    translator: str = ""
    editor: str = ""
    publisher: str = ""
    year: str = ""
    series: str = ""
    description: str = ""
    language: str = "en"
    page_count: int = 0
    is_screenplay: bool = False
    ocr_engine: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_format": self.source_format,
            "source_filename": self.source_filename,
            "title": self.title,
            "subtitle": self.subtitle,
            "author": self.author,
            "author_sort": self.author_sort,
            "translator": self.translator,
            "editor": self.editor,
            "publisher": self.publisher,
            "year": self.year,
            "series": self.series,
            "description": self.description,
            "language": self.language,
            "page_count": self.page_count,
            "is_screenplay": self.is_screenplay,
            "ocr_engine": self.ocr_engine,
        }


@dataclass
class CleanStats:
    headers_removed: int = 0
    footers_removed: int = 0
    page_numbers_removed: int = 0
    hyphens_rejoined: int = 0
    paragraphs_repaired: int = 0
    headings_detected: int = 0
    footnotes_isolated: int = 0
    diacritics_fixed: int = 0
    ocr_pages: int = 0
    rotated_pages_fixed: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "headers_removed": self.headers_removed,
            "footers_removed": self.footers_removed,
            "page_numbers_removed": self.page_numbers_removed,
            "hyphens_rejoined": self.hyphens_rejoined,
            "paragraphs_repaired": self.paragraphs_repaired,
            "headings_detected": self.headings_detected,
            "footnotes_isolated": self.footnotes_isolated,
            "diacritics_fixed": self.diacritics_fixed,
            "ocr_pages": self.ocr_pages,
            "rotated_pages_fixed": self.rotated_pages_fixed,
        }


@dataclass
class DocumentIR:
    """Minimal, self-contained Core document AST."""

    metadata: Metadata = field(default_factory=Metadata)
    blocks: list[Block] = field(default_factory=list)
    footnotes: list[Block] = field(default_factory=list)
    stats: CleanStats = field(default_factory=CleanStats)
    extensions: dict[str, Any] = field(default_factory=dict)

    def clone(self) -> DocumentIR:
        return copy.deepcopy(self)

    def refresh_language(self) -> str:
        sample = "\n".join(b.text for b in self.blocks[:120] if b.text)
        if sample.strip():
            self.metadata.language = detect_language(sample)
        return self.metadata.language

    def snapshot_raw(self) -> str:
        return normalize_text("\n\n".join(b.text for b in self.blocks if b.text.strip())).strip()

    def to_markdown(self, *, preserve_structure: bool = True) -> str:
        parts: list[str] = []
        for blk in self.blocks:
            txt = blk.text.strip()
            if not txt and blk.kind != "hr":
                continue
            if not preserve_structure:
                parts.append(txt)
                continue
            if blk.kind == "heading":
                lvl = max(1, min(6, blk.level or 2))
                parts.append(f"{'#' * lvl} {txt}")
            elif blk.kind == "footnote":
                parts.append(txt if txt.startswith("[^") else f"> {txt}")
            elif blk.kind == "list_item":
                parts.append(txt if txt.startswith(("-", "*", "•")) else f"- {txt}")
            elif blk.kind == "ordered_list_item":
                parts.append(txt)
            elif blk.kind == "blockquote":
                parts.append("\n".join(f"> {ln}" for ln in txt.splitlines()))
            elif blk.kind == "code":
                parts.append(f"```\n{txt}\n```")
            elif blk.kind == "hr":
                parts.append("---")
            else:
                parts.append(txt)

        if self.footnotes:
            fn_lines = [f.text.strip() for f in self.footnotes if f.text.strip()]
            if fn_lines:
                parts.append("\n".join(fn_lines))

        return normalize_text("\n\n".join(parts)).strip()

    def to_plain_text(self, *, preserve_structure: bool = True) -> str:
        parts = [b.text.strip() for b in self.blocks if b.text.strip()]
        if self.footnotes:
            parts.extend(f.text.strip() for f in self.footnotes if f.text.strip())
        return normalize_text("\n\n".join(parts)).strip()


__all__ = [
    "Block",
    "BlockKind",
    "CleanStats",
    "ConversionCancelled",
    "DocumentIR",
    "Metadata",
    "detect_language",
    "normalize_text",
]
