"""Shared Intermediate Representation (IR) for TextuAI.

Every input format parses into `DocumentIR`, every cleaner pass operates on `DocumentIR`,
and all 5 output exporters (.txt, .md, .pdf, .epub, .rtf) render from `DocumentIR`.
All text is strictly UTF-8 NFC normalized to preserve Albanian diacritics (ë, ç, Ë, Ç).
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any


def normalize_text(text: str) -> str:
    """Normalize text to UTF-8 NFC with clean LF newlines, preserving Albanian ë/ç/Ë/Ç."""
    if not text:
        return ""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", cleaned)


def detect_language(text: str) -> str:
    """Detect whether text is primarily Albanian ('sq'), English ('en'), or 'bilingual'."""
    sample = normalize_text(text).lower()
    if not sample.strip():
        return "en"
    sq_diacritics = sum(sample.count(ch) for ch in ("ë", "ç"))
    sq_words = len(re.findall(r"\b(dhe|për|në|të|është|nga|një|me|që|çdo|janë|këtë)\b", sample))
    en_words = len(re.findall(r"\b(the|and|for|with|that|this|from|have|were|been|which)\b", sample))
    sq_score = sq_diacritics * 2 + sq_words * 3
    en_score = en_words * 3
    if sq_score >= 6 and en_score >= 6:
        return "bilingual"
    if sq_score > en_score:
        return "sq"
    return "en"


@dataclass
class TextBlock:
    """A single semantic block within a document."""

    kind: str = "paragraph"
    # Kinds: heading, paragraph, list_item, blockquote, code, hr,
    #        scene_heading, action, character, parenthetical, dialogue, transition
    text: str = ""
    level: int = 0
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    page_width: float | None = None
    page_height: float | None = None
    font_size: float | None = None
    is_bold: bool = False
    is_ocr: bool = False

    def __post_init__(self) -> None:
        self.text = normalize_text(self.text)


@dataclass
class CleanStats:
    """Exact counters reported in the Before / After preview."""

    headers_removed: int = 0
    footers_removed: int = 0
    page_numbers_removed: int = 0
    hyphens_joined: int = 0
    paragraphs_repaired: int = 0
    ocr_pages: int = 0
    ocr_embedded_images: int = 0
    mlx_polished: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentMetadata:
    """Document-level metadata preserved across formats."""

    title: str = ""
    author: str = ""
    language: str = "en"
    source_format: str = ""
    source_filename: str = ""
    page_count: int = 0
    is_screenplay: bool = False
    ocr_engine_used: str = "none"

    def __post_init__(self) -> None:
        self.title = normalize_text(self.title)
        self.author = normalize_text(self.author)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentIR:
    """Unified Intermediate Representation shared across ingest, cleaner, OCR, and export."""

    metadata: DocumentMetadata = field(default_factory=DocumentMetadata)
    blocks: list[TextBlock] = field(default_factory=list)
    raw_markdown: str = ""
    clean_stats: CleanStats = field(default_factory=CleanStats)

    def refresh_language(self) -> str:
        combined = "\n".join(b.text for b in self.blocks[:80] if b.text)
        self.metadata.language = detect_language(combined)
        return self.metadata.language

    def snapshot_raw(self) -> str:
        """Capture the pre-cleaning Markdown representation if not already captured."""
        if not self.raw_markdown:
            self.raw_markdown = self.to_markdown(preserve_structure=True)
        return self.raw_markdown

    def to_markdown(self, preserve_structure: bool = True) -> str:
        """Render the IR to clean UTF-8 NFC Markdown."""
        out: list[str] = []
        for blk in self.blocks:
            txt = blk.text.strip()
            if blk.kind == "hr":
                if preserve_structure:
                    out.append("---")
                continue
            if not txt:
                continue

            if not preserve_structure:
                out.append(txt)
                continue

            kind = blk.kind
            if kind == "heading":
                lvl = max(1, min(6, blk.level or 1))
                out.append(f"{'#' * lvl} {txt}")
            elif kind == "list_item":
                if txt.startswith(("- ", "* ", "• ")):
                    out.append(f"- {txt[2:].strip()}")
                else:
                    out.append(f"- {txt}")
            elif kind == "blockquote":
                lines = [f"> {line}" for line in txt.splitlines()]
                out.append("\n".join(lines))
            elif kind == "code":
                out.append(f"```\n{txt}\n```")
            elif kind == "scene_heading":
                out.append(f"### {txt.upper()}")
            elif kind == "character":
                out.append(f"**{txt.upper()}**")
            elif kind == "parenthetical":
                out.append(f"*{txt}*")
            elif kind == "dialogue":
                lines = [f"> {line}" for line in txt.splitlines()]
                out.append("\n".join(lines))
            elif kind == "transition":
                out.append(f"*{txt.upper()}*")
            else:
                out.append(txt)

        return normalize_text("\n\n".join(out).strip() + ("\n" if out else ""))

    def to_plain_text(self, preserve_structure: bool = True) -> str:
        """Render the IR to clean UTF-8 NFC plain text."""
        out: list[str] = []
        for blk in self.blocks:
            txt = blk.text.strip()
            if blk.kind == "hr":
                if preserve_structure:
                    out.append("—" * 24)
                continue
            if not txt:
                continue

            if not preserve_structure:
                out.append(txt)
                continue

            kind = blk.kind
            if kind == "scene_heading":
                out.append(txt.upper())
            elif kind == "character":
                out.append(f"          {txt.upper()}")
            elif kind == "parenthetical":
                out.append(f"       {txt}")
            elif kind == "dialogue":
                indented = "\n".join(f"    {line}" for line in txt.splitlines())
                out.append(indented)
            elif kind == "transition":
                out.append(f"                              {txt.upper()}")
            elif kind == "list_item":
                clean_item = txt[2:].strip() if txt.startswith(("- ", "* ", "• ")) else txt
                out.append(f"• {clean_item}")
            else:
                out.append(txt)

        return normalize_text("\n\n".join(out).strip() + ("\n" if out else ""))

    def to_html_body(self, preserve_structure: bool = True) -> str:
        """Render clean semantic HTML5 body fragment for PDF, EPUB, and RTF exporters."""
        parts: list[str] = []
        in_list = False

        def close_list() -> None:
            nonlocal in_list
            if in_list:
                parts.append("</ul>")
                in_list = False

        for blk in self.blocks:
            txt = blk.text.strip()
            if blk.kind == "hr":
                close_list()
                if preserve_structure:
                    parts.append("<hr />")
                continue
            if not txt:
                continue

            escaped = html.escape(txt).replace("\n", "<br />")

            if not preserve_structure:
                close_list()
                parts.append(f"<p>{escaped}</p>")
                continue

            kind = blk.kind
            if kind == "list_item":
                if not in_list:
                    parts.append("<ul>")
                    in_list = True
                clean_item = txt[2:].strip() if txt.startswith(("- ", "* ", "• ")) else txt
                parts.append(f"<li>{html.escape(clean_item)}</li>")
                continue

            close_list()
            if kind == "heading":
                lvl = max(1, min(6, blk.level or 1))
                parts.append(f"<h{lvl}>{escaped}</h{lvl}>")
            elif kind == "blockquote":
                parts.append(f"<blockquote><p>{escaped}</p></blockquote>")
            elif kind == "code":
                parts.append(f"<pre><code>{html.escape(txt)}</code></pre>")
            elif kind == "scene_heading":
                parts.append(f'<h3 class="scene-heading">{html.escape(txt.upper())}</h3>')
            elif kind == "action":
                parts.append(f'<p class="action">{escaped}</p>')
            elif kind == "character":
                parts.append(f'<p class="character">{html.escape(txt.upper())}</p>')
            elif kind == "parenthetical":
                parts.append(f'<p class="parenthetical">{escaped}</p>')
            elif kind == "dialogue":
                parts.append(f'<p class="dialogue">{escaped}</p>')
            elif kind == "transition":
                parts.append(f'<p class="transition">{html.escape(txt.upper())}</p>')
            else:
                parts.append(f"<p>{escaped}</p>")

        close_list()
        return normalize_text("\n".join(parts))

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "clean_stats": self.clean_stats.to_dict(),
            "block_count": len(self.blocks),
        }
