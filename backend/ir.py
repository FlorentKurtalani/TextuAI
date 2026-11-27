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

_FN_REF_RE = re.compile(r"\[\^([A-Za-z0-9_-]+)\]")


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
class Footnote:
    """An isolated footnote extracted out of the main reading flow."""

    id: str
    marker: str
    text: str
    page: int | None = None
    chapter_index: int = 0

    def __post_init__(self) -> None:
        self.id = normalize_text(self.id).strip()
        self.marker = normalize_text(self.marker).strip()
        self.text = normalize_text(self.text).strip()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConversionCancelled(Exception):
    """Raised immediately when a user cancels an active conversion/batch run."""


@dataclass
class CleanStats:
    """Exact counters reported in the Before / After preview."""

    headers_removed: int = 0
    footers_removed: int = 0
    page_numbers_removed: int = 0
    hyphens_joined: int = 0
    paragraphs_repaired: int = 0
    headings_detected: int = 0
    footnotes_isolated: int = 0
    cross_page_joins: int = 0
    ocr_pages: int = 0
    ocr_embedded_images: int = 0
    ocr_fallback_pages: int = 0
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


def _notes_heading_label(language: str) -> str:
    if language == "sq":
        return "Shënime"
    if language == "bilingual":
        return "Shënime / Notes"
    return "Notes"


def _render_inline_html(text: str, *, epub_mode: bool, known_fn_ids: set[str]) -> str:
    """Escape HTML and convert canonical `[^id]` footnote markers into clickable links."""
    escaped = html.escape(text).replace("\n", "<br />")
    if not known_fn_ids or "[^" not in escaped:
        return escaped

    def _replace(match: re.Match[str]) -> str:
        fid = match.group(1)
        if fid not in known_fn_ids:
            return match.group(0)
        safe_id = html.escape(fid)
        if epub_mode:
            return (
                f'<a epub:type="noteref" role="doc-noteref" '
                f'id="fnref-{safe_id}" href="#fn-{safe_id}" class="noteref">'
                f"<sup>{safe_id}</sup></a>"
            )
        return f'<sup class="fn-ref">[{safe_id}]</sup>'

    return _FN_REF_RE.sub(_replace, escaped)


def _render_inline_plain(text: str, known_fn_ids: set[str]) -> str:
    """Convert canonical `[^id]` markers into clean `[id]` references for plain text."""
    if not known_fn_ids or "[^" not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        fid = match.group(1)
        if fid not in known_fn_ids:
            return match.group(0)
        return f"[{fid}]"

    return _FN_REF_RE.sub(_replace, text)


@dataclass
class DocumentIR:
    """Unified Intermediate Representation shared across ingest, cleaner, OCR, and export."""

    metadata: DocumentMetadata = field(default_factory=DocumentMetadata)
    blocks: list[TextBlock] = field(default_factory=list)
    footnotes: list[Footnote] = field(default_factory=list)
    page_separator_ys: dict[int, list[float]] = field(default_factory=dict)
    cover_bytes: bytes | None = None
    cover_mime: str = "image/png"
    has_existing_cover: bool = False
    raw_markdown: str = ""
    clean_stats: CleanStats = field(default_factory=CleanStats)

    def refresh_language(self) -> str:
        combined = "\n".join(b.text for b in self.blocks[:80] if b.text)
        if self.footnotes:
            combined += "\n" + "\n".join(f.text for f in self.footnotes[:20] if f.text)
        self.metadata.language = detect_language(combined)
        return self.metadata.language

    def snapshot_raw(self) -> str:
        """Capture the pre-cleaning Markdown representation if not already captured."""
        if not self.raw_markdown:
            self.raw_markdown = self.to_markdown(preserve_structure=True)
        return self.raw_markdown

    def to_markdown(self, preserve_structure: bool = True) -> str:
        """Render the IR to clean UTF-8 NFC Markdown with standard `[^n]` footnotes."""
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

        if self.footnotes:
            fn_lines = [f"[^{fn.id}]: {fn.text}" for fn in self.footnotes if fn.text]
            if fn_lines:
                out.append("\n".join(fn_lines))

        return normalize_text("\n\n".join(out).strip() + ("\n" if out else ""))

    def to_plain_text(self, preserve_structure: bool = True) -> str:
        """Render the IR to clean UTF-8 NFC plain text with a dedicated Notes section."""
        known_fn_ids = {fn.id for fn in self.footnotes}
        out: list[str] = []
        for blk in self.blocks:
            txt = _render_inline_plain(blk.text.strip(), known_fn_ids)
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

        if self.footnotes:
            label = _notes_heading_label(self.metadata.language)
            note_lines = [f"--- {label} ---"]
            for fn in self.footnotes:
                if fn.text:
                    note_lines.append(f"[{fn.id}] {fn.text}")
            if len(note_lines) > 1:
                out.append("\n".join(note_lines))

        return normalize_text("\n\n".join(out).strip() + ("\n" if out else ""))

    def to_html_body(
        self,
        preserve_structure: bool = True,
        *,
        epub_mode: bool = False,
        footnotes: list[Footnote] | None = None,
        heading_anchors: dict[int, str] | None = None,
    ) -> str:
        """Render clean semantic HTML5/XHTML body fragment for PDF, EPUB3, and RTF exporters."""
        active_footnotes = self.footnotes if footnotes is None else footnotes
        known_fn_ids = {fn.id for fn in active_footnotes} | {fn.id for fn in self.footnotes}
        anchors = heading_anchors or {}

        parts: list[str] = []
        in_list = False

        def close_list() -> None:
            nonlocal in_list
            if in_list:
                parts.append("</ul>")
                in_list = False

        for idx, blk in enumerate(self.blocks):
            txt = blk.text.strip()
            if blk.kind == "hr":
                close_list()
                if preserve_structure:
                    parts.append("<hr />")
                continue
            if not txt:
                continue

            rendered = _render_inline_html(txt, epub_mode=epub_mode, known_fn_ids=known_fn_ids)

            if not preserve_structure:
                close_list()
                parts.append(f"<p>{rendered}</p>")
                continue

            kind = blk.kind
            if kind == "list_item":
                if not in_list:
                    parts.append("<ul>")
                    in_list = True
                clean_item = txt[2:].strip() if txt.startswith(("- ", "* ", "• ")) else txt
                item_html = _render_inline_html(
                    clean_item, epub_mode=epub_mode, known_fn_ids=known_fn_ids
                )
                parts.append(f"<li>{item_html}</li>")
                continue

            close_list()
            if kind == "heading":
                lvl = max(1, min(6, blk.level or 1))
                anchor_attr = f' id="{html.escape(anchors[idx])}"' if idx in anchors else ""
                parts.append(f"<h{lvl}{anchor_attr}>{rendered}</h{lvl}>")
            elif kind == "blockquote":
                parts.append(f"<blockquote><p>{rendered}</p></blockquote>")
            elif kind == "code":
                parts.append(f"<pre><code>{html.escape(txt)}</code></pre>")
            elif kind == "scene_heading":
                parts.append(f'<h3 class="scene-heading">{html.escape(txt.upper())}</h3>')
            elif kind == "action":
                parts.append(f'<p class="action">{rendered}</p>')
            elif kind == "character":
                parts.append(f'<p class="character">{html.escape(txt.upper())}</p>')
            elif kind == "parenthetical":
                parts.append(f'<p class="parenthetical">{rendered}</p>')
            elif kind == "dialogue":
                parts.append(f'<p class="dialogue">{rendered}</p>')
            elif kind == "transition":
                parts.append(f'<p class="transition">{html.escape(txt.upper())}</p>')
            else:
                parts.append(f"<p>{rendered}</p>")

        close_list()

        if active_footnotes:
            label = _notes_heading_label(self.metadata.language)
            if epub_mode:
                parts.append('<section epub:type="footnotes" role="doc-endnotes" class="footnotes">')
                parts.append(f'<h2 class="footnotes-title">{html.escape(label)}</h2>')
                for fn in active_footnotes:
                    if not fn.text:
                        continue
                    safe_id = html.escape(fn.id)
                    body_escaped = html.escape(fn.text).replace("\n", "<br />")
                    parts.append(
                        f'<aside epub:type="footnote" role="doc-footnote" id="fn-{safe_id}" class="footnote">'
                        f'<p><span class="fn-num">{safe_id}.</span> {body_escaped} '
                        f'<a href="#fnref-{safe_id}" class="footnote-backref" aria-label="Back to text">&#8617;</a></p>'
                        f"</aside>"
                    )
                parts.append("</section>")
            else:
                parts.append('<section class="notes-section">')
                parts.append("<hr />")
                parts.append(f'<h3 class="notes-title">{html.escape(label)}</h3>')
                for fn in active_footnotes:
                    if not fn.text:
                        continue
                    safe_id = html.escape(fn.id)
                    body_escaped = html.escape(fn.text).replace("\n", "<br />")
                    parts.append(
                        f'<p class="note-item" id="fn-{safe_id}">'
                        f'<strong>[{safe_id}]</strong> {body_escaped}</p>'
                    )
                parts.append("</section>")

        return normalize_text("\n".join(parts))

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "clean_stats": self.clean_stats.to_dict(),
            "block_count": len(self.blocks),
            "footnote_count": len(self.footnotes),
        }
