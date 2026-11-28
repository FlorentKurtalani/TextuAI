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
    # Kinds: heading, paragraph, list_item, ordered_list_item, table, figure_ref,
    #        blockquote, code, hr,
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
    table_rows: list[list[str]] | None = None
    figure_id: str | None = None
    confidence: float | None = None

    def __post_init__(self) -> None:
        self.text = normalize_text(self.text)
        if self.table_rows:
            self.table_rows = [
                [normalize_text(cell).strip() for cell in row] for row in self.table_rows
            ]


@dataclass
class Figure:
    """An extracted figure/diagram or rasterized complex table for B&W Appendix or Inline mode."""

    id: str
    caption: str = ""
    image_bytes: bytes = b""
    mime: str = "image/png"
    page: int | None = None
    chapter_index: int = 1
    is_table_fallback: bool = False
    width: int = 0
    height: int = 0

    def __post_init__(self) -> None:
        self.id = normalize_text(self.id).strip()
        self.caption = normalize_text(self.caption).strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "caption": self.caption,
            "mime": self.mime,
            "page": self.page,
            "chapter_index": self.chapter_index,
            "is_table_fallback": self.is_table_fallback,
            "width": self.width,
            "height": self.height,
            "size_bytes": len(self.image_bytes),
        }


@dataclass
class BookIntelligence:
    """Evidence-quoted Book Intelligence Profile & Colophon extracted from opening pages."""

    title: str = ""
    subtitle: str = ""
    author: str = ""
    translator: str = ""
    editor: str = ""
    proofreader_lektor: str = ""
    publisher: str = ""
    year: str = ""
    series: str = ""
    description: str = ""
    language: str = "sq"
    genre: str = ""
    special_notes: list[dict[str, Any]] = field(default_factory=list)
    expected_toc: list[str] = field(default_factory=list)
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.title = normalize_text(self.title).strip()
        self.subtitle = normalize_text(self.subtitle).strip()
        self.author = normalize_text(self.author).strip()
        self.translator = normalize_text(self.translator).strip()
        self.editor = normalize_text(self.editor).strip()
        self.proofreader_lektor = normalize_text(self.proofreader_lektor).strip()
        self.publisher = normalize_text(self.publisher).strip()
        self.year = normalize_text(self.year).strip()
        self.series = normalize_text(self.series).strip()
        self.description = normalize_text(self.description).strip()
        self.genre = normalize_text(self.genre).strip()

    def has_colophon_data(self) -> bool:
        return any(
            [
                self.author,
                self.translator,
                self.editor,
                self.proofreader_lektor,
                self.publisher,
                self.year,
                self.series,
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AIAuditReport:
    """Full transparency audit trail for the 90/9/1 Cognitive Book Engine."""

    mode: str = "fast"  # "fast" | "cognitive"
    llm_engine: str = "none"
    comprehension_engine: str = "heuristics"
    pipeline_steps: list[dict[str, Any]] = field(default_factory=list)
    pages_vision: int = 0
    pages_mlx_reread: int = 0
    crops_mlx_reread: int = 0
    sentences_llm_repaired: int = 0
    accepted_edits: list[dict[str, Any]] = field(default_factory=list)
    vetoed_edits: list[dict[str, Any]] = field(default_factory=list)
    protected_glossary_count: int = 0
    recovered_headings: list[dict[str, Any]] = field(default_factory=list)
    advisory_notes: list[str] = field(default_factory=list)
    toc_links_verified: int = 0
    toc_links_total: int = 0
    figures_linked: int = 0
    tables_structured: int = 0
    tables_rasterized: int = 0
    colophon_fields: dict[str, Any] = field(default_factory=dict)
    colophon_evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    diacritics_fixed: int = 0
    duplicate_lines_removed: int = 0
    ocr_proofread_fixes: int = 0
    ocr_pages: int = 0
    ocr_embedded_images: int = 0
    ocr_fallback_pages: int = 0
    mlx_polished: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentMetadata:
    """Document-level metadata preserved across formats (Dublin Core / EPUB3 compatible)."""

    title: str = ""
    subtitle: str = ""
    author: str = ""
    author_sort: str = ""
    translator: str = ""
    editor: str = ""
    proofreader: str = ""
    language: str = "en"
    publisher: str = ""
    year: str = ""
    series: str = ""
    description: str = ""
    source_format: str = ""
    source_filename: str = ""
    page_count: int = 0
    is_screenplay: bool = False
    ocr_engine_used: str = "none"

    def __post_init__(self) -> None:
        self.title = normalize_text(self.title)
        self.subtitle = normalize_text(self.subtitle)
        self.author = normalize_text(self.author)
        self.author_sort = normalize_text(self.author_sort)
        self.translator = normalize_text(self.translator)
        self.editor = normalize_text(self.editor)
        self.proofreader = normalize_text(self.proofreader)
        self.publisher = normalize_text(self.publisher)
        self.year = normalize_text(self.year)
        self.series = normalize_text(self.series)
        self.description = normalize_text(self.description)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _notes_heading_label(language: str) -> str:
    if language == "sq":
        return "Shënime"
    if language == "bilingual":
        return "Shënime / Notes"
    return "Notes"


def _render_inline_html(
    text: str,
    *,
    epub_mode: bool,
    known_fn_ids: set[str],
    chapter_index: int = 1,
    fn_slug_map: dict[str, str] | None = None,
    fn_label_map: dict[str, str] | None = None,
) -> str:
    """Escape HTML and convert canonical `[^id]` footnote markers into clickable KDP links."""
    escaped = html.escape(text).replace("\n", "<br />")
    if not known_fn_ids or "[^" not in escaped:
        return escaped

    def _replace(match: re.Match[str]) -> str:
        fid = match.group(1)
        if fid not in known_fn_ids:
            return match.group(0)
        safe_id = html.escape(fid)
        if epub_mode:
            slug = (fn_slug_map or {}).get(fid, f"c{chapter_index}-n{safe_id}")
            label = html.escape((fn_label_map or {}).get(fid, fid))
            return (
                f'<sup><a id="ref-{slug}" href="#fn-{slug}" '
                f'epub:type="noteref" role="doc-noteref" class="noteref">{label}</a></sup>'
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


def _table_to_markdown(rows: list[list[str]]) -> str:
    """Render structured table rows as clean GitHub-Flavored Markdown table."""
    if not rows:
        return ""
    max_cols = max(len(r) for r in rows)
    if max_cols == 0:
        return ""
    norm_rows = [r + [""] * (max_cols - len(r)) for r in rows]

    def _esc(cell: str) -> str:
        return normalize_text(cell).replace("|", "\\|").replace("\n", " ").strip()

    header = "| " + " | ".join(_esc(c) for c in norm_rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(max_cols)) + " |"
    body = ["| " + " | ".join(_esc(c) for c in r) + " |" for r in norm_rows[1:]]
    return "\n".join([header, sep, *body])


def _table_to_html(rows: list[list[str]]) -> str:
    """Render structured table rows as semantic XHTML table (KDP reflowable safe)."""
    if not rows:
        return ""
    max_cols = max(len(r) for r in rows)
    if max_cols == 0:
        return ""
    norm_rows = [r + [""] * (max_cols - len(r)) for r in rows]
    parts = ['<table class="data-table">', "<thead><tr>"]
    for cell in norm_rows[0]:
        parts.append(f"<th>{html.escape(normalize_text(cell).strip())}</th>")
    parts.append("</tr></thead>")
    if len(norm_rows) > 1:
        parts.append("<tbody>")
        for row in norm_rows[1:]:
            parts.append("<tr>")
            for cell in row:
                parts.append(f"<td>{html.escape(normalize_text(cell).strip())}</td>")
            parts.append("</tr>")
        parts.append("</tbody>")
    parts.append("</table>")
    return "".join(parts)


def _figure_ref_label(fig_num: int, language: str, caption: str = "") -> str:
    if language == "sq":
        base = f"Figura {fig_num} — Shiko imazhin ↗"
    elif language == "bilingual":
        base = f"Fig. {fig_num} / Figura {fig_num} — View / Shiko ↗"
    else:
        base = f"Fig. {fig_num} — View Image ↗"
    if caption:
        return f"[ {base}: {caption} ]"
    return f"[ {base} ]"


@dataclass
class DocumentIR:
    """Unified Intermediate Representation shared across ingest, cleaner, OCR, and export."""

    metadata: DocumentMetadata = field(default_factory=DocumentMetadata)
    blocks: list[TextBlock] = field(default_factory=list)
    footnotes: list[Footnote] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)
    figure_mode: str = "appendix"  # "appendix" | "inline"
    colophon: BookIntelligence | None = None
    ai_audit: AIAuditReport = field(default_factory=AIAuditReport)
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
        """Render the IR to clean UTF-8 NFC Markdown with standard `[^n]` footnotes, tables & lists."""
        fig_index = {f.id: (i, f) for i, f in enumerate(self.figures, start=1)}
        out: list[str] = []
        ordered_seq = 0

        for blk in self.blocks:
            txt = blk.text.strip()
            if blk.kind != "ordered_list_item":
                ordered_seq = 0
            if blk.kind == "hr":
                if preserve_structure:
                    out.append("---")
                continue
            if blk.kind == "table" and blk.table_rows:
                if preserve_structure:
                    out.append(_table_to_markdown(blk.table_rows))
                else:
                    out.append("\n".join(" | ".join(r) for r in blk.table_rows))
                continue
            if blk.kind == "figure_ref":
                fid = blk.figure_id or ""
                idx_pair = fig_index.get(fid)
                if idx_pair:
                    fnum, fig = idx_pair
                    label = _figure_ref_label(fnum, self.metadata.language, fig.caption)
                    out.append(f"[{label}](#{fig.id})")
                elif txt:
                    out.append(txt)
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
                cleaned_li = re.sub(r"^(?:[-*•▪○–—]\s+)", "", txt).strip()
                out.append(f"- {cleaned_li}")
            elif kind == "ordered_list_item":
                ordered_seq += 1
                cleaned_oli = re.sub(r"^(?:(?:\d+|[A-Za-z])[.)]\s+)", "", txt).strip()
                out.append(f"{ordered_seq}. {cleaned_oli}")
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
        fig_index = {f.id: (i, f) for i, f in enumerate(self.figures, start=1)}
        out: list[str] = []
        ordered_seq = 0
        for blk in self.blocks:
            if blk.kind != "ordered_list_item":
                ordered_seq = 0
            if blk.kind == "table" and blk.table_rows:
                out.append("\n".join(" | ".join(r) for r in blk.table_rows))
                continue
            if blk.kind == "figure_ref":
                fid = blk.figure_id or ""
                idx_pair = fig_index.get(fid)
                if idx_pair:
                    fnum, fig = idx_pair
                    out.append(_figure_ref_label(fnum, self.metadata.language, fig.caption))
                elif blk.text.strip():
                    out.append(blk.text.strip())
                continue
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
                clean_item = re.sub(r"^(?:[-*•▪○–—]\s+)", "", txt).strip()
                out.append(f"• {clean_item}")
            elif kind == "ordered_list_item":
                ordered_seq += 1
                clean_item = re.sub(r"^(?:(?:\d+|[A-Za-z])[.)]\s+)", "", txt).strip()
                out.append(f"{ordered_seq}. {clean_item}")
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
        chapter_index: int = 1,
        figure_href_map: dict[str, str] | None = None,
        figure_src_map: dict[str, str] | None = None,
    ) -> str:
        """Render clean semantic HTML5/XHTML body fragment for PDF, EPUB3, and RTF exporters."""
        raw_footnotes = self.footnotes if footnotes is None else footnotes
        active_footnotes = [fn for fn in raw_footnotes if fn.text.strip()]
        if epub_mode:
            known_fn_ids = {fn.id for fn in active_footnotes}
        else:
            known_fn_ids = {fn.id for fn in active_footnotes} | {
                fn.id for fn in self.footnotes if fn.text.strip()
            }
        anchors = heading_anchors or {}
        fig_index = {f.id: (i, f) for i, f in enumerate(self.figures, start=1)}
        fig_hrefs = figure_href_map or {}
        fig_srcs = figure_src_map or {}

        # Build chapter-scoped KDP-compliant anchor slugs (`cX-nY`) and display labels.
        fn_slug_map: dict[str, str] = {}
        fn_label_map: dict[str, str] = {}
        for seq, fn in enumerate(active_footnotes, start=1):
            safe_num = re.sub(r"[^A-Za-z0-9_-]+", "", fn.id) or str(seq)
            fn_slug_map[fn.id] = f"c{chapter_index}-n{safe_num}"
            fn_label_map[fn.id] = fn.id or str(seq)

        parts: list[str] = []
        list_tag: str | None = None  # "ul" | "ol" | None
        after_break_or_heading = True

        def close_list() -> None:
            nonlocal list_tag
            if list_tag is not None:
                parts.append(f"</{list_tag}>")
                list_tag = None

        for idx, blk in enumerate(self.blocks):
            txt = blk.text.strip()
            if blk.kind == "hr":
                close_list()
                if preserve_structure:
                    parts.append("<hr />")
                    after_break_or_heading = True
                continue
            if blk.kind == "table" and blk.table_rows:
                close_list()
                parts.append(_table_to_html(blk.table_rows))
                after_break_or_heading = True
                continue
            if blk.kind == "figure_ref":
                close_list()
                fid = blk.figure_id or ""
                idx_pair = fig_index.get(fid)
                if idx_pair:
                    fnum, fig = idx_pair
                    safe_fid = html.escape(fig.id)
                    cap_esc = html.escape(fig.caption)
                    if self.figure_mode == "inline" and fid in fig_srcs:
                        src = html.escape(fig_srcs[fid])
                        cap_html = f"<figcaption>{cap_esc}</figcaption>" if cap_esc else ""
                        parts.append(
                            f'<figure id="{safe_fid}" class="inline-figure">'
                            f'<img src="{src}" alt="{cap_esc or f"Figure {fnum}"}" />'
                            f"{cap_html}</figure>"
                        )
                    else:
                        href = html.escape(fig_hrefs.get(fid, f"#{fig.id}"))
                        label_esc = html.escape(
                            _figure_ref_label(fnum, self.metadata.language, fig.caption)
                        )
                        parts.append(
                            f'<p class="figure-ref-frame" id="ref-{safe_fid}">'
                            f'<a href="{href}" class="figure-ref-link">{label_esc}</a></p>'
                        )
                    after_break_or_heading = True
                elif txt:
                    parts.append(f'<p class="figure-ref-frame">{html.escape(txt)}</p>')
                    after_break_or_heading = True
                continue
            if not txt:
                continue

            rendered = _render_inline_html(
                txt,
                epub_mode=epub_mode,
                known_fn_ids=known_fn_ids,
                chapter_index=chapter_index,
                fn_slug_map=fn_slug_map,
                fn_label_map=fn_label_map,
            )

            if not preserve_structure:
                close_list()
                p_cls = ' class="first"' if (epub_mode and after_break_or_heading) else ""
                parts.append(f"<p{p_cls}>{rendered}</p>")
                after_break_or_heading = False
                continue

            kind = blk.kind
            if kind in ("list_item", "ordered_list_item"):
                desired = "ol" if kind == "ordered_list_item" else "ul"
                if list_tag != desired:
                    close_list()
                    parts.append(f"<{desired}>")
                    list_tag = desired
                if kind == "ordered_list_item":
                    clean_item = re.sub(r"^(?:(?:\d+|[A-Za-z])[.)]\s+)", "", txt).strip()
                else:
                    clean_item = re.sub(r"^(?:[-*•▪○–—]\s+)", "", txt).strip()
                item_html = _render_inline_html(
                    clean_item,
                    epub_mode=epub_mode,
                    known_fn_ids=known_fn_ids,
                    chapter_index=chapter_index,
                    fn_slug_map=fn_slug_map,
                    fn_label_map=fn_label_map,
                )
                parts.append(f"<li>{item_html}</li>")
                after_break_or_heading = False
                continue

            close_list()
            if kind == "heading":
                lvl = max(1, min(6, blk.level or 1))
                anchor_attr = f' id="{html.escape(anchors[idx])}"' if idx in anchors else ""
                parts.append(f"<h{lvl}{anchor_attr}>{rendered}</h{lvl}>")
                after_break_or_heading = True
            elif kind == "blockquote":
                parts.append(f"<blockquote><p>{rendered}</p></blockquote>")
                after_break_or_heading = True
            elif kind == "code":
                parts.append(f"<pre><code>{html.escape(txt)}</code></pre>")
                after_break_or_heading = True
            elif kind == "scene_heading":
                parts.append(f'<h3 class="scene-heading">{html.escape(txt.upper())}</h3>')
                after_break_or_heading = True
            elif kind == "action":
                parts.append(f'<p class="action">{rendered}</p>')
                after_break_or_heading = False
            elif kind == "character":
                parts.append(f'<p class="character">{html.escape(txt.upper())}</p>')
                after_break_or_heading = False
            elif kind == "parenthetical":
                parts.append(f'<p class="parenthetical">{rendered}</p>')
                after_break_or_heading = False
            elif kind == "dialogue":
                parts.append(f'<p class="dialogue">{rendered}</p>')
                after_break_or_heading = False
            elif kind == "transition":
                parts.append(f'<p class="transition">{html.escape(txt.upper())}</p>')
                after_break_or_heading = True
            else:
                p_cls = ' class="first"' if (epub_mode and after_break_or_heading) else ""
                parts.append(f"<p{p_cls}>{rendered}</p>")
                after_break_or_heading = False

        close_list()

        if active_footnotes:
            label = _notes_heading_label(self.metadata.language)
            if epub_mode:
                referenced_ids: set[str] = set()
                for blk in self.blocks:
                    for fid in _FN_REF_RE.findall(blk.text):
                        if fid in known_fn_ids:
                            referenced_ids.add(fid)

                parts.append('<section epub:type="footnotes" role="doc-endnotes" class="footnotes">')
                parts.append(f'<h2 class="footnotes-title">{html.escape(label)}</h2>')
                for fn in active_footnotes:
                    slug = fn_slug_map[fn.id]
                    safe_label = html.escape(fn_label_map[fn.id])
                    body_escaped = html.escape(fn.text).replace("\n", "<br />")
                    back_link = (
                        f' <a href="#ref-{slug}" class="fn-back" aria-label="Back to text">&#8617;</a>'
                        if fn.id in referenced_ids
                        else ""
                    )
                    parts.append(
                        f'<aside id="fn-{slug}" epub:type="footnote" role="doc-footnote" class="footnote">'
                        f'<p class="first"><span class="fn-num">{safe_label}.</span> {body_escaped}{back_link}</p>'
                        f"</aside>"
                    )
                parts.append("</section>")
            else:
                parts.append('<section class="notes-section">')
                parts.append("<hr />")
                parts.append(f'<h3 class="notes-title">{html.escape(label)}</h3>')
                for fn in active_footnotes:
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
            "figure_count": len(self.figures),
            "colophon": self.colophon.to_dict() if self.colophon else None,
            "ai_audit": self.ai_audit.to_dict(),
        }
