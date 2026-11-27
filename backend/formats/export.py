"""Exporters rendering `DocumentIR` into the 5 supported output formats:
`.txt`, `.md`, `.pdf`, `.epub`, `.rtf`.

All outputs strictly preserve UTF-8 NFC Albanian diacritics (ë, ç, Ë, Ç) and English prose.
"""

from __future__ import annotations

import html
import re
import subprocess
import tempfile
import uuid
from pathlib import Path

import pymupdf
from ebooklib import epub

from backend.ir import BookIntelligence, DocumentIR, Footnote, TextBlock, normalize_text

SUPPORTED_OUTPUT_FORMATS: tuple[str, ...] = ("txt", "md", "pdf", "epub", "rtf")
_FN_REF_RE = re.compile(r"\[\^([A-Za-z0-9_-]+)\]")
_FIG_CAPTION_PREFIX_RE = re.compile(r"^(?:figura|figure|fig\.?)\s*\d+", re.IGNORECASE)
_MD_SLUG_STRIP_RE = re.compile(r"[^\w\s-]", re.UNICODE)
_MD_SLUG_SPACE_RE = re.compile(r"[\s]+")

_MACOS_FONT_DIRS: tuple[Path, ...] = (
    Path("/System/Library/Fonts"),
    Path("/System/Library/Fonts/Supplemental"),
)

# Verified macOS system Unicode fonts whose embedded ToUnicode CMaps round-trip
# ASCII, hyphens, spaces, and Albanian diacritics (ë, ç, Ë, Ç) identically in PyMuPDF.
_SERIF_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("/System/Library/Fonts/Supplemental", "Georgia.ttf"),
    ("/System/Library/Fonts", "Palatino.ttc"),
)
_SANS_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("/System/Library/Fonts", "HelveticaNeue.ttc"),
    ("/System/Library/Fonts", "Helvetica.ttc"),
)
_MONO_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("/System/Library/Fonts", "Menlo.ttc"),
    ("/System/Library/Fonts", "Courier.ttc"),
)

_SCREENPLAY_CSS = """
body.screenplay {
    font-family: "TextuMono", monospace;
    font-size: 10.5pt;
    line-height: 1.45;
}
.scene-heading {
    font-family: "TextuMono", monospace;
    font-size: 10.8pt;
    font-weight: bold;
    text-transform: uppercase;
    margin: 16pt 0 6pt 0;
    letter-spacing: 0.3pt;
}
.action {
    margin: 6pt 0 10pt 0;
}
.character {
    font-weight: bold;
    text-transform: uppercase;
    margin: 12pt 0 1pt 150pt;
}
.parenthetical {
    font-style: italic;
    margin: 0 70pt 2pt 115pt;
}
.dialogue {
    margin: 0 65pt 10pt 75pt;
}
.transition {
    text-align: right;
    text-transform: uppercase;
    font-weight: bold;
    margin: 12pt 0 14pt 0;
}
"""


def _resolve_doc_title(ir: DocumentIR) -> str:
    if ir.metadata.title.strip():
        return normalize_text(ir.metadata.title.strip())
    if ir.colophon and ir.colophon.title.strip():
        return normalize_text(ir.colophon.title.strip())
    if ir.metadata.source_filename.strip():
        return normalize_text(Path(ir.metadata.source_filename).stem)
    return "TextuAI Document"


def _colophon_title(lang: str) -> str:
    return "Të dhënat e botimit" if lang == "sq" else "Colophon"


def _toc_title(lang: str) -> str:
    return "Përmbajtja" if lang == "sq" else "Table of Contents"


def _figures_title(lang: str) -> str:
    return "Ilustrime" if lang == "sq" else "Figures"


def _colophon_rows(colophon: BookIntelligence, lang: str) -> list[tuple[str, str]]:
    """Return ordered `(label, value)` metadata rows for a Colophon page."""
    if lang == "sq":
        specs = [
            ("Titulli", colophon.title),
            ("Nëntitulli", colophon.subtitle),
            ("Autori", colophon.author),
            ("Përkthyesi", colophon.translator),
            ("Redaktori", colophon.editor),
            ("Lektori", colophon.proofreader_lektor),
            ("Botuesi", colophon.publisher),
            ("Viti", colophon.year),
        ]
    else:
        specs = [
            ("Title", colophon.title),
            ("Subtitle", colophon.subtitle),
            ("Author", colophon.author),
            ("Translator", colophon.translator),
            ("Editor", colophon.editor),
            ("Proofreader", colophon.proofreader_lektor),
            ("Publisher", colophon.publisher),
            ("Year", colophon.year),
        ]
    return [(label, normalize_text(val).strip()) for label, val in specs if val and val.strip()]


def _extract_special_notes(colophon: BookIntelligence) -> list[tuple[str, str]]:
    """Extract cleaned `(heading, body)` pairs from `colophon.special_notes`."""
    notes: list[tuple[str, str]] = []
    for item in colophon.special_notes or []:
        if not isinstance(item, dict):
            continue
        heading = normalize_text(
            str(item.get("title") or item.get("kind") or item.get("type") or "")
        ).strip()
        body = normalize_text(
            str(item.get("text") or item.get("content") or "")
        ).strip()
        if heading or body:
            notes.append((heading, body))
    return notes


def _render_colophon_html(colophon: BookIntelligence, lang: str) -> str:
    """Render semantic XHTML `<section class="colophon">` with metadata table and special notes."""
    title = _colophon_title(lang)
    rows = _colophon_rows(colophon, lang)
    notes = _extract_special_notes(colophon)

    parts: list[str] = [
        '<section class="colophon" id="colophon">',
        f'<h1 id="colophon-title">{html.escape(title)}</h1>',
    ]
    if rows:
        parts.append('<table class="data-table colophon-table"><tbody>')
        for label, val in rows:
            parts.append(
                f"<tr><th>{html.escape(label)}</th><td>{html.escape(val)}</td></tr>"
            )
        parts.append("</tbody></table>")

    for heading, body in notes:
        parts.append('<section class="colophon-note">')
        if heading:
            parts.append(f"<h2>{html.escape(heading)}</h2>")
        if body:
            paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
            for p_idx, para in enumerate(paras):
                p_cls = ' class="first"' if p_idx == 0 else ""
                escaped = html.escape(para).replace("\n", "<br />")
                parts.append(f"<p{p_cls}>{escaped}</p>")
        parts.append("</section>")

    parts.append("</section>")
    return normalize_text("\n".join(parts))


def _render_colophon_markdown(colophon: BookIntelligence, lang: str) -> str:
    """Render clean GitHub-Flavored Markdown colophon table and special notes."""
    title = _colophon_title(lang)
    rows = _colophon_rows(colophon, lang)
    notes = _extract_special_notes(colophon)

    col_field = "Fusha" if lang == "sq" else "Field"
    col_val = "Të dhëna" if lang == "sq" else "Details"
    lines: list[str] = [f"## {title}"]
    if rows:
        lines.append("")
        lines.append(f"| {col_field} | {col_val} |")
        lines.append("| --- | --- |")
        for label, val in rows:
            safe_v = val.replace("|", "\\|").replace("\n", " ")
            lines.append(f"| **{label}** | {safe_v} |")

    for heading, body in notes:
        lines.append("")
        if heading:
            lines.append(f"### {heading}")
            lines.append("")
        if body:
            lines.append(body)

    return normalize_text("\n".join(lines).strip())


def _md_heading_slug(text: str, seen: dict[str, int]) -> str:
    """Generate a GitHub-Flavored Markdown heading anchor slug preserving Albanian Unicode letters."""
    base = normalize_text(text).strip().lower()
    base = _MD_SLUG_STRIP_RE.sub("", base)
    base = _MD_SLUG_SPACE_RE.sub("-", base).strip("-")
    if not base:
        base = "section"
    count = seen.get(base, 0)
    seen[base] = count + 1
    return base if count == 0 else f"{base}-{count}"


def _build_markdown_toc(ir: DocumentIR, lang: str) -> str:
    """Build clickable Markdown TOC links when `>= 2` headings exist."""
    headings = [b for b in ir.blocks if b.kind == "heading" and b.text.strip()]
    if len(headings) < 2:
        return ""
    seen: dict[str, int] = {}
    lines = [f"## {_toc_title(lang)}", ""]
    for h in headings:
        lvl = max(1, min(3, h.level or 1))
        indent = "  " * (lvl - 1)
        txt = normalize_text(h.text).strip()
        slug = _md_heading_slug(txt, seen)
        lines.append(f"{indent}- [{txt}](#{slug})")
    return normalize_text("\n".join(lines))


def _build_pdf_font_archive_and_css() -> tuple[pymupdf.Archive | None, str]:
    """Create a `pymupdf.Archive` with macOS system font directories and `@font-face` rules."""
    existing_dirs = [str(d) for d in _MACOS_FONT_DIRS if d.is_dir()]
    archive: pymupdf.Archive | None = None
    if existing_dirs:
        archive = pymupdf.Archive(existing_dirs[0])
        for extra_dir in existing_dirs[1:]:
            archive.add(extra_dir)

    rules: list[str] = []

    def add_face(family: str, candidates: tuple[tuple[str, str], ...]) -> None:
        for folder, filename in candidates:
            if (Path(folder) / filename).is_file():
                rules.append(
                    f'@font-face {{ font-family: "{family}"; src: url("{filename}"); '
                    "font-weight: normal; font-style: normal; }"
                )
                return

    add_face("TextuSerif", _SERIF_CANDIDATES)
    add_face("TextuSans", _SANS_CANDIDATES)
    add_face("TextuMono", _MONO_CANDIDATES)

    return archive, "\n".join(rules)


def _export_txt(ir: DocumentIR, output_path: Path, preserve_structure: bool) -> Path:
    content = ir.to_plain_text(preserve_structure=preserve_structure)
    output_path.write_text(normalize_text(content), encoding="utf-8")
    return output_path


def _export_md(ir: DocumentIR, output_path: Path, preserve_structure: bool) -> Path:
    lang = "sq" if ir.metadata.language in ("sq", "bilingual") else "en"
    body = ir.to_markdown(preserve_structure=preserve_structure)
    prefix_parts: list[str] = []
    if preserve_structure:
        if ir.colophon is not None and ir.colophon.has_colophon_data():
            prefix_parts.append(_render_colophon_markdown(ir.colophon, lang))
        toc_md = _build_markdown_toc(ir, lang)
        if toc_md:
            prefix_parts.append(toc_md)

    if prefix_parts:
        combined = "\n\n---\n\n".join(prefix_parts)
        if body.strip():
            content = f"{combined}\n\n---\n\n{body}"
        else:
            content = f"{combined}\n"
    else:
        content = body

    output_path.write_text(normalize_text(content), encoding="utf-8")
    return output_path


def _export_pdf(ir: DocumentIR, output_path: Path, preserve_structure: bool) -> Path:
    """Export clean typographic PDF via `pymupdf.Story` with embedded macOS Unicode fonts."""
    archive, font_face_css = _build_pdf_font_archive_and_css()
    title = _resolve_doc_title(ir)
    lang = "sq" if ir.metadata.language in ("sq", "bilingual") else "en"

    body_parts: list[str] = []
    if preserve_structure and ir.colophon is not None and ir.colophon.has_colophon_data():
        body_parts.append(_render_colophon_html(ir.colophon, lang))
        body_parts.append("<hr />")
    main_html = ir.to_html_body(preserve_structure=preserve_structure).strip()
    if main_html:
        body_parts.append(main_html)
    body_html = "\n".join(body_parts).strip() or "<p>&nbsp;</p>"

    body_class = ' class="screenplay"' if (ir.metadata.is_screenplay and preserve_structure) else ""

    full_html = f"""<!DOCTYPE html>
<html lang="{html.escape(ir.metadata.language or 'en')}">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>
{font_face_css}
body {{
    font-family: "TextuSerif", serif;
    font-size: 10.8pt;
    line-height: 1.56;
    color: #1A1A1F;
}}
h1, h2, h3, h4, h5, h6 {{
    font-family: sans-serif;
    font-weight: bold;
    color: #111114;
    line-height: 1.28;
    page-break-after: avoid;
}}
h1 {{ font-size: 18pt; margin: 4pt 0 12pt 0; }}
h2 {{ font-size: 14pt; margin: 14pt 0 8pt 0; }}
h3 {{ font-size: 12pt; margin: 12pt 0 6pt 0; }}
h4, h5, h6 {{ font-size: 11pt; margin: 10pt 0 4pt 0; }}
p {{ margin: 0 0 9.5pt 0; }}
ul, ol {{ margin: 4pt 0 10pt 0; padding-left: 18pt; }}
li {{ margin: 0 0 4pt 0; }}
table.data-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10pt 0 12pt 0;
    font-size: 9.5pt;
}}
table.data-table th, table.data-table td {{
    border: 0.6pt solid #B8B8C2;
    padding: 4pt 6pt;
    text-align: left;
    vertical-align: top;
}}
table.data-table th {{
    background-color: #F2F2F5;
    font-weight: bold;
}}
.figure-ref-frame {{
    border: 0.75pt solid #B8B8C2;
    padding: 6pt 8pt;
    margin: 8pt 0 10pt 0;
    text-align: center;
    font-size: 9.5pt;
}}
section.colophon {{
    margin: 0 0 14pt 0;
}}
blockquote {{
    font-family: serif;
    font-style: italic;
    margin: 8pt 0 10pt 12pt;
    padding: 2pt 0 2pt 10pt;
    border-left: 2pt solid #8A8A94;
    color: #3A3A44;
}}
pre {{
    font-family: "TextuMono", monospace;
    font-size: 9pt;
    line-height: 1.45;
    background-color: #F4F4F6;
    padding: 8pt 10pt;
    margin: 8pt 0 10pt 0;
    white-space: pre-wrap;
}}
code {{
    font-family: "TextuMono", monospace;
    font-size: 9pt;
}}
hr {{
    border: none;
    border-top: 0.75pt solid #CCCCD4;
    margin: 14pt 0;
}}
.fn-ref {{
    font-size: 7.5pt;
    vertical-align: super;
    color: #444450;
}}
.notes-section {{
    margin-top: 18pt;
    font-size: 9.2pt;
    line-height: 1.45;
    color: #33333C;
}}
.notes-title {{
    font-size: 11pt;
    margin: 8pt 0 6pt 0;
}}
.note-item {{
    margin: 0 0 5pt 0;
}}
{_SCREENPLAY_CSS}
</style>
</head>
<body{body_class}>
{body_html}
</body>
</html>
"""

    mediabox = pymupdf.paper_rect("a4")
    margin = 56.0
    where = pymupdf.Rect(margin, margin, mediabox.width - margin, mediabox.height - margin)

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
        tmp_pdf = Path(tmp_file.name)

    try:
        story = pymupdf.Story(html=full_html, archive=archive)
        writer = pymupdf.DocumentWriter(str(tmp_pdf))
        more = True
        while more:
            device = writer.begin_page(mediabox)
            more, _ = story.place(where)
            story.draw(device)
            writer.end_page()
        writer.close()

        doc = pymupdf.open(str(tmp_pdf))
        try:
            if ir.cover_bytes:
                cover_page = doc.new_page(pno=0, width=mediabox.width, height=mediabox.height)
                cover_page.insert_image(mediabox, stream=ir.cover_bytes, keep_proportion=False)
            doc.set_metadata(
                {
                    "title": title,
                    "author": normalize_text(ir.metadata.author),
                    "creator": "TextuAI",
                }
            )
            try:
                doc.subset_fonts()
            except Exception:
                # Non-fatal if a system font cannot be subsetted
                pass
            doc.save(str(output_path), garbage=4, deflate=True)
        finally:
            doc.close()
    finally:
        tmp_pdf.unlink(missing_ok=True)

    return output_path


def _split_epub_chapters(
    ir: DocumentIR,
    preserve_structure: bool,
) -> list[tuple[str, DocumentIR, list[Footnote]]]:
    """Split `DocumentIR` into Kindle-ready chapters on H1 and attach chapter footnotes & figures."""
    default_title = _resolve_doc_title(ir)
    if not preserve_structure or not ir.blocks:
        return [(default_title, ir, list(ir.footnotes))]

    raw_chapters: list[tuple[str, list[TextBlock]]] = []
    current_title = default_title
    current_blocks: list[TextBlock] = []

    for blk in ir.blocks:
        if blk.kind == "heading" and (blk.level or 1) == 1 and current_blocks:
            raw_chapters.append((current_title, current_blocks))
            current_title = blk.text.strip() or default_title
            current_blocks = [blk]
        else:
            if blk.kind == "heading" and (blk.level or 1) == 1 and not current_blocks:
                current_title = blk.text.strip() or default_title
            current_blocks.append(blk)

    if current_blocks:
        raw_chapters.append((current_title, current_blocks))

    if not raw_chapters:
        return [(default_title, ir, list(ir.footnotes))]

    fn_by_id: dict[str, Footnote] = {fn.id: fn for fn in ir.footnotes}
    assigned_ids: set[str] = set()
    chapter_footnotes: list[list[Footnote]] = [[] for _ in raw_chapters]

    # 1. Assign footnotes referenced inline inside each chapter (`[^id]`).
    for ch_idx, (_, ch_blocks) in enumerate(raw_chapters):
        for blk in ch_blocks:
            for fid in _FN_REF_RE.findall(blk.text):
                if fid in fn_by_id and fid not in assigned_ids:
                    chapter_footnotes[ch_idx].append(fn_by_id[fid])
                    assigned_ids.add(fid)

    # 2. Assign any remaining footnotes by page range (or fallback to the last chapter).
    remaining = [fn for fn in ir.footnotes if fn.id not in assigned_ids]
    if remaining:
        ch_page_sets: list[set[int]] = [
            {b.page for b in ch_blocks if b.page is not None}
            for _, ch_blocks in raw_chapters
        ]
        for fn in remaining:
            placed = False
            if fn.page is not None:
                for ch_idx, pages in enumerate(ch_page_sets):
                    if fn.page in pages:
                        chapter_footnotes[ch_idx].append(fn)
                        assigned_ids.add(fn.id)
                        placed = True
                        break
            if not placed:
                chapter_footnotes[-1].append(fn)
                assigned_ids.add(fn.id)

    result: list[tuple[str, DocumentIR, list[Footnote]]] = []
    for (ch_title, ch_blocks), ch_fns in zip(raw_chapters, chapter_footnotes):
        sub_ir = DocumentIR(
            metadata=ir.metadata,
            blocks=ch_blocks,
            footnotes=ch_fns,
            figures=ir.figures,
            figure_mode=ir.figure_mode,
        )
        result.append((ch_title, sub_ir, ch_fns))
    return result


def _author_file_as(author: str) -> str:
    cleaned = normalize_text(author).strip()
    if not cleaned or "," in cleaned:
        return cleaned
    parts = cleaned.split()
    if len(parts) >= 2:
        return f"{parts[-1]}, {' '.join(parts[:-1])}"
    return cleaned


def _wrap_epub_xhtml(
    *,
    title: str,
    lang: str,
    body_html: str,
    body_attrs: str = "",
) -> bytes:
    """Wrap body content in a strict UTF-8 EPUB3 XHTML document."""
    return (
        f'<?xml version="1.0" encoding="utf-8"?>\n'
        f'<html xmlns="http://www.w3.org/1999/xhtml" '
        f'xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="{lang}">\n'
        f"<head>\n"
        f'  <meta charset="utf-8" />\n'
        f"  <title>{html.escape(normalize_text(title))}</title>\n"
        f'  <link rel="stylesheet" type="text/css" href="style/main.css" />\n'
        f"</head>\n"
        f"<body{body_attrs}>\n"
        f"{body_html}\n"
        f"</body>\n"
        f"</html>\n"
    ).encode("utf-8")


def _render_inline_toc_items(entries: list[object]) -> str:
    """Render nested `epub.Link` / `(epub.Link, list)` TOC entries as semantic `<ol>` HTML."""
    parts: list[str] = ["<ol>"]
    for entry in entries:
        if isinstance(entry, tuple) and len(entry) == 2:
            parent, children = entry
            href = html.escape(str(getattr(parent, "href", "")))
            label = html.escape(normalize_text(str(getattr(parent, "title", ""))))
            parts.append(f'<li><a href="{href}">{label}</a>')
            if children:
                parts.append(_render_inline_toc_items(list(children)))
            parts.append("</li>")
        elif isinstance(entry, epub.Link):
            href = html.escape(str(entry.href))
            label = html.escape(normalize_text(str(entry.title)))
            parts.append(f'<li><a href="{href}">{label}</a></li>')
    parts.append("</ol>")
    return "\n".join(parts)


def _count_toc_nodes(entries: list[object]) -> int:
    total = 0
    for entry in entries:
        if isinstance(entry, tuple) and len(entry) == 2:
            total += 1 + _count_toc_nodes(list(entry[1]))
        else:
            total += 1
    return total


def _export_epub(ir: DocumentIR, output_path: Path, preserve_structure: bool) -> Path:
    """Export an Amazon KDP-compliant reflowable EPUB3 with Colophon, 100% hyperlinked TOC,
    clickable B&W Figure Appendix / Inline mode, cover, tables, lists, and pop-up footnotes."""
    title = _resolve_doc_title(ir)
    lang = "sq" if ir.metadata.language in ("sq", "bilingual") else "en"

    book = epub.EpubBook()
    book.set_identifier(f"textuai-{uuid.uuid4().hex[:12]}")
    book.set_title(title)

    subtitle_clean = normalize_text(
        ir.metadata.subtitle.strip() or (ir.colophon.subtitle.strip() if ir.colophon else "")
    )
    if subtitle_clean:
        book.add_metadata("DC", "title", subtitle_clean, {"id": "subtitle"})
        book.add_metadata(None, "meta", "subtitle", {"refines": "#subtitle", "property": "title-type"})

    book.set_language(lang)

    author_raw = ir.metadata.author.strip() or (ir.colophon.author.strip() if ir.colophon else "")
    if author_raw:
        author_clean = normalize_text(author_raw)
        file_as = normalize_text(ir.metadata.author_sort.strip()) or _author_file_as(author_clean)
        book.add_author(author_clean, uid="creator")
        book.add_metadata(None, "meta", file_as, {"refines": "#creator", "property": "file-as"})

    publisher_clean = normalize_text(
        ir.metadata.publisher.strip() or (ir.colophon.publisher.strip() if ir.colophon else "")
    )
    if publisher_clean:
        book.add_metadata("DC", "publisher", publisher_clean)

    year_clean = normalize_text(
        ir.metadata.year.strip() or (ir.colophon.year.strip() if ir.colophon else "")
    )
    if year_clean:
        book.add_metadata("DC", "date", year_clean)

    description_clean = normalize_text(ir.metadata.description.strip())
    if description_clean:
        book.add_metadata("DC", "description", description_clean)

    series_clean = normalize_text(ir.metadata.series.strip())
    if series_clean:
        book.add_metadata(
            None,
            "meta",
            series_clean,
            {"property": "belongs-to-collection", "id": "collection-1"},
        )
        book.add_metadata(
            None,
            "meta",
            "series",
            {"refines": "#collection-1", "property": "collection-type"},
        )

    has_cover = False
    if ir.cover_bytes:
        ext = "jpg" if "jpeg" in (ir.cover_mime or "").lower() else "png"
        book.set_cover(f"images/cover.{ext}", ir.cover_bytes, create_page=True)
        has_cover = True

    screenplay_css = _SCREENPLAY_CSS if (ir.metadata.is_screenplay and preserve_structure) else ""

    # Strictly Amazon KDP Reflowable CSS:
    # - Zero forced font-size, line-height, font-family, or color on body so Kindle reader controls work natively.
    # - Zero fixed horizontal margins or widths.
    stylesheet_text = f"""html, body {{
    margin: 0;
    margin-left: 0;
    margin-right: 0;
    padding: 0;
    width: auto;
    max-width: none;
}}
body {{
    margin-left: 0;
    margin-right: 0;
}}
h1, h2, h3, h4, h5, h6 {{
    text-align: left;
    page-break-after: avoid;
    break-after: avoid;
}}
h1 {{
    text-align: center;
    page-break-before: always;
    break-before: page;
    font-size: 1.5em;
    margin: 1.4em 0 0.8em 0;
}}
h2 {{
    font-size: 1.25em;
    margin: 1.2em 0 0.5em 0;
}}
h3 {{
    font-size: 1.1em;
    margin: 1em 0 0.4em 0;
}}
p {{
    margin: 0;
    text-indent: 1.25em;
}}
p.first, h1 + p, h2 + p, h3 + p, h4 + p, hr + p, blockquote p, aside.footnote p, section.colophon p {{
    text-indent: 0;
}}
ul, ol {{
    margin: 0.5em 0 0.8em 0;
    padding-left: 1.5em;
}}
li {{
    margin: 0.2em 0;
}}
table.data-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 1em 0;
    font-size: 0.92em;
}}
table.data-table th, table.data-table td {{
    border: 1px solid currentColor;
    padding: 0.35em 0.5em;
    text-align: left;
    vertical-align: top;
}}
table.data-table th {{
    font-weight: bold;
}}
.figure-ref-frame {{
    text-indent: 0;
    text-align: center;
    border: 1px solid currentColor;
    padding: 0.45em 0.7em;
    margin: 0.9em 0;
}}
a.figure-ref-link {{
    text-decoration: none;
    font-weight: bold;
}}
figure.inline-figure, figure.appendix-figure {{
    margin: 1.2em 0;
    padding: 0;
    text-align: center;
    page-break-inside: avoid;
    break-inside: avoid;
}}
figure.inline-figure img, figure.appendix-figure img {{
    max-width: 100%;
    height: auto;
}}
figure.inline-figure figcaption, figure.appendix-figure figcaption {{
    font-size: 0.9em;
    margin-top: 0.45em;
    text-indent: 0;
}}
section.colophon {{
    margin: 0.8em 0 1.4em 0;
}}
section.colophon-note {{
    margin-top: 1.2em;
}}
section.colophon-note p {{
    margin: 0.4em 0;
}}
nav.inline-toc ol {{
    list-style-type: none;
    padding-left: 0;
    margin: 0.5em 0;
}}
nav.inline-toc ol ol {{
    padding-left: 1.2em;
}}
nav.inline-toc li {{
    margin: 0.35em 0;
}}
blockquote {{
    margin: 0.8em 0 0.8em 1.2em;
    padding-left: 0.8em;
    border-left: 2px solid currentColor;
    font-style: italic;
}}
pre, code {{
    font-family: monospace;
    font-size: 0.9em;
}}
pre {{
    margin: 0.8em 0;
    padding: 0.6em 0.8em;
    border: 1px solid currentColor;
    white-space: pre-wrap;
}}
hr {{
    border: none;
    border-top: 1px solid currentColor;
    margin: 1.2em 25%;
}}
sup {{
    font-size: 0.75em;
    line-height: 0;
    vertical-align: super;
}}
a.noteref {{
    text-decoration: none;
}}
section.footnotes {{
    margin-top: 2em;
    padding-top: 0.75em;
    border-top: 1px solid currentColor;
    font-size: 0.9em;
}}
.footnotes-title {{
    font-size: 1.1em;
    text-align: left;
    margin: 0 0 0.6em 0;
}}
aside.footnote {{
    margin: 0 0 0.55em 0;
}}
.fn-num {{
    font-weight: bold;
    margin-right: 0.25em;
}}
a.fn-back {{
    text-decoration: none;
    margin-left: 0.35em;
}}
{screenplay_css}
"""
    css_item = epub.EpubItem(
        uid="style_main",
        file_name="style/main.css",
        media_type="text/css",
        content=stylesheet_text.encode("utf-8"),
    )
    book.add_item(css_item)

    # Embed all extracted figures into EPUB/images/{fig.id}.{ext}
    img_path_map: dict[str, str] = {}
    for fig in ir.figures:
        if not fig.image_bytes:
            continue
        mime = fig.mime or "image/png"
        ext = "jpg" if "jpeg" in mime.lower() else "png"
        img_rel_path = f"images/{fig.id}.{ext}"
        img_path_map[fig.id] = img_rel_path
        img_item = epub.EpubItem(
            uid=f"img_{re.sub(r'[^A-Za-z0-9_-]+', '_', fig.id)}",
            file_name=img_rel_path,
            media_type=mime,
            content=fig.image_bytes,
        )
        book.add_item(img_item)

    chapter_specs = _split_epub_chapters(ir, preserve_structure)

    # Map each figure_id back to the exact chapter reference anchor (`chap_XX.xhtml#ref-{fig.id}`).
    fig_return_map: dict[str, str] = {}
    fig_by_id = {f.id: f for f in ir.figures}
    for idx, (_, ch_ir, _) in enumerate(chapter_specs, start=1):
        file_name = f"chap_{idx:02d}.xhtml"
        for blk in ch_ir.blocks:
            if blk.kind == "figure_ref" and blk.figure_id and blk.figure_id not in fig_return_map:
                fig_return_map[blk.figure_id] = f"{file_name}#ref-{blk.figure_id}"
                if blk.figure_id in fig_by_id:
                    fig_by_id[blk.figure_id].chapter_index = idx

    is_inline_figures = ir.figure_mode == "inline"
    figure_href_map = (
        None if is_inline_figures else {f.id: f"figures.xhtml#{f.id}" for f in ir.figures}
    )
    figure_src_map = (
        {f.id: img_path_map[f.id] for f in ir.figures if f.id in img_path_map}
        if is_inline_figures
        else None
    )

    toc_entries: list[object] = []

    # 1. Unified Colophon Front-Matter Page (right after nav, before Chapter 1)
    colophon_item: epub.EpubHtml | None = None
    if ir.colophon is not None and ir.colophon.has_colophon_data():
        col_title = _colophon_title(lang)
        col_body = _render_colophon_html(ir.colophon, lang)
        colophon_item = epub.EpubHtml(
            title=col_title,
            file_name="colophon.xhtml",
            lang=lang,
        )
        colophon_item.add_item(css_item)
        colophon_item.content = _wrap_epub_xhtml(
            title=col_title,
            lang=lang,
            body_html=col_body,
        )
        book.add_item(colophon_item)
        toc_entries.append(epub.Link("colophon.xhtml#colophon-title", col_title, "toc-colophon"))

    # 2. Chapters with deterministic anchors (`#ch-{idx}` for H1/chapter, `#sec-{sub_seq}` for H2/H3)
    epub_chapters: list[epub.EpubHtml] = []
    body_class = ' class="screenplay"' if (ir.metadata.is_screenplay and preserve_structure) else ""

    for idx, (ch_title, ch_ir, ch_fns) in enumerate(chapter_specs, start=1):
        file_name = f"chap_{idx:02d}.xhtml"
        ch_anchor_id = f"ch-{idx}"

        heading_anchors: dict[int, str] = {}
        toc_children: list[object] = []
        current_h2: epub.Link | None = None
        current_h3s: list[epub.Link] = []
        sub_seq = 0
        h1_anchored = False

        def _flush_h2() -> None:
            nonlocal current_h2, current_h3s
            if current_h2 is not None:
                if current_h3s:
                    toc_children.append((current_h2, list(current_h3s)))
                else:
                    toc_children.append(current_h2)
                current_h2 = None
                current_h3s = []

        if preserve_structure:
            for blk_idx, blk in enumerate(ch_ir.blocks):
                if blk.kind == "heading" and blk.text.strip():
                    lvl = blk.level or 1
                    if lvl == 1 and not h1_anchored:
                        heading_anchors[blk_idx] = ch_anchor_id
                        h1_anchored = True
                    elif lvl in (2, 3):
                        sub_seq += 1
                        anchor_id = f"sec-{sub_seq}"
                        heading_anchors[blk_idx] = anchor_id
                        link = epub.Link(
                            f"{file_name}#{anchor_id}",
                            normalize_text(blk.text.strip()),
                            f"toc-{idx}-{anchor_id}",
                        )
                        if lvl == 2:
                            _flush_h2()
                            current_h2 = link
                        elif current_h2 is not None:
                            current_h3s.append(link)
                        else:
                            toc_children.append(link)
            _flush_h2()

        ch_body = ch_ir.to_html_body(
            preserve_structure=preserve_structure,
            epub_mode=True,
            footnotes=ch_fns,
            heading_anchors=heading_anchors,
            chapter_index=idx,
            figure_href_map=figure_href_map,
            figure_src_map=figure_src_map,
        ).strip()
        if not ch_body:
            ch_body = "<p>&#160;</p>"

        if not h1_anchored:
            ch_body = f'<section id="{ch_anchor_id}">\n{ch_body}\n</section>'

        ch_item = epub.EpubHtml(
            title=normalize_text(ch_title),
            file_name=file_name,
            lang=lang,
        )
        ch_item.add_item(css_item)
        ch_item.content = _wrap_epub_xhtml(
            title=normalize_text(ch_title),
            lang=lang,
            body_html=ch_body,
            body_attrs=body_class,
        )
        book.add_item(ch_item)
        epub_chapters.append(ch_item)

        ch_link = epub.Link(
            f"{file_name}#{ch_anchor_id}",
            normalize_text(ch_title),
            f"toc-ch-{idx}",
        )
        if toc_children:
            toc_entries.append((ch_link, toc_children))
        else:
            toc_entries.append(ch_link)

    # 3. Clickable B&W Figure Appendix (`figures.xhtml`) at the end of spine when in Appendix Mode
    figures_item: epub.EpubHtml | None = None
    if ir.figures and not is_inline_figures:
        figs_title = _figures_title(lang)
        fig_parts: list[str] = [f'<h1 id="figures-appendix">{html.escape(figs_title)}</h1>']
        for fnum, fig in enumerate(ir.figures, start=1):
            safe_fid = html.escape(fig.id)
            img_src = html.escape(img_path_map.get(fig.id, f"images/{fig.id}.png"))
            prefix = f"Figura {fnum}" if lang == "sq" else f"Figure {fnum}"
            raw_cap = fig.caption.strip()
            if raw_cap and _FIG_CAPTION_PREFIX_RE.match(raw_cap):
                cap_display = html.escape(raw_cap)
            elif raw_cap:
                cap_display = f'<span class="fig-num">{html.escape(prefix)}:</span> {html.escape(raw_cap)}'
            else:
                cap_display = f'<span class="fig-num">{html.escape(prefix)}</span>'
            alt_text = html.escape(raw_cap or prefix)
            return_href = fig_return_map.get(fig.id)
            back_html = (
                f' <a href="{html.escape(return_href)}" class="fn-back" aria-label="Back to text">&#8617;</a>'
                if return_href
                else ""
            )
            fig_parts.append(
                f'<figure id="{safe_fid}" class="appendix-figure">\n'
                f'  <img src="{img_src}" alt="{alt_text}" />\n'
                f"  <figcaption>{cap_display}{back_html}</figcaption>\n"
                f"</figure>"
            )

        figures_item = epub.EpubHtml(
            title=figs_title,
            file_name="figures.xhtml",
            lang=lang,
        )
        figures_item.add_item(css_item)
        figures_item.content = _wrap_epub_xhtml(
            title=figs_title,
            lang=lang,
            body_html="\n".join(fig_parts),
        )
        book.add_item(figures_item)
        toc_entries.append(epub.Link("figures.xhtml#figures-appendix", figs_title, "toc-figures"))

    ir.ai_audit.figures_linked = len(ir.figures)

    # 4. Inline HTML Table of Contents page (`toc_page.xhtml`) when >= 2 chapters/sections exist
    toc_page_item: epub.EpubHtml | None = None
    if preserve_structure and _count_toc_nodes(toc_entries) >= 2:
        t_title = _toc_title(lang)
        toc_list_html = _render_inline_toc_items(toc_entries)
        toc_body = (
            f'<nav class="inline-toc">\n'
            f'<h1 id="toc-title">{html.escape(t_title)}</h1>\n'
            f"{toc_list_html}\n"
            f"</nav>"
        )
        toc_page_item = epub.EpubHtml(
            title=t_title,
            file_name="toc_page.xhtml",
            lang=lang,
        )
        toc_page_item.add_item(css_item)
        toc_page_item.content = _wrap_epub_xhtml(
            title=t_title,
            lang=lang,
            body_html=toc_body,
        )
        book.add_item(toc_page_item)

    book.toc = tuple(toc_entries)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())

    spine_items: list[object] = []
    if has_cover:
        spine_items.append("cover")
    spine_items.append("nav")
    if colophon_item is not None:
        spine_items.append(colophon_item)
    if toc_page_item is not None:
        spine_items.append(toc_page_item)
    spine_items.extend(epub_chapters)
    if figures_item is not None:
        spine_items.append(figures_item)
    book.spine = spine_items

    epub.write_epub(str(output_path), book, {})
    return output_path


def _export_rtf(ir: DocumentIR, output_path: Path, preserve_structure: bool) -> Path:
    """Export semantic UTF-8 HTML to RTF via macOS `/usr/bin/textutil`."""
    title = _resolve_doc_title(ir)
    lang = "sq" if ir.metadata.language in ("sq", "bilingual") else "en"

    body_parts: list[str] = []
    if preserve_structure and ir.colophon is not None and ir.colophon.has_colophon_data():
        body_parts.append(_render_colophon_html(ir.colophon, lang))
        body_parts.append("<hr />")
    main_html = ir.to_html_body(preserve_structure=preserve_structure).strip()
    if main_html:
        body_parts.append(main_html)
    body_html = "\n".join(body_parts).strip() or "<p></p>"

    body_class = ' class="screenplay"' if (ir.metadata.is_screenplay and preserve_structure) else ""
    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>
body {{ font-family: Georgia, serif; font-size: 12pt; line-height: 1.5; }}
h1 {{ font-family: Helvetica, sans-serif; font-size: 20pt; font-weight: bold; }}
h2 {{ font-family: Helvetica, sans-serif; font-size: 16pt; font-weight: bold; }}
h3 {{ font-family: Helvetica, sans-serif; font-size: 13pt; font-weight: bold; }}
table.data-table {{ border-collapse: collapse; width: 100%; margin: 10pt 0; }}
table.data-table th, table.data-table td {{ border: 1px solid #999; padding: 4pt 6pt; text-align: left; }}
.figure-ref-frame {{ border: 1px solid #999; padding: 6pt; margin: 8pt 0; text-align: center; }}
blockquote {{ margin-left: 24pt; font-style: italic; }}
pre, code {{ font-family: Menlo, Courier, monospace; font-size: 10pt; }}
.fn-ref {{ font-size: 8.5pt; vertical-align: super; }}
.notes-section {{ margin-top: 18pt; font-size: 10pt; }}
.note-item {{ margin: 0 0 6pt 0; }}
{_SCREENPLAY_CSS}
</style>
</head>
<body{body_class}>
{body_html}
</body>
</html>
"""

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".html",
        delete=False,
    ) as tmp_file:
        tmp_file.write(normalize_text(html_doc))
        tmp_html = Path(tmp_file.name)

    try:
        subprocess.run(
            ["/usr/bin/textutil", "-convert", "rtf", "-output", str(output_path), str(tmp_html)],
            check=True,
            capture_output=True,
        )
    finally:
        tmp_html.unlink(missing_ok=True)

    return output_path


def export_document(
    ir: DocumentIR,
    output_format: str,
    output_path: Path,
    preserve_structure: bool = True,
) -> Path:
    """Export `DocumentIR` to one of the 5 supported formats (`txt`, `md`, `pdf`, `epub`, `rtf`)."""
    fmt = output_format.strip().lower().lstrip(".")
    if fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported output format '{output_format}'. Expected one of {SUPPORTED_OUTPUT_FORMATS}."
        )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "txt":
        return _export_txt(ir, out_path, preserve_structure)
    if fmt == "md":
        return _export_md(ir, out_path, preserve_structure)
    if fmt == "pdf":
        return _export_pdf(ir, out_path, preserve_structure)
    if fmt == "epub":
        return _export_epub(ir, out_path, preserve_structure)
    return _export_rtf(ir, out_path, preserve_structure)
