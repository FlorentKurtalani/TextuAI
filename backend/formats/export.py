"""Exporters rendering `DocumentIR` into the 5 supported output formats:
`.txt`, `.md`, `.pdf`, `.epub`, `.rtf`.

All outputs strictly preserve UTF-8 NFC Albanian diacritics (ë, ç, Ë, Ç) and English prose.
"""

from __future__ import annotations

import html
import subprocess
import tempfile
import uuid
from pathlib import Path

import pymupdf
from ebooklib import epub

from backend.ir import DocumentIR, TextBlock, normalize_text

SUPPORTED_OUTPUT_FORMATS: tuple[str, ...] = ("txt", "md", "pdf", "epub", "rtf")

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
    if ir.metadata.source_filename.strip():
        return normalize_text(Path(ir.metadata.source_filename).stem)
    return "TextuAI Document"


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
    content = ir.to_markdown(preserve_structure=preserve_structure)
    output_path.write_text(normalize_text(content), encoding="utf-8")
    return output_path


def _export_pdf(ir: DocumentIR, output_path: Path, preserve_structure: bool) -> Path:
    """Export clean typographic PDF via `pymupdf.Story` with embedded macOS Unicode fonts."""
    archive, font_face_css = _build_pdf_font_archive_and_css()
    title = _resolve_doc_title(ir)
    body_html = ir.to_html_body(preserve_structure=preserve_structure).strip()
    if not body_html:
        body_html = "<p>&nbsp;</p>"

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
ul {{ margin: 4pt 0 10pt 0; padding-left: 18pt; }}
li {{ margin: 0 0 4pt 0; }}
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


def _split_epub_chapters(ir: DocumentIR, preserve_structure: bool) -> list[tuple[str, DocumentIR]]:
    """Split `DocumentIR` blocks into EPUB chapters on level-1 headings when structured."""
    default_title = _resolve_doc_title(ir)
    if not preserve_structure or not ir.blocks:
        return [(default_title, ir)]

    chapters: list[tuple[str, list[TextBlock]]] = []
    current_title = default_title
    current_blocks: list[TextBlock] = []

    for blk in ir.blocks:
        if blk.kind == "heading" and (blk.level or 1) == 1 and current_blocks:
            chapters.append((current_title, current_blocks))
            current_title = blk.text.strip() or default_title
            current_blocks = [blk]
        else:
            if blk.kind == "heading" and (blk.level or 1) == 1 and not current_blocks:
                current_title = blk.text.strip() or default_title
            current_blocks.append(blk)

    if current_blocks:
        chapters.append((current_title, current_blocks))

    result: list[tuple[str, DocumentIR]] = []
    for ch_title, ch_blocks in chapters:
        sub_ir = DocumentIR(metadata=ir.metadata, blocks=ch_blocks)
        result.append((ch_title, sub_ir))
    return result or [(default_title, ir)]


def _export_epub(ir: DocumentIR, output_path: Path, preserve_structure: bool) -> Path:
    """Export a valid EPUB3 book via `ebooklib` with UTF-8 XHTML chapters and clean CSS."""
    title = _resolve_doc_title(ir)
    lang = "sq" if ir.metadata.language in ("sq", "bilingual") else "en"

    book = epub.EpubBook()
    book.set_identifier(f"textuai-{uuid.uuid4().hex[:12]}")
    book.set_title(title)
    book.set_language(lang)
    if ir.metadata.author.strip():
        book.add_author(normalize_text(ir.metadata.author.strip()))

    stylesheet_text = f"""body {{
    font-family: Georgia, "Times New Roman", serif;
    line-height: 1.6;
    margin: 5% 6%;
    color: #18181B;
}}
h1, h2, h3, h4, h5, h6 {{
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif;
    line-height: 1.25;
    margin-top: 1.4em;
    margin-bottom: 0.5em;
}}
p {{ margin: 0 0 0.85em 0; }}
blockquote {{
    margin: 0.8em 0 0.8em 1em;
    padding-left: 0.8em;
    border-left: 2px solid #999;
    font-style: italic;
}}
pre, code {{
    font-family: Menlo, Consolas, monospace;
    font-size: 0.9em;
}}
pre {{
    background: #F4F4F6;
    padding: 0.7em 0.9em;
    white-space: pre-wrap;
}}
{_SCREENPLAY_CSS}
"""
    css_item = epub.EpubItem(
        uid="style_main",
        file_name="style/main.css",
        media_type="text/css",
        content=stylesheet_text.encode("utf-8"),
    )
    book.add_item(css_item)

    chapter_specs = _split_epub_chapters(ir, preserve_structure)
    epub_chapters: list[epub.EpubHtml] = []
    body_class = ' class="screenplay"' if (ir.metadata.is_screenplay and preserve_structure) else ""

    for idx, (ch_title, ch_ir) in enumerate(chapter_specs, start=1):
        ch_body = ch_ir.to_html_body(preserve_structure=preserve_structure).strip()
        if not ch_body:
            ch_body = "<p>&#160;</p>"
        ch_item = epub.EpubHtml(
            title=normalize_text(ch_title),
            file_name=f"chap_{idx:02d}.xhtml",
            lang=lang,
        )
        ch_item.add_item(css_item)
        ch_item.content = (
            f'<?xml version="1.0" encoding="utf-8"?>\n'
            f'<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{lang}">\n'
            f"<head>\n"
            f'  <meta charset="utf-8" />\n'
            f"  <title>{html.escape(normalize_text(ch_title))}</title>\n"
            f'  <link rel="stylesheet" type="text/css" href="style/main.css" />\n'
            f"</head>\n"
            f"<body{body_class}>\n"
            f"{ch_body}\n"
            f"</body>\n"
            f"</html>\n"
        ).encode("utf-8")
        book.add_item(ch_item)
        epub_chapters.append(ch_item)

    book.toc = tuple(epub_chapters)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *epub_chapters]

    epub.write_epub(str(output_path), book, {})
    return output_path


def _export_rtf(ir: DocumentIR, output_path: Path, preserve_structure: bool) -> Path:
    """Export semantic UTF-8 HTML to RTF via macOS `/usr/bin/textutil`."""
    title = _resolve_doc_title(ir)
    body_html = ir.to_html_body(preserve_structure=preserve_structure).strip()
    if not body_html:
        body_html = "<p></p>"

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
blockquote {{ margin-left: 24pt; font-style: italic; }}
pre, code {{ font-family: Menlo, Courier, monospace; font-size: 10pt; }}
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
