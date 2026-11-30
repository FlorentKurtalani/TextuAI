"""Core 5-format exporter (`TXT`, `MD`, `PDF`, `EPUB`, `RTF` via `/usr/bin/textutil`)."""

from __future__ import annotations

import html
import subprocess
import tempfile
import uuid
from pathlib import Path

import pymupdf
from ebooklib import epub

from core.ir import DocumentIR, normalize_text

SUPPORTED_OUTPUT_FORMATS: tuple[str, ...] = ("txt", "md", "pdf", "epub", "rtf")


def _blocks_to_html(doc: DocumentIR, *, preserve_structure: bool = True) -> str:
    title = html.escape(doc.metadata.title or Path(doc.metadata.source_filename or "Document").stem)
    parts: list[str] = []
    for blk in doc.blocks:
        txt = html.escape(blk.text.strip())
        if not txt and blk.kind != "hr":
            continue
        if not preserve_structure:
            parts.append(f"<p>{txt}</p>")
            continue
        if blk.kind == "heading":
            lvl = max(1, min(6, blk.level or 2))
            parts.append(f"<h{lvl}>{txt}</h{lvl}>")
        elif blk.kind == "blockquote":
            parts.append(f"<blockquote><p>{txt}</p></blockquote>")
        elif blk.kind == "hr":
            parts.append("<hr/>")
        else:
            parts.append(f"<p>{txt}</p>")

    if doc.footnotes:
        parts.append("<hr/><section class=\"footnotes\">")
        for fn in doc.footnotes:
            parts.append(f"<p class=\"footnote\">{html.escape(fn.text.strip())}</p>")
        parts.append("</section>")

    body = "\n".join(parts) or "<p></p>"
    return (
        "<!DOCTYPE html>\n"
        f"<html lang=\"{html.escape(doc.metadata.language or 'en')}\">\n"
        "<head><meta charset=\"utf-8\"/><title>"
        f"{title}</title>\n"
        "<style>"
        "body{font-family:Georgia,serif;font-size:11pt;line-height:1.55;margin:1.8cm;color:#111;}"
        "h1,h2,h3{font-family:-apple-system,Helvetica,sans-serif;page-break-after:avoid;}"
        "p{margin:0 0 0.7em 0;text-align:left;}"
        ".footnote{font-size:9.5pt;color:#444;}"
        "</style></head><body>\n"
        f"{body}\n</body></html>"
    )


def export_document(
    doc: DocumentIR,
    fmt: str,
    out_path: Path,
    *,
    preserve_structure: bool = True,
) -> Path:
    """Export Core `DocumentIR` to `txt`, `md`, `pdf`, `epub`, or `rtf`."""
    target_fmt = fmt.lower().strip().lstrip(".")
    if target_fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(f"Unsupported output format '{fmt}'. Choose from: {', '.join(SUPPORTED_OUTPUT_FORMATS)}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if target_fmt == "txt":
        out.write_text(doc.to_plain_text(preserve_structure=preserve_structure) + "\n", encoding="utf-8")
        return out

    if target_fmt == "md":
        out.write_text(doc.to_markdown(preserve_structure=preserve_structure) + "\n", encoding="utf-8")
        return out

    html_doc = _blocks_to_html(doc, preserve_structure=preserve_structure)

    if target_fmt == "rtf":
        with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w", encoding="utf-8") as tmp:
            tmp.write(html_doc)
            tmp_html = Path(tmp.name)
        try:
            proc = subprocess.run(
                ["/usr/bin/textutil", "-convert", "rtf", "-output", str(out), str(tmp_html)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"textutil RTF write failed: {(proc.stderr or '').strip()}")
        finally:
            tmp_html.unlink(missing_ok=True)
        return out

    if target_fmt == "pdf":
        story = pymupdf.Story(html=html_doc)
        writer = pymupdf.DocumentWriter(str(out))
        mediabox = pymupdf.paper_rect("a4")
        where = mediabox + (54, 54, -54, -54)
        more = 1
        while more:
            dev = writer.begin_page(mediabox)
            more, _ = story.place(where)
            story.draw(dev)
            writer.end_page()
        writer.close()
        return out

    # EPUB3
    book = epub.EpubBook()
    book.set_identifier(f"textuai-{uuid.uuid4().hex[:12]}")
    book.set_title(normalize_text(doc.metadata.title or out.stem))
    book.set_language(doc.metadata.language or "en")
    if doc.metadata.author:
        book.add_author(normalize_text(doc.metadata.author))

    # Optional sidecar cover payload (zero plugin imports in Core!)
    cover_ext = doc.extensions.get("auto_cover")
    if isinstance(cover_ext, dict) and isinstance(cover_ext.get("cover_bytes"), (bytes, bytearray)):
        book.set_cover("cover.png", bytes(cover_ext["cover_bytes"]))

    ch = epub.EpubHtml(
        title=normalize_text(doc.metadata.title or out.stem),
        file_name="content.xhtml",
        lang=doc.metadata.language or "en",
    )
    ch.content = html_doc.encode("utf-8")
    book.add_item(ch)
    book.toc = (ch,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", ch]
    epub.write_epub(str(out), book, {})
    return out


__all__ = ["SUPPORTED_OUTPUT_FORMATS", "export_document"]
