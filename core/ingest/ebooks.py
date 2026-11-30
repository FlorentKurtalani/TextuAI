"""Core ebook ingestion (`.epub`, `.mobi`, `.azw3`)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from bs4 import BeautifulSoup
from ebooklib import ITEM_DOCUMENT, epub

from core.ir import Block, DocumentIR, Metadata, normalize_text


def _html_to_blocks(html: str) -> list[Block]:
    soup = BeautifulSoup(html, "lxml")
    body = soup.body or soup
    out: list[Block] = []
    for tag in body.find_all(["h1", "h2", "h3", "h4", "p", "li", "blockquote"]):
        txt = normalize_text(tag.get_text(" ", strip=True)).strip()
        if not txt:
            continue
        name = tag.name.lower()
        if name in ("h1", "h2", "h3", "h4"):
            out.append(Block(kind="heading", level=int(name[1]), text=txt))
        elif name == "li":
            out.append(Block(kind="list_item", text=txt))
        elif name == "blockquote":
            out.append(Block(kind="blockquote", text=txt))
        else:
            out.append(Block(kind="paragraph", text=txt))
    return out


def ingest_epub(path: Path) -> DocumentIR:
    book = epub.read_epub(str(path))
    ir = DocumentIR(metadata=Metadata(source_format="epub", source_filename=path.name))
    titles = book.get_metadata("DC", "title")
    if titles and titles[0][0]:
        ir.metadata.title = normalize_text(str(titles[0][0])).strip()
    creators = book.get_metadata("DC", "creator")
    if creators and creators[0][0]:
        ir.metadata.author = normalize_text(str(creators[0][0])).strip()
    for item in book.get_items_of_type(ITEM_DOCUMENT):
        raw = item.get_content().decode("utf-8", errors="replace")
        ir.blocks.extend(_html_to_blocks(raw))
    ir.refresh_language()
    return ir


def ingest_mobi(path: Path) -> DocumentIR:
    import mobi  # type: ignore[import-untyped]

    tempdir = None
    try:
        tempdir, extracted = mobi.extract(str(path))
        ex_path = Path(extracted)
        if ex_path.suffix.lower() == ".epub":
            ir = ingest_epub(ex_path)
            ir.metadata.source_format = path.suffix.lower().lstrip(".")
            ir.metadata.source_filename = path.name
            return ir
        raw = ex_path.read_text(encoding="utf-8", errors="replace")
        ir = DocumentIR(
            metadata=Metadata(source_format=path.suffix.lower().lstrip("."), source_filename=path.name),
            blocks=_html_to_blocks(raw),
        )
        ir.refresh_language()
        return ir
    finally:
        if tempdir:
            shutil.rmtree(tempdir, ignore_errors=True)


__all__ = ["ingest_epub", "ingest_mobi"]
