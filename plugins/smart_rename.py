"""Phase 2 Plugin — Smart Rename for Kindle & Custom Templates (`plugins/smart_rename.py`).

Clean, deterministic author/title extraction & filename formatter (~110 LOC).
Strictly preserves Albanian `ë`/`ç` and never confuses Translator/Editor/Publisher as Author/Title.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from core.ir import DocumentIR, normalize_text

_FS_HAZARD_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
_LEADING_NUM_RE = re.compile(r"^\d{1,4}\s*[-_.]\s*")
_NON_AUTHOR_CUE_RE = re.compile(
    r"^(?:përkth|shqipër|drejtues|redaktor|lektor|shtëpia\s+botuese|botues|kolana|isbn|copyright|©|të\s+drejtën)",
    re.IGNORECASE,
)


def sanitize_filename(name: str) -> str:
    cleaned = _FS_HAZARD_RE.sub("", normalize_text(name))
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._-")
    return cleaned[:120] or "document"


def extract_author_title(doc: DocumentIR) -> tuple[str, str]:
    """Deterministically resolve `(author, title)` from metadata, filename, or opening blocks."""
    author = normalize_text(doc.metadata.author or "").strip()
    title = normalize_text(doc.metadata.title or "").strip()

    # Fallback 1: clean source filename (`77-Etika e Autenticitetit - Charles Taylor.pdf`)
    stem = Path(doc.metadata.source_filename or "").stem
    stem = _LEADING_NUM_RE.sub("", stem).strip()
    if " - " in stem and (not author or not title):
        left, right = [p.strip() for p in stem.split(" - ", 1)]
        if not title and left:
            title = left
        if not author and right and len(right.split()) <= 4:
            author = right
    elif not title and stem:
        title = stem

    # Fallback 2: first heading in document if title still empty
    if not title:
        for blk in doc.blocks[:12]:
            if blk.kind == "heading" and not _NON_AUTHOR_CUE_RE.match(blk.text.strip()):
                title = blk.text.strip()
                break

    return sanitize_filename(author) if author else "", sanitize_filename(title) if title else ""


def format_smart_stem(author: str, title: str, *, mode: str = "kindle", template: str = "{Author} - {Title}") -> str:
    if mode == "kindle":
        if author and title:
            return sanitize_filename(f"{author} - {title}")
        return sanitize_filename(title or author or "document")
    tpl = template or "{Author} - {Title}"
    rendered = tpl.replace("{Author}", author).replace("{Title}", title)
    rendered = re.sub(r"\(\s*\)", "", rendered)
    rendered = re.sub(r"^\s*[-–—]+\s*|\s*[-–—]+\s*$", "", rendered)
    return sanitize_filename(rendered or title or author or "document")


class SmartRenamePlugin:
    id = "smart_rename"
    name = "Smart Rename"
    hook = "post_clean"

    def is_available(self) -> bool:
        return True

    def transform(self, doc: DocumentIR, config: dict[str, Any]) -> DocumentIR:
        mode = str(config.get("mode") or "kindle").strip().lower()
        template = str(config.get("template") or "{Author} - {Title}")
        author, title = extract_author_title(doc)
        if author and not doc.metadata.author:
            doc.metadata.author = author
        if title and not doc.metadata.title:
            doc.metadata.title = title
        suggested = format_smart_stem(author, title, mode=mode, template=template)
        doc.extensions["smart_rename"] = {
            "author": author,
            "title": title,
            "suggested_stem": suggested,
            "mode": mode,
        }
        return doc


__all__ = ["SmartRenamePlugin", "extract_author_title", "format_smart_stem"]
