"""Core text document ingestion (`.rtf` via `/usr/bin/textutil`, `.txt`, `.md`, `.fdx`)."""

from __future__ import annotations

import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from core.ir import Block, DocumentIR, Metadata, normalize_text

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")


def _read_text_safe(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return normalize_text(raw.decode(enc))
        except UnicodeDecodeError:
            continue
    return normalize_text(raw.decode("utf-8", errors="replace"))


def ingest_txt(path: Path) -> DocumentIR:
    text = _read_text_safe(path)
    blocks = [Block(kind="paragraph", text=p.strip()) for p in re.split(r"\n\s*\n", text) if p.strip()]
    ir = DocumentIR(metadata=Metadata(source_format="txt", source_filename=path.name), blocks=blocks)
    ir.refresh_language()
    return ir


def ingest_md(path: Path) -> DocumentIR:
    text = _read_text_safe(path)
    blocks: list[Block] = []
    for chunk in re.split(r"\n\s*\n", text):
        s = chunk.strip()
        if not s:
            continue
        m = _MD_HEADING_RE.match(s)
        if m:
            blocks.append(Block(kind="heading", level=len(m.group(1)), text=m.group(2).strip()))
        elif s.startswith("> "):
            blocks.append(Block(kind="blockquote", text=s[2:].strip()))
        elif s in ("---", "***", "___"):
            blocks.append(Block(kind="hr", text=""))
        else:
            blocks.append(Block(kind="paragraph", text=s))
    ir = DocumentIR(metadata=Metadata(source_format="md", source_filename=path.name), blocks=blocks)
    ir.refresh_language()
    return ir


def ingest_rtf(path: Path) -> DocumentIR:
    proc = subprocess.run(
        ["/usr/bin/textutil", "-convert", "txt", "-stdout", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"textutil RTF read failed: {(proc.stderr or '').strip()}")
    text = normalize_text(proc.stdout)
    blocks = [Block(kind="paragraph", text=p.strip()) for p in re.split(r"\n\s*\n", text) if p.strip()]
    ir = DocumentIR(metadata=Metadata(source_format="rtf", source_filename=path.name), blocks=blocks)
    ir.refresh_language()
    return ir


def ingest_fdx(path: Path) -> DocumentIR:
    tree = ET.parse(str(path))
    root = tree.getroot()
    type_map = {
        "Scene Heading": "scene_heading",
        "Action": "action",
        "Character": "character",
        "Dialogue": "dialogue",
        "Parenthetical": "parenthetical",
        "Transition": "transition",
    }
    blocks: list[Block] = []
    for para in root.findall(".//Content/Paragraph"):
        ptype = para.attrib.get("Type", "Action")
        txt = normalize_text("".join(t.text or "" for t in para.findall("Text"))).strip()
        if not txt:
            continue
        kind = type_map.get(ptype, "action")
        blocks.append(Block(kind=kind, text=txt))  # type: ignore[arg-type]
    ir = DocumentIR(
        metadata=Metadata(source_format="fdx", source_filename=path.name, is_screenplay=True),
        blocks=blocks,
    )
    ir.refresh_language()
    return ir


__all__ = ["ingest_fdx", "ingest_md", "ingest_rtf", "ingest_txt"]
