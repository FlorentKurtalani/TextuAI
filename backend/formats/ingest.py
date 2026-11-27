"""Unified multi-format document & image ingestion into `DocumentIR`.

Supports:
- Documents: .pdf, .epub, .mobi, .azw3, .rtf, .txt, .md, .fdx
- Images: .png, .jpg, .jpeg, .heic, .tiff, .tif, .webp
All extracted text is strictly UTF-8 NFC normalized to preserve Albanian (ë, ç, Ë, Ç).
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import charset_normalizer
import ebooklib
import mobi
import pillow_heif
from bs4 import BeautifulSoup, Tag
from ebooklib import epub
from PIL import Image

from backend.formats.pdf_ingest import parse_pdf
from backend.ir import DocumentIR, DocumentMetadata, TextBlock, normalize_text

# Register HEIC/HEIF support globally for Pillow
pillow_heif.register_heif_opener()

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".heic", ".tiff", ".tif", ".webp"}
)

SUPPORTED_INPUT_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".epub", ".mobi", ".azw3", ".rtf", ".txt", ".md", ".fdx"} | IMAGE_EXTENSIONS
)

_BLANK_LINE_RE = re.compile(r"\n\s*\n")
_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)(?:\s+#+)?\s*$")
_HR_RE = re.compile(r"^\s*(?:---+|\*\*\*+|___+)\s*$")
_UL_RE = re.compile(r"^\s*[-*+•]\s+(.+)$")
_OL_RE = re.compile(r"^\s*\d+[.)]\s+(.+)$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_COCOA_P_FONT_RE = re.compile(r"p\.([A-Za-z0-9_-]+)\s*\{[^}]*font:\s*(\d+(?:\.\d+)?)px", re.IGNORECASE)

_FDX_TYPE_MAP: dict[str, str] = {
    "scene heading": "scene_heading",
    "action": "action",
    "character": "character",
    "parenthetical": "parenthetical",
    "dialogue": "dialogue",
    "transition": "transition",
    "shot": "scene_heading",
}


def _decode_bytes(raw: bytes) -> str:
    """Decode raw bytes as UTF-8 (stripping BOM), falling back to charset_normalizer."""
    try:
        return normalize_text(raw.decode("utf-8-sig"))
    except UnicodeDecodeError:
        best = charset_normalizer.from_bytes(raw).best()
        if best is not None:
            return normalize_text(str(best))
        return normalize_text(raw.decode("utf-8", errors="replace"))


def _clean_html_text(text: str) -> str:
    """Normalize inline whitespace from extracted HTML elements."""
    normalized = normalize_text(text).replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in normalized.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def _parse_cocoa_font_sizes(soup: BeautifulSoup) -> dict[str, float]:
    """Extract `p.<class>` pixel font sizes emitted by macOS Cocoa HTML Writer (`textutil`)."""
    sizes: dict[str, float] = {}
    for style_tag in soup.find_all("style"):
        css = style_tag.get_text() or ""
        for cls_name, px_str in _COCOA_P_FONT_RE.findall(css):
            try:
                sizes[cls_name] = float(px_str)
            except ValueError:
                continue
    return sizes


def _html_to_blocks(html_str: str, *, detect_cocoa_headings: bool = False) -> tuple[list[TextBlock], str]:
    """Convert an HTML document fragment into semantic `TextBlock`s plus optional `<title>`."""
    soup = BeautifulSoup(normalize_text(html_str), "html.parser")

    title_text = ""
    if soup.title and soup.title.string:
        title_text = _clean_html_text(soup.title.string)

    cocoa_sizes: dict[str, float] = {}
    cocoa_body_size = 12.0
    if detect_cocoa_headings:
        cocoa_sizes = _parse_cocoa_font_sizes(soup)
        if cocoa_sizes:
            p_counts: Counter[float] = Counter()
            for p_tag in soup.find_all("p"):
                for cls in p_tag.get("class") or []:
                    if cls in cocoa_sizes:
                        p_counts[cocoa_sizes[cls]] += max(1, len(p_tag.get_text(strip=True)))
            if p_counts:
                cocoa_body_size = p_counts.most_common(1)[0][0]

    for tag in soup.find_all(["script", "style", "noscript", "head"]):
        tag.decompose()

    root = soup.body if soup.body is not None else soup
    blocks: list[TextBlock] = []
    block_tags = ("h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "pre", "hr")

    for el in root.find_all(block_tags):
        if not isinstance(el, Tag):
            continue
        name = el.name.lower()

        # Avoid duplicating nested <p> inside <blockquote> or <li>
        if name == "p" and el.find_parent(["blockquote", "li", "pre"]) is not None:
            continue
        # Avoid duplicating nested block elements inside <pre>
        if name != "pre" and el.find_parent("pre") is not None:
            continue

        if name == "hr":
            blocks.append(TextBlock(kind="hr", text=""))
            continue

        if name == "pre":
            code_text = normalize_text(el.get_text()).strip("\n")
            if code_text.strip():
                blocks.append(TextBlock(kind="code", text=code_text))
            continue

        text = _clean_html_text(el.get_text("\n"))
        if not text:
            continue

        if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            blocks.append(TextBlock(kind="heading", level=int(name[1]), text=text))
        elif name == "li":
            parent_list = el.find_parent(["ol", "ul"])
            li_kind = "ordered_list_item" if (parent_list is not None and parent_list.name.lower() == "ol") else "list_item"
            blocks.append(TextBlock(kind=li_kind, text=text))
        elif name == "blockquote":
            blocks.append(TextBlock(kind="blockquote", text=text))
        elif name == "p":
            is_heading = False
            heading_level = 2
            if detect_cocoa_headings and cocoa_sizes:
                p_classes = el.get("class") or []
                matched_sizes = [cocoa_sizes[c] for c in p_classes if c in cocoa_sizes]
                if matched_sizes and len(text) <= 180:
                    fs = matched_sizes[0]
                    has_bold = el.find(["b", "strong"]) is not None
                    if fs >= cocoa_body_size * 1.5:
                        is_heading = True
                        heading_level = 1
                    elif fs >= cocoa_body_size * 1.2 and has_bold:
                        is_heading = True
                        heading_level = 2
            if is_heading:
                blocks.append(TextBlock(kind="heading", level=heading_level, text=text, is_bold=True))
            else:
                blocks.append(TextBlock(kind="paragraph", text=text))

    # Fallback for flat HTML documents with only <div> or bare body text
    if not blocks:
        raw_text = _clean_html_text(root.get_text("\n"))
        for chunk in _BLANK_LINE_RE.split(raw_text):
            cleaned = chunk.strip()
            if cleaned:
                blocks.append(TextBlock(kind="paragraph", text=cleaned))

    return blocks, title_text


def _parse_epub(path: Path) -> DocumentIR:
    """Parse an EPUB archive via `ebooklib` + BeautifulSoup."""
    book = epub.read_epub(str(path), options={"ignore_ncx": True})

    titles = book.get_metadata("DC", "title")
    creators = book.get_metadata("DC", "creator")
    title = normalize_text(str(titles[0][0])).strip() if titles and titles[0] else ""
    author = normalize_text(", ".join(str(c[0]).strip() for c in creators if c and c[0])).strip()

    # Prefer spine order while skipping navigation/TOC items
    ordered_items: list[epub.EpubItem] = []
    seen_ids: set[str] = set()
    for spine_entry in getattr(book, "spine", []) or []:
        item_id = spine_entry[0] if isinstance(spine_entry, tuple) else str(spine_entry)
        if item_id == "nav" or item_id in seen_ids:
            continue
        item = book.get_item_with_id(item_id)
        if item is None:
            continue
        if isinstance(item, epub.EpubNav) or item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue
        seen_ids.add(item_id)
        ordered_items.append(item)

    if not ordered_items:
        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            if isinstance(item, epub.EpubNav):
                continue
            ordered_items.append(item)

    all_blocks: list[TextBlock] = []
    for item in ordered_items:
        raw_bytes = item.get_content()
        html_str = _decode_bytes(raw_bytes)
        ch_blocks, _ = _html_to_blocks(html_str)
        all_blocks.extend(ch_blocks)

    has_existing_cover = any(
        item.get_type() == ebooklib.ITEM_COVER
        or "cover" in str(getattr(item, "id", "")).lower()
        or "cover-image" in str(getattr(item, "properties", "")).lower()
        for item in book.get_items()
        if item.get_type() in (ebooklib.ITEM_COVER, ebooklib.ITEM_IMAGE)
    )

    ir = DocumentIR(
        metadata=DocumentMetadata(
            title=title,
            author=author,
            source_format="epub",
            source_filename=path.name,
        ),
        blocks=all_blocks,
        has_existing_cover=has_existing_cover,
    )
    ir.refresh_language()
    ir.snapshot_raw()
    return ir


def _parse_mobi(path: Path) -> DocumentIR:
    """Unpack MOBI/AZW3 with `mobi.extract` into a temp directory and parse HTML/EPUB."""
    source_fmt = path.suffix.lstrip(".").lower()
    tempdir, extracted_file = mobi.extract(str(path))
    try:
        extracted_path = Path(extracted_file)
        ext = extracted_path.suffix.lower()

        if ext == ".epub":
            ir = _parse_epub(extracted_path)
            ir.metadata.source_format = source_fmt
            ir.metadata.source_filename = path.name
            ir.raw_markdown = ""
            ir.refresh_language()
            ir.snapshot_raw()
            return ir

        if ext == ".pdf":
            ir = parse_pdf(extracted_path)
            ir.metadata.source_format = source_fmt
            ir.metadata.source_filename = path.name
            ir.raw_markdown = ""
            ir.refresh_language()
            ir.snapshot_raw()
            return ir

        html_str = _decode_bytes(extracted_path.read_bytes())
        blocks, title = _html_to_blocks(html_str)
        ir = DocumentIR(
            metadata=DocumentMetadata(
                title=title,
                source_format=source_fmt,
                source_filename=path.name,
            ),
            blocks=blocks,
        )
        ir.refresh_language()
        ir.snapshot_raw()
        return ir
    finally:
        shutil.rmtree(tempdir, ignore_errors=True)


def _parse_rtf(path: Path) -> DocumentIR:
    """Convert RTF to UTF-8 HTML using macOS `/usr/bin/textutil` and parse blocks."""
    proc = subprocess.run(
        ["/usr/bin/textutil", "-convert", "html", "-stdout", str(path)],
        capture_output=True,
        check=True,
    )
    html_str = _decode_bytes(proc.stdout)
    blocks, title = _html_to_blocks(html_str, detect_cocoa_headings=True)

    ir = DocumentIR(
        metadata=DocumentMetadata(
            title=title,
            source_format="rtf",
            source_filename=path.name,
        ),
        blocks=blocks,
    )
    ir.refresh_language()
    ir.snapshot_raw()
    return ir


def _extract_fdx_paragraph_text(para: ET.Element) -> str:
    """Concatenate `<Text>` children inside a Final Draft `<Paragraph>` element."""
    text_nodes = para.findall("Text")
    if text_nodes:
        raw = "".join("".join(node.itertext()) for node in text_nodes)
    else:
        raw = "".join(para.itertext())
    return normalize_text(raw).strip()


def _parse_fdx(path: Path) -> DocumentIR:
    """Parse Final Draft XML (`.fdx`) preserving screenplay element semantics and TitlePage metadata."""
    xml_text = _decode_bytes(path.read_bytes())
    root = ET.fromstring(xml_text)

    title = ""
    author = ""
    title_page = root.find("TitlePage")
    if title_page is not None:
        for para in title_page.findall(".//Paragraph"):
            ptype = (para.attrib.get("Type") or "").strip().lower()
            text = _extract_fdx_paragraph_text(para)
            if not text:
                continue
            if ptype == "title" and not title:
                title = text
            elif ptype in ("author", "authors") and not author:
                author = text

    blocks: list[TextBlock] = []
    content_el = root.find("Content")
    if content_el is not None:
        for para in content_el.findall("Paragraph"):
            ptype = (para.attrib.get("Type") or "").strip().lower()
            text = _extract_fdx_paragraph_text(para)
            if not text:
                continue
            kind = _FDX_TYPE_MAP.get(ptype, "action")
            blocks.append(TextBlock(kind=kind, text=text))

    ir = DocumentIR(
        metadata=DocumentMetadata(
            title=title,
            author=author,
            source_format="fdx",
            source_filename=path.name,
            is_screenplay=True,
        ),
        blocks=blocks,
    )
    ir.refresh_language()
    ir.snapshot_raw()
    return ir


def _parse_txt(path: Path) -> DocumentIR:
    """Parse plain text into paragraph blocks split on blank lines."""
    text = _decode_bytes(path.read_bytes()).strip()
    blocks: list[TextBlock] = []
    if text:
        for chunk in _BLANK_LINE_RE.split(text):
            cleaned = chunk.strip()
            if cleaned:
                blocks.append(TextBlock(kind="paragraph", text=cleaned))

    ir = DocumentIR(
        metadata=DocumentMetadata(
            source_format="txt",
            source_filename=path.name,
        ),
        blocks=blocks,
    )
    ir.refresh_language()
    ir.snapshot_raw()
    return ir


def _parse_md(path: Path) -> DocumentIR:
    """Parse Markdown into structured headings, lists, blockquotes, code blocks, HRs, and paragraphs."""
    text = _decode_bytes(path.read_bytes())
    lines = text.splitlines()

    blocks: list[TextBlock] = []
    para_buf: list[str] = []
    quote_buf: list[str] = []
    in_code = False
    code_fence = ""
    code_buf: list[str] = []
    title = ""

    def flush_para() -> None:
        if para_buf:
            joined = "\n".join(para_buf).strip()
            if joined:
                blocks.append(TextBlock(kind="paragraph", text=joined))
            para_buf.clear()

    def flush_quote() -> None:
        if quote_buf:
            joined = "\n".join(quote_buf).strip()
            if joined:
                blocks.append(TextBlock(kind="blockquote", text=joined))
            quote_buf.clear()

    for line in lines:
        if in_code:
            if line.strip().startswith(code_fence):
                blocks.append(TextBlock(kind="code", text="\n".join(code_buf)))
                code_buf.clear()
                in_code = False
                code_fence = ""
            else:
                code_buf.append(line)
            continue

        fence_match = _FENCE_RE.match(line)
        if fence_match:
            flush_para()
            flush_quote()
            in_code = True
            code_fence = fence_match.group(1)
            continue

        if not line.strip():
            flush_para()
            flush_quote()
            continue

        if _HR_RE.match(line):
            flush_para()
            flush_quote()
            blocks.append(TextBlock(kind="hr", text=""))
            continue

        heading_match = _ATX_HEADING_RE.match(line)
        if heading_match:
            flush_para()
            flush_quote()
            lvl = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()
            if lvl == 1 and not title:
                title = heading_text
            blocks.append(TextBlock(kind="heading", level=lvl, text=heading_text))
            continue

        if line.lstrip().startswith(">"):
            flush_para()
            stripped_q = line.lstrip()[1:]
            if stripped_q.startswith(" "):
                stripped_q = stripped_q[1:]
            quote_buf.append(stripped_q)
            continue

        flush_quote()

        ul_match = _UL_RE.match(line)
        if ul_match:
            flush_para()
            blocks.append(TextBlock(kind="list_item", text=ul_match.group(1).strip()))
            continue

        ol_match = _OL_RE.match(line)
        if ol_match:
            flush_para()
            blocks.append(TextBlock(kind="ordered_list_item", text=ol_match.group(1).strip()))
            continue

        para_buf.append(line.rstrip())

    if in_code and code_buf:
        blocks.append(TextBlock(kind="code", text="\n".join(code_buf)))
    flush_para()
    flush_quote()

    ir = DocumentIR(
        metadata=DocumentMetadata(
            title=title,
            source_format="md",
            source_filename=path.name,
        ),
        blocks=blocks,
    )
    ir.refresh_language()
    ir.snapshot_raw()
    return ir


def _parse_image(
    path: Path,
    ocr_callback: Callable[[bytes], str] | None = None,
    ocr_enabled: bool = True,
) -> DocumentIR:
    """Open an image (PNG/JPEG/HEIC/TIFF/WebP), convert to RGB PNG bytes, and run OCR."""
    pillow_heif.register_heif_opener()
    Image.MAX_IMAGE_PIXELS = None

    with Image.open(path) as img:
        w, h = img.size
        if max(w, h) > 1600:
            scale = 1600.0 / float(max(w, h))
            img = img.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[-1])
            rgb = background
        else:
            rgb = img.convert("RGB")

        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        png_bytes = buf.getvalue()

    ir = DocumentIR(
        metadata=DocumentMetadata(
            source_format=path.suffix.lstrip(".").lower(),
            source_filename=path.name,
            page_count=1,
        )
    )
    ir.clean_stats.ocr_pages = 1

    if ocr_enabled and ocr_callback is not None:
        ocr_text = normalize_text(ocr_callback(png_bytes) or "").strip()
        if ocr_text:
            for chunk in _BLANK_LINE_RE.split(ocr_text):
                cleaned = chunk.strip()
                if cleaned:
                    ir.blocks.append(
                        TextBlock(kind="paragraph", text=cleaned, page=1, is_ocr=True)
                    )

    ir.refresh_language()
    ir.snapshot_raw()
    return ir


def ingest_file(
    path: Path,
    ocr_callback: Callable[[bytes], str] | None = None,
    ocr_enabled: bool = True,
    *,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cancel_event: Any | None = None,
    max_pages: int | None = None,
    page_range: str | None = None,
    use_vision_boxes: bool = False,
    extract_figures: bool = True,
) -> DocumentIR:
    """Ingest any supported document or image into a normalized `DocumentIR`."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(file_path)

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_INPUT_EXTENSIONS:
        raise ValueError(f"Unsupported input format: {ext or file_path.name}")

    if ext == ".pdf":
        return parse_pdf(
            file_path,
            ocr_callback=ocr_callback,
            ocr_enabled=ocr_enabled,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            max_pages=max_pages,
            page_range=page_range,
            use_vision_boxes=use_vision_boxes,
            extract_figures=extract_figures,
        )
    if progress_callback is not None:
        progress_callback(1, 1, "ocr" if ext in IMAGE_EXTENSIONS else "analyzing")
    if ext == ".epub":
        res = _parse_epub(file_path)
    elif ext in (".mobi", ".azw3"):
        res = _parse_mobi(file_path)
    elif ext == ".rtf":
        res = _parse_rtf(file_path)
    elif ext == ".fdx":
        res = _parse_fdx(file_path)
    elif ext == ".txt":
        res = _parse_txt(file_path)
    elif ext == ".md":
        res = _parse_md(file_path)
    else:
        res = _parse_image(file_path, ocr_callback=ocr_callback, ocr_enabled=ocr_enabled)
    if progress_callback is not None:
        progress_callback(1, 1, "page_done")
    return res
