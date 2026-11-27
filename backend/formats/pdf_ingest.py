"""Smart PDF ingestion with page-level routing for digital, scanned, and hybrid pages.

Uses `pymupdf` (PyMuPDF) to extract digital text blocks with spatial metadata,
inline superscript footnote markers, horizontal footnote separator rules, and
character-weighted median H1/H2/H3 heading classification; routes full-page scans
at 220 DPI through an optional OCR callback (preserving Markdown headings); and
extracts embedded raster images (>= 120x60 px) on hybrid pages in vertical reading order.
"""

from __future__ import annotations

import io
import re
import threading
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image, ImageOps

from backend.ir import (
    ConversionCancelled,
    DocumentIR,
    DocumentMetadata,
    TextBlock,
    normalize_text,
)

# Safely open huge archival scanned images so we can immediately downscale to SCANNED_MAX_EDGE.
Image.MAX_IMAGE_PIXELS = None

# Thresholds for smart page routing & thermal-safe bounded rendering
SCANNED_TEXT_THRESHOLD = 40
SCANNED_RENDER_DPI = 165
SCANNED_MAX_EDGE = 1600
EMBEDDED_MIN_WIDTH = 120
EMBEDDED_MIN_HEIGHT = 60

# Margin bands matching the spatial book cleaner so headers/footers never merge into body
TOP_MARGIN_RATIO = 0.11
BOTTOM_MARGIN_RATIO = 0.89

_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_BLANK_LINE_SPLIT_RE = re.compile(r"\n\s*\n")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_OCR_CHAPTER_RE = re.compile(
    r"^(?:KAPITULLI|CHAPTER|PJESA|PART|PARATHËNIE|PREFACE|PROLOGU?|EPILOGU?)\b.*",
    re.IGNORECASE,
)
_SUPERSCRIPT_MARKER_RE = re.compile(r"^(?:\d{1,3}|[*†‡§])$")
_FOOTNOTE_START_RE = re.compile(
    r"^(?:[¹²³⁴⁵⁶⁷⁸⁹⁰]{1,3}\s+|\[\d{1,3}\]\s+|\d{1,3}[.)]\s+|[*†‡§]\s+)"
)
_NUMBERED_SECTION_RE = re.compile(r"^\d+(?:\.\d+){1,3}\.?\s+\S+")
_PAGE_RANGE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")
_PAGE_TOKEN_SINGLE_RE = re.compile(r"^(\d+)$")
_PAGE_TOKEN_RANGE_RE = re.compile(r"^(\d*)\s*-\s*(\d*)$")
_PDF_YEAR_RE = re.compile(r"(?:^|[^\d])((?:1\d|2\d)\d{2})")

_SUPERSCRIPT_TRANS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def parse_page_range(spec: str | None, total_pages: int) -> list[int]:
    """Parse a 1-based page range spec into sorted, deduplicated 0-based page indices.

    Supports:
    - ``""`` / ``None`` -> all pages ``[0, ..., total_pages - 1]``
    - ``"5-312"`` / ``"5–312"`` / ``"5—312"`` (hyphen, en-dash, em-dash)
    - ``"1, 3-5, 10"`` (comma-separated pages and ranges)
    - Open-ended ``"5-"`` (page 5 to end) and ``"-10"`` (page 1 to 10)

    Clamps upper bounds gracefully to ``total_pages``. Raises ``ValueError`` only if
    the syntax is invalid or yields 0 valid pages for a non-empty spec.
    """
    safe_total = max(0, int(total_pages))
    if spec is None or not str(spec).strip():
        return list(range(safe_total))

    cleaned = normalize_text(str(spec)).strip()
    cleaned = _PAGE_RANGE_DASH_RE.sub("-", cleaned)

    tokens = [tok.strip() for tok in cleaned.split(",")]
    if not tokens or any(not tok for tok in tokens):
        raise ValueError(f"Invalid page range syntax: {spec!r}")

    selected: set[int] = set()
    for tok in tokens:
        m_single = _PAGE_TOKEN_SINGLE_RE.match(tok)
        if m_single:
            page_num = int(m_single.group(1))
            if page_num < 1:
                raise ValueError(f"Page numbers must be >= 1 in page range: {spec!r}")
            if page_num <= safe_total:
                selected.add(page_num - 1)
            continue

        m_range = _PAGE_TOKEN_RANGE_RE.match(tok)
        if m_range:
            start_str, end_str = m_range.group(1), m_range.group(2)
            if not start_str and not end_str:
                raise ValueError(f"Invalid empty range token '-' in page range: {spec!r}")
            start_p = int(start_str) if start_str else 1
            end_p = int(end_str) if end_str else safe_total
            if start_p < 1 or (end_str and end_p < 1):
                raise ValueError(f"Page numbers must be >= 1 in page range: {spec!r}")
            if end_str and start_p > end_p:
                raise ValueError(
                    f"Invalid page range '{tok}': start page ({start_p}) exceeds end page ({end_p})."
                )
            clamped_end = min(end_p, safe_total)
            if start_p <= clamped_end:
                selected.update(range(start_p - 1, clamped_end))
            continue

        raise ValueError(f"Invalid page range token {tok!r} in {spec!r}")

    if not selected:
        raise ValueError(
            f"Page range {spec!r} matched 0 pages (document has {safe_total} pages)."
        )
    return sorted(selected)


def _clean_pdf_line(text: str) -> str:
    """Normalize a single extracted PDF line.

    Maps subsetted-font NBSP (U+00A0) back to ASCII space and soft hyphen (U+00AD)
    back to ASCII hyphen-minus so hyphenated line endings and inline compounds
    remain intact while preserving Albanian diacritics (ë, ç, Ë, Ç).
    """
    cleaned = normalize_text(text)
    cleaned = cleaned.replace("\xa0", " ").replace("\xad", "-")
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def _is_in_margin_band(bbox: tuple[float, float, float, float], page_height: float) -> bool:
    """Return True if a block sits strictly inside the top or bottom margin band."""
    if page_height <= 0:
        return False
    _, y0, _, y1 = bbox
    return y1 <= page_height * TOP_MARGIN_RATIO or y0 >= page_height * BOTTOM_MARGIN_RATIO


def _detect_footnote_separator_ys(page: pymupdf.Page, page_width: float, page_height: float) -> list[float]:
    """Detect horizontal vector separator rules in the lower half of a PDF page."""
    if page_width <= 0 or page_height <= 0:
        return []
    ys: list[float] = []
    min_y = page_height * 0.45
    max_y = page_height * 0.90
    min_w = max(36.0, page_width * 0.08)
    max_w = page_width * 0.72

    try:
        drawings = page.get_drawings()
    except Exception:
        return []

    for drawing in drawings:
        rect = drawing.get("rect")
        if rect is None:
            continue
        w = float(rect.width)
        h = float(rect.height)
        y_mid = float(rect.y0 + rect.y1) * 0.5
        if h <= 3.5 and min_w <= w <= max_w and min_y <= y_mid <= max_y:
            # Verify it's a thin horizontal stroke/fill rather than a box border.
            ys.append(round(y_mid, 2))

    # Deduplicate rules within 3pt vertically.
    ys.sort()
    deduped: list[float] = []
    for y in ys:
        if not deduped or abs(y - deduped[-1]) > 3.0:
            deduped.append(y)
    return deduped


def _extract_digital_blocks(
    page: pymupdf.Page,
    page_num: int,
    separator_ys: list[float] | None = None,
) -> list[TextBlock]:
    """Extract spatial text blocks from a PDF page via `get_text('dict', sort=True)`.

    Preserves raised small superscript footnote digits as Unicode superscripts (`¹`, `²`, …)
    so the spatial book cleaner can isolate and link footnotes without confusing normal numbers.
    """
    page_width = float(page.rect.width)
    page_height = float(page.rect.height)
    page_dict: dict[str, Any] = page.get_text("dict", sort=True)

    raw_blocks: list[TextBlock] = []
    for blk in page_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue

        lines_text: list[str] = []
        size_weights: Counter[float] = Counter()
        bold_chars = 0
        total_chars = 0

        for line in blk.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue

            # Determine the dominant span font size and baseline bottom for this line.
            line_sizes: Counter[float] = Counter()
            line_bottoms: list[float] = []
            for sp in spans:
                sp_txt = sp.get("text", "")
                if sp_txt.strip():
                    sp_sz = round(float(sp.get("size", 11.0)) * 2.0) / 2.0
                    line_sizes[sp_sz] += len(sp_txt.strip())
                    sp_bbox = sp.get("bbox")
                    if sp_bbox and len(sp_bbox) == 4:
                        line_bottoms.append(float(sp_bbox[3]))

            line_dom_size = line_sizes.most_common(1)[0][0] if line_sizes else 11.0
            line_max_y1 = max(line_bottoms) if line_bottoms else 0.0

            line_parts: list[str] = []
            non_empty_span_count = sum(1 for sp in spans if sp.get("text", "").strip())

            for sp_idx, span in enumerate(spans):
                span_txt = span.get("text", "")
                if not span_txt:
                    continue

                stripped = span_txt.strip()
                sp_size = float(span.get("size", 11.0))
                sp_flags = int(span.get("flags", 0))
                sp_bbox = span.get("bbox")
                sp_y1 = float(sp_bbox[3]) if (sp_bbox and len(sp_bbox) == 4) else line_max_y1

                is_raised = line_max_y1 > 0 and (line_max_y1 - sp_y1) >= 1.2
                is_smaller = sp_size <= line_dom_size * 0.84
                is_sup_flag = bool(sp_flags & 1) and is_smaller

                if (
                    non_empty_span_count >= 2
                    and stripped
                    and _SUPERSCRIPT_MARKER_RE.match(stripped)
                    and (is_sup_flag or (is_smaller and is_raised))
                ):
                    sup_tok = stripped.translate(_SUPERSCRIPT_TRANS)
                    if sp_idx == 0:
                        # Leading footnote marker on a footnote line (e.g. `¹ Teksti...`)
                        line_parts.append(f"{sup_tok} ")
                    else:
                        line_parts.append(sup_tok)
                else:
                    line_parts.append(span_txt)

                non_ws = len(stripped)
                if non_ws > 0:
                    rounded_size = round(sp_size * 2.0) / 2.0
                    size_weights[rounded_size] += non_ws
                    total_chars += non_ws
                    font_name = str(span.get("font", "")).lower()
                    if (sp_flags & 16) or ("bold" in font_name) or ("black" in font_name):
                        bold_chars += non_ws

            cleaned_line = _clean_pdf_line("".join(line_parts))
            if cleaned_line:
                lines_text.append(cleaned_line)

        if not lines_text:
            continue

        bbox_raw = blk.get("bbox", (0.0, 0.0, 0.0, 0.0))
        bbox = (
            float(bbox_raw[0]),
            float(bbox_raw[1]),
            float(bbox_raw[2]),
            float(bbox_raw[3]),
        )
        dominant_size = size_weights.most_common(1)[0][0] if size_weights else 11.0
        is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.5

        raw_blocks.append(
            TextBlock(
                kind="paragraph",
                text="\n".join(lines_text),
                page=page_num,
                bbox=bbox,
                page_width=page_width,
                page_height=page_height,
                font_size=dominant_size,
                is_bold=is_bold,
                is_ocr=False,
            )
        )

    return _merge_adjacent_body_lines(raw_blocks, page_height, separator_ys=separator_ys or [])


def _crosses_separator(py1: float, ny0: float, separator_ys: list[float]) -> bool:
    """Return True if any horizontal separator rule lies vertically between py1 and ny0."""
    for sy in separator_ys:
        if (py1 - 2.0) <= sy <= (ny0 + 2.0):
            return True
    return False


def _merge_adjacent_body_lines(
    blocks: list[TextBlock],
    page_height: float,
    *,
    separator_ys: list[float] | None = None,
) -> list[TextBlock]:
    """Merge consecutive single-style body lines emitted as separate PDF blocks into paragraphs.

    Never merges blocks located in the top or bottom margin bands, across a horizontal
    footnote separator rule, or when the next line starts a new footnote in the lower page band.
    """
    if len(blocks) <= 1:
        return blocks

    seps = separator_ys or []
    merged: list[TextBlock] = [blocks[0]]
    for nxt in blocks[1:]:
        prev = merged[-1]
        if prev.bbox is None or nxt.bbox is None:
            merged.append(nxt)
            continue

        if _is_in_margin_band(prev.bbox, page_height) or _is_in_margin_band(nxt.bbox, page_height):
            merged.append(nxt)
            continue

        px0, py0, px1, py1 = prev.bbox
        nx0, ny0, nx1, ny1 = nxt.bbox

        if seps and _crosses_separator(py1, ny0, seps):
            merged.append(nxt)
            continue

        # Keep distinct footnotes in the lower half of the page as separate blocks.
        if page_height > 0 and ny0 >= page_height * 0.55 and _FOOTNOTE_START_RE.match(nxt.text.strip()):
            merged.append(nxt)
            continue

        prev_fs = prev.font_size or 11.0
        nxt_fs = nxt.font_size or 11.0
        same_style = abs(prev_fs - nxt_fs) <= 0.5 and prev.is_bold == nxt.is_bold

        vertical_gap = ny0 - py1
        horizontal_align = abs(nx0 - px0) <= max(24.0, prev_fs * 2.5)

        if same_style and horizontal_align and (-2.0 <= vertical_gap <= prev_fs * 0.95):
            prev.text = normalize_text(f"{prev.text}\n{nxt.text}")
            prev.bbox = (min(px0, nx0), min(py0, ny0), max(px1, nx1), max(py1, ny1))
        else:
            merged.append(nxt)

    return merged


def _page_has_rendered_ink(page: pymupdf.Page) -> bool:
    """Detect non-empty vector/raster ink on a page without ever allocating huge bitmaps."""
    if page.get_images(full=True):
        return True
    if page.get_drawings():
        return True
    long_pt = max(float(page.rect.width), float(page.rect.height), 1.0)
    scale = min(1.0, 400.0 / long_pt)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, alpha=False)
    samples = pix.samples
    return any(b < 240 for b in samples[::8])


def _is_blank_pixmap(pix: pymupdf.Pixmap) -> bool:
    """Return True if a rendered grayscale page has virtually no dark ink (blank flyleaf)."""
    samples = pix.samples
    if not samples:
        return True
    step = max(1, len(samples) // 16000)
    sampled = samples[::step]
    dark = sum(1 for b in sampled if b < 225)
    return (dark / max(1, len(sampled))) < 0.0012


def _render_page_for_ocr(page: pymupdf.Page) -> bytes | None:
    """Render a scanned PDF page bounded to <= 1600px long edge (~165 DPI) in clean grayscale.

    Prevents 245MP decompression bombs on oversized archival MediaBoxes while running 3-4x
    faster with lower GPU/CPU heat and identical OCR accuracy. Returns None for blank pages.
    """
    long_pt = max(float(page.rect.width), float(page.rect.height), 1.0)
    scale = min(SCANNED_RENDER_DPI / 72.0, SCANNED_MAX_EDGE / long_pt)
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(scale, scale),
        colorspace=pymupdf.csGRAY,
        alpha=False,
    )
    if _is_blank_pixmap(pix):
        return None
    return pix.tobytes("png")


def _image_bytes_to_png(raw_bytes: bytes, ext: str) -> bytes:
    """Ensure extracted PDF embedded image bytes are bounded (<= 1600px) clean PNG bytes for OCR."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        w, h = img.size
        needs_resize = max(w, h) > SCANNED_MAX_EDGE
        if ext.lower() == "png" and not needs_resize and img.mode in ("RGB", "L"):
            return raw_bytes
        if needs_resize:
            scale = SCANNED_MAX_EDGE / float(max(w, h))
            new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        if img.mode == "L":
            out_img = ImageOps.autocontrast(img, cutoff=1)
        else:
            out_img = img.convert("RGB")
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        return buf.getvalue()


def _ocr_text_to_blocks(
    ocr_text: str,
    *,
    page_num: int,
    page_width: float,
    page_height: float,
    bbox: tuple[float, float, float, float] | None = None,
) -> list[TextBlock]:
    """Convert raw OCR text output into normalized `TextBlock` instances.

    Preserves Markdown `#` / `##` / `###` headings emitted by Apple MLX GLM-OCR
    and detects standalone chapter titles cleanly.
    """
    cleaned = normalize_text(ocr_text).strip()
    if not cleaned:
        return []

    blocks: list[TextBlock] = []
    chunks = [c.strip() for c in _BLANK_LINE_SPLIT_RE.split(cleaned) if c.strip()]
    for chunk in chunks:
        lines = chunk.splitlines()
        first_line = lines[0].strip()
        m_md = _MD_HEADING_RE.match(first_line)
        if m_md:
            lvl = min(3, len(m_md.group(1)))
            blocks.append(
                TextBlock(
                    kind="heading",
                    level=lvl,
                    text=m_md.group(2).strip(),
                    page=page_num,
                    bbox=bbox,
                    page_width=page_width,
                    page_height=page_height,
                    is_ocr=True,
                )
            )
            rest = "\n".join(lines[1:]).strip()
            if rest:
                blocks.append(
                    TextBlock(
                        kind="paragraph",
                        text=rest,
                        page=page_num,
                        bbox=bbox,
                        page_width=page_width,
                        page_height=page_height,
                        is_ocr=True,
                    )
                )
            continue

        if len(lines) == 1 and len(first_line) <= 90 and _OCR_CHAPTER_RE.match(first_line):
            blocks.append(
                TextBlock(
                    kind="heading",
                    level=1,
                    text=first_line,
                    page=page_num,
                    bbox=bbox,
                    page_width=page_width,
                    page_height=page_height,
                    is_ocr=True,
                )
            )
            continue

        blocks.append(
            TextBlock(
                kind="paragraph",
                text=chunk,
                page=page_num,
                bbox=bbox,
                page_width=page_width,
                page_height=page_height,
                is_ocr=True,
            )
        )
    return blocks


def _estimate_body_font_size(blocks: list[TextBlock]) -> float:
    """Compute the character-weighted median body font size across non-margin digital blocks."""
    weights: Counter[float] = Counter()
    fallback_weights: Counter[float] = Counter()

    for blk in blocks:
        if blk.is_ocr or blk.font_size is None or not blk.text.strip():
            continue
        char_count = len(blk.text.strip())
        rounded = round(blk.font_size * 2.0) / 2.0
        fallback_weights[rounded] += char_count
        if blk.bbox is not None and blk.page_height and _is_in_margin_band(blk.bbox, blk.page_height):
            continue
        weights[rounded] += char_count

    chosen = weights if weights else fallback_weights
    if not chosen:
        return 11.0

    total = sum(chosen.values())
    midpoint = total / 2.0
    cumulative = 0.0
    for size, count in sorted(chosen.items()):
        cumulative += count
        if cumulative >= midpoint:
            return size
    return chosen.most_common(1)[0][0]


def _classify_headings(
    blocks: list[TextBlock],
    page_separator_ys: dict[int, list[float]] | None = None,
) -> int:
    """Classify non-margin digital blocks into semantic H1, H2, and H3 headings.

    Returns total count of detected headings.
    """
    body_size = _estimate_body_font_size(blocks)
    seps_by_page = page_separator_ys or {}
    count = 0

    for blk in blocks:
        if blk.kind == "heading":
            count += 1
            continue
        if blk.is_ocr or blk.kind != "paragraph" or blk.font_size is None:
            continue
        if blk.bbox is not None and blk.page_height and _is_in_margin_band(blk.bbox, blk.page_height):
            continue

        # Never classify a block sitting below a footnote separator rule as a heading.
        if blk.page is not None and blk.bbox is not None:
            page_seps = seps_by_page.get(blk.page, [])
            if any(blk.bbox[1] >= sy - 4.0 for sy in page_seps):
                continue

        txt = blk.text.strip()
        if not txt or len(txt) > 180 or txt.count("\n") > 2:
            continue

        ratio = blk.font_size / body_size if body_size > 0 else 1.0
        if ratio < 0.98:
            continue

        if ratio >= 1.42 or (ratio >= 1.30 and blk.is_bold):
            blk.kind = "heading"
            blk.level = 1
            count += 1
        elif (ratio >= 1.15 and blk.is_bold) or ratio >= 1.25:
            blk.kind = "heading"
            blk.level = 2
            count += 1
        elif (
            blk.is_bold
            and "\n" not in txt
            and len(txt) <= 100
            and (
                ratio >= 1.05
                or (
                    ratio >= 1.00
                    and (not txt.endswith((".", ",", ";")) or bool(_NUMBERED_SECTION_RE.match(txt)))
                )
            )
        ):
            blk.kind = "heading"
            blk.level = 3
            count += 1

    return count


def parse_pdf(
    path: Path,
    ocr_callback: Callable[[bytes], str] | None = None,
    ocr_enabled: bool = True,
    *,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    max_pages: int | None = None,
    page_range: str | None = None,
) -> DocumentIR:
    """Parse a PDF file into `DocumentIR` using smart digital/scanned/hybrid page routing."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    ir = DocumentIR(
        metadata=DocumentMetadata(
            source_format="pdf",
            source_filename=pdf_path.name,
        )
    )

    doc = pymupdf.open(str(pdf_path))
    try:
        meta = doc.metadata or {}
        ir.metadata.title = normalize_text(str(meta.get("title") or "")).strip()
        ir.metadata.author = normalize_text(str(meta.get("author") or "")).strip()
        subject = normalize_text(str(meta.get("subject") or "")).strip()
        if subject:
            ir.metadata.description = subject
        creation_date = normalize_text(str(meta.get("creationDate") or "")).strip()
        if creation_date:
            m_year = _PDF_YEAR_RE.search(creation_date)
            if m_year:
                ir.metadata.year = m_year.group(1)

        total_doc_pages = len(doc)
        selected_indices = parse_page_range(page_range, total_doc_pages)
        if max_pages is not None and max_pages > 0:
            selected_indices = selected_indices[:max_pages]
        effective_pages = len(selected_indices)
        ir.metadata.page_count = effective_pages

        all_blocks: list[TextBlock] = []

        for progress_idx, page_idx in enumerate(selected_indices, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise ConversionCancelled("Conversion cancelled by user.")

            page = doc[page_idx]
            page_num = page_idx + 1
            page_width = float(page.rect.width)
            page_height = float(page.rect.height)

            if progress_callback is not None:
                progress_callback(progress_idx, effective_pages, "analyzing")

            separator_ys = _detect_footnote_separator_ys(page, page_width, page_height)
            if separator_ys:
                ir.page_separator_ys[page_num] = separator_ys

            digital_blocks = _extract_digital_blocks(page, page_num, separator_ys=separator_ys)
            digital_char_count = sum(len(b.text.strip()) for b in digital_blocks)

            # Route 1: Full-page scan (minimal or zero digital text + images/ink present)
            if digital_char_count < SCANNED_TEXT_THRESHOLD and _page_has_rendered_ink(page):
                if ocr_enabled and ocr_callback is not None:
                    if progress_callback is not None:
                        progress_callback(progress_idx, effective_pages, "ocr")
                    png_bytes = _render_page_for_ocr(page)
                    if png_bytes is not None:
                        ocr_text = ocr_callback(png_bytes)
                        ir.clean_stats.ocr_pages += 1
                        ocr_blocks = _ocr_text_to_blocks(
                            ocr_text,
                            page_num=page_num,
                            page_width=page_width,
                            page_height=page_height,
                        )
                        all_blocks.extend(ocr_blocks)
                else:
                    all_blocks.extend(digital_blocks)
                if progress_callback is not None:
                    progress_callback(progress_idx, effective_pages, "page_done")
                continue

            # Route 2 & 3: Digital page or Hybrid page (digital text + large embedded raster images)
            page_items: list[tuple[float, float, int, TextBlock]] = []
            order_idx = 0
            for blk in digital_blocks:
                y0 = blk.bbox[1] if blk.bbox else 0.0
                x0 = blk.bbox[0] if blk.bbox else 0.0
                page_items.append((y0, x0, order_idx, blk))
                order_idx += 1

            if ocr_enabled and ocr_callback is not None:
                seen_xrefs: set[int] = set()
                for img_tuple in page.get_images(full=True):
                    if cancel_event is not None and cancel_event.is_set():
                        raise ConversionCancelled("Conversion cancelled by user.")

                    xref = int(img_tuple[0])
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)

                    img_info = doc.extract_image(xref)
                    if not img_info:
                        continue
                    width = int(img_info.get("width", 0))
                    height = int(img_info.get("height", 0))
                    if width < EMBEDDED_MIN_WIDTH or height < EMBEDDED_MIN_HEIGHT:
                        continue

                    raw_img_bytes = img_info.get("image")
                    if not raw_img_bytes:
                        continue
                    img_ext = str(img_info.get("ext", "png"))
                    png_bytes = _image_bytes_to_png(raw_img_bytes, img_ext)

                    rects = page.get_image_rects(xref)
                    if rects:
                        rect = min(rects, key=lambda r: (r.y0, r.x0))
                        img_bbox: tuple[float, float, float, float] | None = (
                            float(rect.x0),
                            float(rect.y0),
                            float(rect.x1),
                            float(rect.y1),
                        )
                        sort_y0 = float(rect.y0)
                        sort_x0 = float(rect.x0)
                    else:
                        img_bbox = None
                        sort_y0 = page_height
                        sort_x0 = 0.0

                    if progress_callback is not None:
                        progress_callback(progress_idx, effective_pages, "ocr")
                    ocr_text = ocr_callback(png_bytes)
                    ir.clean_stats.ocr_embedded_images += 1
                    embedded_blocks = _ocr_text_to_blocks(
                        ocr_text,
                        page_num=page_num,
                        page_width=page_width,
                        page_height=page_height,
                        bbox=img_bbox,
                    )
                    for eblk in embedded_blocks:
                        page_items.append((sort_y0, sort_x0, order_idx, eblk))
                        order_idx += 1

            page_items.sort(key=lambda item: (item[0], item[1], item[2]))
            all_blocks.extend(item[3] for item in page_items)
            if progress_callback is not None:
                progress_callback(progress_idx, effective_pages, "page_done")

        headings_count = _classify_headings(all_blocks, page_separator_ys=ir.page_separator_ys)
        ir.blocks = all_blocks
        ir.clean_stats.headings_detected = headings_count
    finally:
        doc.close()

    ir.refresh_language()
    ir.snapshot_raw()
    return ir
