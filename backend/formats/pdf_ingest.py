"""Smart PDF ingestion with page-level routing for digital, scanned, and hybrid pages.

Uses `pymupdf` (PyMuPDF) to extract digital text blocks with spatial metadata,
XY-Cut 2-column reading order segmentation, structured/rasterized tables (`find_tables`),
e-ink B&W embedded figure extraction with nearby caption matching, bullet/numbered list
detection, inline superscript footnote markers, horizontal footnote separator rules, and
character-weighted median H1/H2/H3 heading classification; routes full-page scans
through Apple Vision `--json` positioned boxes or an optional OCR callback; and
extracts embedded raster images on hybrid pages in vertical reading order.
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

from backend.formats.layout import order_blocks_xy_cut
from backend.ir import (
    ConversionCancelled,
    DocumentIR,
    DocumentMetadata,
    Figure,
    TextBlock,
    normalize_text,
)
from backend.ocr.vision_ocr import is_vision_available, ocr_with_vision_boxes

# Safely open huge archival scanned images so we can immediately downscale to SCANNED_MAX_EDGE.
Image.MAX_IMAGE_PIXELS = None

# Thresholds for smart page routing & thermal-safe bounded rendering
SCANNED_TEXT_THRESHOLD = 40
SCANNED_RENDER_DPI = 165
SCANNED_MAX_EDGE = 1600
EMBEDDED_MIN_WIDTH = 120
EMBEDDED_MIN_HEIGHT = 60

# Thresholds for embedded figure extraction & complex table rasterization
FIGURE_MIN_WIDTH = 120
FIGURE_MIN_HEIGHT = 80
FIGURE_MAX_AREA_RATIO = 0.85
FIGURE_MAX_EDGE = 1400
TABLE_RASTER_DPI = 200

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

_CAPTION_RE = re.compile(
    r"^(?:Figura|Figure|Fig\.?|Diagrama|Diagram|Tabela|Table|Ilustrimi|Grafiku)\s*\d*[:.\-–—]?\s*.*$",
    re.IGNORECASE,
)
_EXPLICIT_BULLET_RE = re.compile(r"^[•▪○◦■·∙‣\uf0b7]\s+\S+")
_EXOTIC_BULLET_PREFIX_RE = re.compile(r"^[◦■·∙‣\uf0b7]\s+")
_DASH_BULLET_RE = re.compile(r"^[-–]\s+\S+")
_ORDERED_LIST_RE = re.compile(r"^(?:(\d{1,3})[.)]|([a-z])\))\s+\S+")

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


def _detect_footnote_separator_ys(
    page: pymupdf.Page, page_width: float, page_height: float
) -> list[float]:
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
            ys.append(round(y_mid, 2))

    ys.sort()
    deduped: list[float] = []
    for y in ys:
        if not deduped or abs(y - deduped[-1]) > 3.0:
            deduped.append(y)
    return deduped


def _starts_list_marker(text: str) -> bool:
    s = text.strip()
    return bool(
        _EXPLICIT_BULLET_RE.match(s)
        or _DASH_BULLET_RE.match(s)
        or _ORDERED_LIST_RE.match(s)
    )


def _extract_digital_blocks(
    page: pymupdf.Page,
    page_num: int,
    separator_ys: list[float] | None = None,
) -> list[TextBlock]:
    """Extract spatial text blocks from a PDF page via `get_text('dict', sort=True)`.

    Applies XY-Cut 2-column reading-order segmentation before merging consecutive lines
    into paragraphs, and preserves raised small superscript footnote digits as Unicode
    superscripts (`¹`, `²`, …).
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

    ordered_raw = order_blocks_xy_cut(raw_blocks, page_width, page_height)
    return _merge_adjacent_body_lines(ordered_raw, page_height, separator_ys=separator_ys or [])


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
    footnote separator rule, across list items, or when the next line starts a new footnote
    in the lower page band.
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

        # Keep distinct bullet/numbered list items as separate blocks.
        if _starts_list_marker(nxt.text):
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


SPREAD_ASPECT_RATIO = 1.15


def _is_landscape_spread(width: float, height: float) -> bool:
    """Return True if a scanned PDF page is a landscape 2-page book spread (`width > height * 1.15`)."""
    return height > 0 and width > height * SPREAD_ASPECT_RATIO


def _render_clip_for_ocr(page: pymupdf.Page, clip: pymupdf.Rect | None = None) -> bytes | None:
    """Render a scanned PDF page (or clipped half-page) bounded to <= 1600px in grayscale."""
    target_rect = clip if clip is not None else page.rect
    long_pt = max(float(target_rect.width), float(target_rect.height), 1.0)
    scale = min(SCANNED_RENDER_DPI / 72.0, SCANNED_MAX_EDGE / long_pt)
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(scale, scale),
        clip=clip,
        colorspace=pymupdf.csGRAY,
        alpha=False,
    )
    if _is_blank_pixmap(pix):
        return None
    return pix.tobytes("png")


def _render_page_for_ocr(page: pymupdf.Page) -> bytes | None:
    """Render a scanned PDF page bounded to <= 1600px long edge (~165 DPI) in clean grayscale."""
    return _render_clip_for_ocr(page, clip=None)


def find_adaptive_spine_split_ratio(
    page: pymupdf.Page,
    *,
    min_ratio: float = 0.40,
    max_ratio: float = 0.60,
) -> float:
    """Locate the minimum-ink vertical projection valley inside the 40%–60% horizontal band.

    Prevents blind 50% center cuts from slicing text on off-center photographed 2-page spreads.
    Returns a split ratio in ``[min_ratio, max_ratio]`` (defaulting to ``0.50`` on failure).
    """
    rect = page.rect
    w = float(rect.width)
    if w <= 0:
        return 0.50
    try:
        scale = min(1.0, 320.0 / w)
        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale),
            colorspace=pymupdf.csGRAY,
            alpha=False,
        )
        pw = int(pix.width)
        ph = int(pix.height)
        if pw < 20 or ph < 20:
            return 0.50
        samples = pix.samples
        y_start = int(ph * 0.08)
        y_end = max(y_start + 1, int(ph * 0.92))
        x_start = max(1, int(pw * min_ratio))
        x_end = min(pw - 1, int(pw * max_ratio))
        if x_end <= x_start:
            return 0.50

        # Compute per-column ink density (count of dark pixels < 210)
        col_ink: list[int] = []
        for x in range(x_start, x_end + 1):
            ink = 0
            for y in range(y_start, y_end, 2):
                if samples[y * pw + x] < 210:
                    ink += 1
            col_ink.append(ink)

        # Smooth with a 5-px window to ignore single-pixel speckles and find the true gutter valley
        best_idx = len(col_ink) // 2
        best_score = float("inf")
        center_x = pw * 0.50
        for i in range(len(col_ink)):
            lo = max(0, i - 2)
            hi = min(len(col_ink), i + 3)
            smoothed = sum(col_ink[lo:hi]) / float(hi - lo)
            # Tiny center tie-breaker when multiple columns have identical zero ink
            x_abs = x_start + i
            tie_break = abs(x_abs - center_x) * 1e-4
            score = smoothed + tie_break
            if score < best_score:
                best_score = score
                best_idx = i

        return max(min_ratio, min(max_ratio, (x_start + best_idx) / float(pw)))
    except Exception:
        return 0.50


def _render_page_halves_for_ocr(page: pymupdf.Page) -> list[tuple[bytes, float, float]]:
    """Render a scanned page for OCR, auto-splitting landscape 2-page spreads into Left then Right.

    Uses adaptive minimum-ink vertical projection in the 40%–60% band to find the true spine.
    Returns a list of `(png_bytes, logical_width, logical_height)` tuples (empty if blank).
    """
    rect = page.rect
    w = float(rect.width)
    h = float(rect.height)
    if _is_landscape_spread(w, h):
        split_ratio = find_adaptive_spine_split_ratio(page)
        split_x = rect.x0 + (w * split_ratio)
        left_rect = pymupdf.Rect(rect.x0, rect.y0, split_x, rect.y1)
        right_rect = pymupdf.Rect(split_x, rect.y0, rect.x1, rect.y1)
        halves: list[tuple[bytes, float, float]] = []
        left_png = _render_clip_for_ocr(page, clip=left_rect)
        if left_png is not None:
            halves.append((left_png, float(left_rect.width), h))
        right_png = _render_clip_for_ocr(page, clip=right_rect)
        if right_png is not None:
            halves.append((right_png, float(right_rect.width), h))
        return halves

    full_png = _render_clip_for_ocr(page, clip=None)
    if full_png is None:
        return []
    return [(full_png, w, h)]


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


def _to_eink_bw_png(raw_bytes: bytes, max_edge: int = FIGURE_MAX_EDGE) -> tuple[bytes, int, int]:
    """Convert any image bytes to a crisp high-contrast e-ink grayscale PNG capped at `max_edge`."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            work = bg
        else:
            work = img

        w, h = work.size
        if max(w, h) > max_edge:
            scale = float(max_edge) / float(max(w, h))
            new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            work = work.resize(new_size, Image.Resampling.LANCZOS)

        gray = ImageOps.autocontrast(work.convert("L"), cutoff=1)
        out_w, out_h = gray.size
        buf = io.BytesIO()
        gray.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), out_w, out_h


def _bbox_overlaps_region(
    blk_bbox: tuple[float, float, float, float],
    region_bbox: tuple[float, float, float, float],
    tol: float = 2.0,
) -> bool:
    """Return True if `blk_bbox` lies predominantly inside `region_bbox`."""
    bx0, by0, bx1, by1 = blk_bbox
    rx0, ry0, rx1, ry1 = (
        region_bbox[0] - tol,
        region_bbox[1] - tol,
        region_bbox[2] + tol,
        region_bbox[3] + tol,
    )
    cx = (bx0 + bx1) * 0.5
    cy = (by0 + by1) * 0.5
    if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
        return True

    ix0 = max(bx0, rx0)
    iy0 = max(by0, ry0)
    ix1 = min(bx1, rx1)
    iy1 = min(by1, ry1)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter_area = (ix1 - ix0) * (iy1 - iy0)
    blk_area = max(1e-6, (bx1 - bx0) * (by1 - by0))
    return (inter_area / blk_area) >= 0.45


def _find_nearby_caption(
    region_bbox: tuple[float, float, float, float],
    blocks: list[TextBlock],
    *,
    max_dist: float = 58.0,
) -> str:
    """Search nearby digital blocks immediately below or above `region_bbox` for a figure/table caption."""
    rx0, ry0, rx1, ry1 = region_bbox
    best_below: tuple[float, str] | None = None
    best_above: tuple[float, str] | None = None

    for blk in blocks:
        if blk.bbox is None:
            continue
        txt = normalize_text(blk.text).replace("\n", " ").strip()
        if not txt or len(txt) > 220 or not _CAPTION_RE.match(txt):
            continue
        bx0, by0, bx1, by1 = blk.bbox
        # Require some horizontal overlap or near-alignment with the region.
        if bx1 < rx0 - 30.0 or bx0 > rx1 + 30.0:
            continue

        if (ry1 - 4.0) <= by0 <= (ry1 + max_dist):
            dist = abs(by0 - ry1)
            if best_below is None or dist < best_below[0]:
                best_below = (dist, txt)
        elif (ry0 - max_dist) <= by1 <= (ry0 + 4.0):
            dist = abs(ry0 - by1)
            if best_above is None or dist < best_above[0]:
                best_above = (dist, txt)

    if best_below is not None:
        return best_below[1]
    if best_above is not None:
        return best_above[1]
    return ""


def _extract_tables(
    page: pymupdf.Page,
    page_num: int,
    page_width: float,
    page_height: float,
    digital_blocks: list[TextBlock],
    ir: DocumentIR,
) -> tuple[list[TextBlock], list[tuple[float, float, float, float]]]:
    """Detect digital PDF tables via `page.find_tables()`.

    - Simple tables (`col_count <= 4`, `row_count >= 2`) become semantic `TextBlock(kind="table")`.
    - Complex wide tables (`col_count > 4`) are rasterized at 200 DPI to crisp e-ink B&W PNG
      and attached as a `Figure(is_table_fallback=True)` + `TextBlock(kind="figure_ref")`.
    """
    table_blocks: list[TextBlock] = []
    suppressed_bboxes: list[tuple[float, float, float, float]] = []

    try:
        finder = page.find_tables()
        tables = getattr(finder, "tables", None) or []
    except Exception:
        return table_blocks, suppressed_bboxes

    for tbl in tables:
        try:
            raw_rows = tbl.extract()
            raw_bbox = tbl.bbox
        except Exception:
            continue
        if not raw_rows or not raw_bbox or len(raw_bbox) != 4:
            continue

        tbl_bbox = (
            float(raw_bbox[0]),
            float(raw_bbox[1]),
            float(raw_bbox[2]),
            float(raw_bbox[3]),
        )
        if tbl_bbox[2] <= tbl_bbox[0] or tbl_bbox[3] <= tbl_bbox[1]:
            continue

        cleaned_rows: list[list[str]] = []
        for row in raw_rows:
            if not isinstance(row, (list, tuple)):
                continue
            cleaned_row = [_clean_pdf_line(str(cell or "")) for cell in row]
            if any(cleaned_row):
                cleaned_rows.append(cleaned_row)

        row_count = len(cleaned_rows)
        col_count = max((len(r) for r in cleaned_rows), default=0)
        if row_count < 2 or col_count < 2:
            continue

        # Normalize row lengths and verify genuine multi-column populated content.
        norm_rows = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
        populated_cols = sum(
            1 for c in range(col_count) if any(r[c] for r in norm_rows)
        )
        non_empty_cells = sum(1 for r in norm_rows for cell in r if cell)
        if populated_cols < 2 or non_empty_cells < max(3, row_count):
            continue

        suppressed_bboxes.append(tbl_bbox)

        if col_count <= 4:
            table_blocks.append(
                TextBlock(
                    kind="table",
                    text="",
                    table_rows=norm_rows,
                    page=page_num,
                    bbox=tbl_bbox,
                    page_width=page_width,
                    page_height=page_height,
                    is_ocr=False,
                )
            )
            ir.ai_audit.tables_structured += 1
        else:
            clip_rect = pymupdf.Rect(
                max(0.0, tbl_bbox[0] - 2.0),
                max(0.0, tbl_bbox[1] - 2.0),
                min(page_width, tbl_bbox[2] + 2.0),
                min(page_height, tbl_bbox[3] + 2.0),
            )
            try:
                pix = page.get_pixmap(
                    clip=clip_rect,
                    dpi=TABLE_RASTER_DPI,
                    colorspace=pymupdf.csGRAY,
                    alpha=False,
                )
                bw_png, fw, fh = _to_eink_bw_png(pix.tobytes("png"))
            except Exception:
                # Fallback to structured table if clip rendering fails.
                table_blocks.append(
                    TextBlock(
                        kind="table",
                        text="",
                        table_rows=norm_rows,
                        page=page_num,
                        bbox=tbl_bbox,
                        page_width=page_width,
                        page_height=page_height,
                        is_ocr=False,
                    )
                )
                ir.ai_audit.tables_structured += 1
                continue

            fig_id = f"fig-{len(ir.figures) + 1}"
            caption = _find_nearby_caption(tbl_bbox, digital_blocks) or f"Table (p. {page_num})"
            ir.figures.append(
                Figure(
                    id=fig_id,
                    caption=caption,
                    image_bytes=bw_png,
                    mime="image/png",
                    page=page_num,
                    is_table_fallback=True,
                    width=fw,
                    height=fh,
                )
            )
            table_blocks.append(
                TextBlock(
                    kind="figure_ref",
                    figure_id=fig_id,
                    text=caption,
                    page=page_num,
                    bbox=tbl_bbox,
                    page_width=page_width,
                    page_height=page_height,
                    is_ocr=False,
                )
            )
            ir.ai_audit.tables_rasterized += 1

    return table_blocks, suppressed_bboxes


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


def _vision_boxes_to_blocks(
    boxes: list[dict[str, Any]],
    *,
    page_num: int,
    page_width: float,
    page_height: float,
) -> list[TextBlock]:
    """Convert Apple Vision `--json` boxes into XY-Cut ordered positioned `TextBlock`s."""
    blocks: list[TextBlock] = []
    for item in boxes:
        txt = normalize_text(str(item.get("text") or "")).strip()
        if not txt:
            continue
        raw_box = item.get("bbox")
        if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
            nx0, ny0, nx1, ny1 = (float(v) for v in raw_box)
            bbox: tuple[float, float, float, float] = (
                max(0.0, min(page_width, nx0 * page_width)),
                max(0.0, min(page_height, ny0 * page_height)),
                max(0.0, min(page_width, nx1 * page_width)),
                max(0.0, min(page_height, ny1 * page_height)),
            )
        else:
            bbox = (0.0, 0.0, page_width, page_height)

        conf_val = item.get("confidence")
        confidence = float(conf_val) if conf_val is not None else 1.0

        kind = "paragraph"
        level = 0
        m_md = _MD_HEADING_RE.match(txt)
        if m_md:
            kind = "heading"
            level = min(3, len(m_md.group(1)))
            txt = m_md.group(2).strip()
        elif len(txt) <= 90 and _OCR_CHAPTER_RE.match(txt):
            kind = "heading"
            level = 1

        blocks.append(
            TextBlock(
                kind=kind,
                level=level,
                text=txt,
                page=page_num,
                bbox=bbox,
                page_width=page_width,
                page_height=page_height,
                is_ocr=True,
                confidence=confidence,
            )
        )

    return order_blocks_xy_cut(blocks, page_width, page_height)


def _estimate_body_font_size(blocks: list[TextBlock]) -> float:
    """Compute the character-weighted median body font size across non-margin digital blocks."""
    weights: Counter[float] = Counter()
    fallback_weights: Counter[float] = Counter()

    for blk in blocks:
        if blk.is_ocr or blk.font_size is None or blk.kind in ("table", "figure_ref") or not blk.text.strip():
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
        # Never promote isolated 1-word 3-5 char logo/OCR garbage (e.g. `Camc`) on front matter.
        words = txt.split()
        if len(words) == 1 and len(txt) <= 5 and not re.fullmatch(r"[IVXLCDM]+\.?|\d+\.?", txt):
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


def _classify_lists(
    blocks: list[TextBlock],
    page_separator_ys: dict[int, list[float]] | None = None,
) -> list[TextBlock]:
    """Detect bullet (`list_item`) and numbered/lettered (`ordered_list_item`) lists cleanly.

    Guards strictly against misclassifying headings (`1.1 Section`, `I. Hyrja`), margin
    headers/footers, dialogue em-dashes (`—`), or bottom-of-page footnotes.
    """
    if not blocks:
        return blocks

    seps_by_page = page_separator_ys or {}

    def _is_protected(blk: TextBlock) -> bool:
        if blk.kind != "paragraph":
            return True
        if blk.bbox is not None and blk.page_height and _is_in_margin_band(blk.bbox, blk.page_height):
            return True
        if blk.page is not None and blk.bbox is not None:
            if any(blk.bbox[1] >= sy - 4.0 for sy in seps_by_page.get(blk.page, [])):
                return True
        return False

    # Step 1: Split multi-line blocks where EVERY line is clearly a list item of the same family.
    expanded: list[TextBlock] = []
    for blk in blocks:
        if _is_protected(blk) or "\n" not in blk.text:
            expanded.append(blk)
            continue
        lines = [ln.strip() for ln in blk.text.splitlines() if ln.strip()]
        if len(lines) >= 2 and (
            all(_EXPLICIT_BULLET_RE.match(ln) or _DASH_BULLET_RE.match(ln) for ln in lines)
            or all(_ORDERED_LIST_RE.match(ln) for ln in lines)
        ):
            for ln in lines:
                expanded.append(
                    TextBlock(
                        kind="paragraph",
                        text=ln,
                        page=blk.page,
                        bbox=blk.bbox,
                        page_width=blk.page_width,
                        page_height=blk.page_height,
                        font_size=blk.font_size,
                        is_bold=blk.is_bold,
                        is_ocr=blk.is_ocr,
                        confidence=blk.confidence,
                    )
                )
        else:
            expanded.append(blk)

    # Step 2: Estimate per-page body left x0 to recognize indented list items.
    page_x0s: dict[int, list[float]] = {}
    for blk in expanded:
        if blk.page is not None and blk.bbox is not None and not _is_protected(blk):
            page_x0s.setdefault(blk.page, []).append(blk.bbox[0])
    page_left_margin: dict[int, float] = {}
    for pno, xs in page_x0s.items():
        xs_sorted = sorted(xs)
        page_left_margin[pno] = xs_sorted[max(0, len(xs_sorted) // 4)]

    def _is_indented(blk: TextBlock) -> bool:
        if blk.page is None or blk.bbox is None or blk.page not in page_left_margin:
            return False
        return blk.bbox[0] >= page_left_margin[blk.page] + 8.0

    def _in_footnote_zone(blk: TextBlock) -> bool:
        if blk.bbox is None or not blk.page_height:
            return False
        return blk.bbox[1] >= blk.page_height * 0.65

    # Step 3: Classify bullet and ordered list items with sibling-sequence awareness.
    n = len(expanded)
    for idx, blk in enumerate(expanded):
        if _is_protected(blk):
            continue
        txt = blk.text.strip()
        if not txt:
            continue

        # Explicit Unicode & PDF-encoded bullets (•, ▪, ○, ◦, ■, ·, ∙, ‣, U+F0B7)
        if _EXPLICIT_BULLET_RE.match(txt):
            blk.kind = "list_item"
            if _EXOTIC_BULLET_PREFIX_RE.match(txt):
                blk.text = normalize_text(_EXOTIC_BULLET_PREFIX_RE.sub("• ", txt, count=1))
            continue

        # Hyphen / en-dash bullets (- , – ) only when indented or consecutive with a bullet sibling
        if _DASH_BULLET_RE.match(txt):
            prev_is_bullet = idx > 0 and expanded[idx - 1].kind == "list_item"
            next_is_bullet = (
                idx + 1 < n
                and not _is_protected(expanded[idx + 1])
                and bool(
                    _EXPLICIT_BULLET_RE.match(expanded[idx + 1].text.strip())
                    or _DASH_BULLET_RE.match(expanded[idx + 1].text.strip())
                )
            )
            if prev_is_bullet or next_is_bullet or _is_indented(blk):
                blk.kind = "list_item"
            continue

        # Numbered / lettered ordered lists (1. , 2. , a) , b) )
        if _ORDERED_LIST_RE.match(txt) and not _NUMBERED_SECTION_RE.match(txt):
            prev_is_ord = idx > 0 and expanded[idx - 1].kind == "ordered_list_item"
            next_is_ord = (
                idx + 1 < n
                and not _is_protected(expanded[idx + 1])
                and bool(_ORDERED_LIST_RE.match(expanded[idx + 1].text.strip()))
                and not _NUMBERED_SECTION_RE.match(expanded[idx + 1].text.strip())
            )
            if _in_footnote_zone(blk) and not prev_is_ord:
                continue
            if prev_is_ord or next_is_ord or _is_indented(blk):
                blk.kind = "ordered_list_item"

    return expanded


def parse_pdf(
    path: Path,
    ocr_callback: Callable[[bytes], str] | None = None,
    ocr_enabled: bool = True,
    *,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    max_pages: int | None = None,
    page_range: str | None = None,
    use_vision_boxes: bool = False,
    extract_figures: bool = True,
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
        vision_boxes_ready = bool(use_vision_boxes and is_vision_available())
        logical_page_offset = 0

        for progress_idx, page_idx in enumerate(selected_indices, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise ConversionCancelled("Conversion cancelled by user.")

            page = doc[page_idx]
            page_num = page_idx + 1 + logical_page_offset
            page_width = float(page.rect.width)
            page_height = float(page.rect.height)
            page_area = max(1.0, page_width * page_height)

            if progress_callback is not None:
                progress_callback(progress_idx, effective_pages, "analyzing")

            separator_ys = _detect_footnote_separator_ys(page, page_width, page_height)
            if separator_ys:
                ir.page_separator_ys[page_num] = separator_ys

            digital_blocks = _extract_digital_blocks(page, page_num, separator_ys=separator_ys)
            digital_char_count = sum(len(b.text.strip()) for b in digital_blocks)

            # Route 1: Full-page scan (minimal or zero digital text + images/ink present)
            if digital_char_count < SCANNED_TEXT_THRESHOLD and _page_has_rendered_ink(page):
                if ocr_enabled and (vision_boxes_ready or ocr_callback is not None):
                    if progress_callback is not None:
                        progress_callback(progress_idx, effective_pages, "ocr")
                    halves = _render_page_halves_for_ocr(page)
                    is_split_spread = _is_landscape_spread(page_width, page_height) and len(halves) > 1
                    for half_idx, (png_bytes, half_w, half_h) in enumerate(halves):
                        if cancel_event is not None and cancel_event.is_set():
                            raise ConversionCancelled("Conversion cancelled by user.")
                        sub_page_num = page_num + half_idx
                        if vision_boxes_ready:
                            boxes = ocr_with_vision_boxes(png_bytes)
                            ir.clean_stats.ocr_pages += 1
                            ir.ai_audit.pages_vision += 1
                            vision_blocks = _vision_boxes_to_blocks(
                                boxes,
                                page_num=sub_page_num,
                                page_width=half_w,
                                page_height=half_h,
                            )
                            all_blocks.extend(vision_blocks)
                        elif ocr_callback is not None:
                            ocr_text = ocr_callback(png_bytes)
                            ir.clean_stats.ocr_pages += 1
                            ocr_blocks = _ocr_text_to_blocks(
                                ocr_text,
                                page_num=sub_page_num,
                                page_width=half_w,
                                page_height=half_h,
                            )
                            all_blocks.extend(ocr_blocks)
                    if is_split_spread:
                        logical_page_offset += len(halves) - 1
                        ir.metadata.page_count += len(halves) - 1
                else:
                    all_blocks.extend(digital_blocks)
                if progress_callback is not None:
                    progress_callback(progress_idx, effective_pages, "page_done")
                continue

            # Route 2 & 3: Digital page or Hybrid page
            # 1) Detect digital tables (structured <= 4 cols, rasterized B&W > 4 cols)
            table_blocks, suppressed_table_bboxes = _extract_tables(
                page,
                page_num,
                page_width,
                page_height,
                digital_blocks,
                ir,
            )

            filtered_digital: list[TextBlock] = []
            for blk in digital_blocks:
                if blk.bbox is not None and any(
                    _bbox_overlaps_region(blk.bbox, tbox) for tbox in suppressed_table_bboxes
                ):
                    continue
                filtered_digital.append(blk)

            page_blocks: list[TextBlock] = list(filtered_digital) + list(table_blocks)

            # 2) Inspect embedded raster images (hybrid OCR and/or genuine e-ink B&W figures)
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
                raw_img_bytes = img_info.get("image")
                if not raw_img_bytes:
                    continue
                img_ext = str(img_info.get("ext", "png"))

                rects = page.get_image_rects(xref)
                if rects:
                    rect = min(rects, key=lambda r: (r.y0, r.x0))
                    img_bbox: tuple[float, float, float, float] | None = (
                        float(rect.x0),
                        float(rect.y0),
                        float(rect.x1),
                        float(rect.y1),
                    )
                    rect_area = max(0.0, float(rect.width) * float(rect.height))
                    area_ratio = rect_area / page_area
                else:
                    img_bbox = None
                    area_ratio = 0.0

                # Skip images already covered by a rasterized table clip.
                if img_bbox is not None and any(
                    _bbox_overlaps_region(img_bbox, tbox) for tbox in suppressed_table_bboxes
                ):
                    continue

                is_genuine_figure = (
                    extract_figures
                    and width >= FIGURE_MIN_WIDTH
                    and height >= FIGURE_MIN_HEIGHT
                    and img_bbox is not None
                    and area_ratio < FIGURE_MAX_AREA_RATIO
                )

                if ocr_enabled and ocr_callback is not None:
                    if width < EMBEDDED_MIN_WIDTH or height < EMBEDDED_MIN_HEIGHT:
                        continue
                    png_bytes = _image_bytes_to_png(raw_img_bytes, img_ext)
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

                    # Extract as a Figure if it looks like an actual illustration/photo
                    # (has an explicit figure caption or very little OCR prose) while keeping
                    # OCR blocks intact for hybrid scanned-note pages.
                    nearby_cap = (
                        _find_nearby_caption(img_bbox, filtered_digital)
                        if (is_genuine_figure and img_bbox is not None)
                        else ""
                    )
                    if is_genuine_figure and (nearby_cap or len(ocr_text.strip()) < 20):
                        try:
                            bw_png, fw, fh = _to_eink_bw_png(raw_img_bytes)
                            fig_id = f"fig-{len(ir.figures) + 1}"
                            ir.figures.append(
                                Figure(
                                    id=fig_id,
                                    caption=nearby_cap,
                                    image_bytes=bw_png,
                                    mime="image/png",
                                    page=page_num,
                                    width=fw,
                                    height=fh,
                                )
                            )
                            page_blocks.append(
                                TextBlock(
                                    kind="figure_ref",
                                    figure_id=fig_id,
                                    text=nearby_cap,
                                    page=page_num,
                                    bbox=img_bbox,
                                    page_width=page_width,
                                    page_height=page_height,
                                    is_ocr=False,
                                )
                            )
                        except Exception:
                            pass

                    page_blocks.extend(embedded_blocks)
                elif is_genuine_figure and img_bbox is not None:
                    try:
                        bw_png, fw, fh = _to_eink_bw_png(raw_img_bytes)
                    except Exception:
                        continue
                    nearby_cap = _find_nearby_caption(img_bbox, filtered_digital)
                    fig_id = f"fig-{len(ir.figures) + 1}"
                    ir.figures.append(
                        Figure(
                            id=fig_id,
                            caption=nearby_cap,
                            image_bytes=bw_png,
                            mime="image/png",
                            page=page_num,
                            width=fw,
                            height=fh,
                        )
                    )
                    page_blocks.append(
                        TextBlock(
                            kind="figure_ref",
                            figure_id=fig_id,
                            text=nearby_cap,
                            page=page_num,
                            bbox=img_bbox,
                            page_width=page_width,
                            page_height=page_height,
                            is_ocr=False,
                        )
                    )

            ordered_page_blocks = order_blocks_xy_cut(page_blocks, page_width, page_height)
            all_blocks.extend(ordered_page_blocks)
            if progress_callback is not None:
                progress_callback(progress_idx, effective_pages, "page_done")

        headings_count = _classify_headings(all_blocks, page_separator_ys=ir.page_separator_ys)
        all_blocks = _classify_lists(all_blocks, page_separator_ys=ir.page_separator_ys)
        ir.blocks = all_blocks
        ir.clean_stats.headings_detected = headings_count
    finally:
        doc.close()

    ir.refresh_language()
    ir.snapshot_raw()
    return ir
