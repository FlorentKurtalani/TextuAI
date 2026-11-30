"""Core PDF ingestion (`core/ingest/pdf.py`): digital + orientation-safe Apple Vision OCR.

Fixes the v2.1 `rotation=270` bug permanently:
  - Portrait pages stored sideways (`page.rotation in (90, 270)` with `mediabox.width < mediabox.height`)
    are rendered upright (`derotation_matrix`) and NEVER sliced in half as 2-page spreads.
  - Genuine landscape 2-page spreads (`upright_w > upright_h * 1.15`) are split cleanly at the
    minimum-ink vertical projection valley inside the 40%–60% spine band.
"""

from __future__ import annotations

import re
import threading
from collections import Counter
from pathlib import Path
from typing import Callable

import pymupdf

from core.ir import Block, ConversionCancelled, DocumentIR, Metadata, normalize_text
from core.vision_ocr import is_vision_available, ocr_image_lines

SCANNED_TEXT_THRESHOLD = 35
SCANNED_RENDER_DPI = 175
SCANNED_MAX_EDGE = 1600
SPREAD_ASPECT_RATIO = 1.15


def parse_page_range(page_range: str | None, total_pages: int) -> list[int]:
    """Parse 1-based page range string (`1-10`, `5-312`, `1,3,5-8`) into 0-based indices."""
    if total_pages <= 0:
        return []
    if not page_range or not page_range.strip():
        return list(range(total_pages))
    raw = page_range.strip().replace("–", "-").replace("—", "-")
    indices: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a_str, b_str = tok.split("-", 1)
            a = int(a_str.strip()) if a_str.strip().isdigit() else 1
            b = int(b_str.strip()) if b_str.strip().isdigit() else total_pages
            lo, hi = max(1, min(a, b)), min(total_pages, max(a, b))
            for p in range(lo - 1, hi):
                if p not in seen:
                    seen.add(p)
                    indices.append(p)
        elif tok.isdigit():
            p = int(tok) - 1
            if 0 <= p < total_pages and p not in seen:
                seen.add(p)
                indices.append(p)
    return indices or list(range(total_pages))


def _page_has_ink(page: pymupdf.Page) -> bool:
    if page.get_images(full=True) or page.get_drawings():
        return True
    long_pt = max(float(page.rect.width), float(page.rect.height), 1.0)
    scale = min(1.0, 320.0 / long_pt)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, alpha=False)
    return any(b < 240 for b in pix.samples[::8])


def _is_blank_pixmap(pix: pymupdf.Pixmap) -> bool:
    samples = pix.samples
    if not samples:
        return True
    step = max(1, len(samples) // 16000)
    sampled = samples[::step]
    dark = sum(1 for b in sampled if b < 225)
    return (dark / max(1, len(sampled))) < 0.0012


def is_rotated_portrait_scan(page: pymupdf.Page) -> bool:
    """True when a single portrait page is stored with `rotation in (90, 270)` (e.g. scanned books)."""
    rot = int(page.rotation or 0) % 360
    mb = page.mediabox
    return rot in (90, 270) and float(mb.width) < float(mb.height)


def _find_spine_split_ratio(pix: pymupdf.Pixmap, min_r: float = 0.40, max_r: float = 0.60) -> float:
    """Find minimum-ink vertical valley inside the 40%–60% horizontal band of a grayscale spread."""
    pw, ph = int(pix.width), int(pix.height)
    if pw < 20 or ph < 20:
        return 0.50
    samples = pix.samples
    y0, y1 = int(ph * 0.08), max(int(ph * 0.08) + 1, int(ph * 0.92))
    x0, x1 = max(1, int(pw * min_r)), min(pw - 1, int(pw * max_r))
    if x1 <= x0:
        return 0.50
    col_ink = [sum(1 for y in range(y0, y1, 2) if samples[y * pw + x] < 210) for x in range(x0, x1 + 1)]
    best_i = len(col_ink) // 2
    best_score = float("inf")
    center = pw * 0.50
    for i in range(len(col_ink)):
        lo, hi = max(0, i - 2), min(len(col_ink), i + 3)
        smoothed = sum(col_ink[lo:hi]) / float(hi - lo)
        score = smoothed + abs((x0 + i) - center) * 1e-4
        if score < best_score:
            best_score = score
            best_i = i
    return max(min_r, min(max_r, (x0 + best_i) / float(pw)))


def _render_upright_halves(page: pymupdf.Page) -> tuple[list[bytes], bool]:
    """Render a scanned page upright, splitting ONLY genuine landscape 2-page spreads.

    Returns ``(list_of_png_bytes, was_rotation_corrected)``.
    """
    if is_rotated_portrait_scan(page):
        # Undo the erroneous 90°/270° page rotation so the single portrait scan renders upright!
        mb = page.mediabox
        long_pt = max(float(mb.width), float(mb.height), 1.0)
        scale = min(SCANNED_RENDER_DPI / 72.0, SCANNED_MAX_EDGE / long_pt)
        rot_undo = -int(page.rotation or 0)
        mat = pymupdf.Matrix(scale, scale).prerotate(rot_undo)
        pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csGRAY, alpha=False)
        if _is_blank_pixmap(pix):
            return [], True
        return [pix.tobytes("png")], True

    rect = page.rect
    w, h = float(rect.width), float(rect.height)
    is_spread = h > 0 and w > h * SPREAD_ASPECT_RATIO

    if is_spread:
        probe_scale = min(1.0, 320.0 / max(w, 1.0))
        probe_pix = page.get_pixmap(
            matrix=pymupdf.Matrix(probe_scale, probe_scale),
            colorspace=pymupdf.csGRAY,
            alpha=False,
        )
        split_ratio = _find_spine_split_ratio(probe_pix)
        split_x = rect.x0 + w * split_ratio
        halves: list[bytes] = []
        for clip in (
            pymupdf.Rect(rect.x0, rect.y0, split_x, rect.y1),
            pymupdf.Rect(split_x, rect.y0, rect.x1, rect.y1),
        ):
            long_pt = max(float(clip.width), float(clip.height), 1.0)
            scale = min(SCANNED_RENDER_DPI / 72.0, SCANNED_MAX_EDGE / long_pt)
            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale),
                clip=clip,
                colorspace=pymupdf.csGRAY,
                alpha=False,
            )
            if not _is_blank_pixmap(pix):
                halves.append(pix.tobytes("png"))
        return halves, False

    long_pt = max(w, h, 1.0)
    scale = min(SCANNED_RENDER_DPI / 72.0, SCANNED_MAX_EDGE / long_pt)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, alpha=False)
    if _is_blank_pixmap(pix):
        return [], False
    return [pix.tobytes("png")], False


def _extract_digital_blocks(page: pymupdf.Page, page_num: int) -> list[Block]:
    pw = max(1.0, float(page.rect.width))
    ph = max(1.0, float(page.rect.height))
    page_dict = page.get_text("dict", sort=True)
    out: list[Block] = []
    for blk in page_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        lines_txt: list[str] = []
        size_weights: Counter[float] = Counter()
        bold_chars = 0
        total_chars = 0
        for ln in blk.get("lines", []):
            spans = ln.get("spans", [])
            parts = []
            for sp in spans:
                t = str(sp.get("text") or "")
                parts.append(t)
                nws = len(t.strip())
                if nws:
                    sz = round(float(sp.get("size", 11.0)) * 2.0) / 2.0
                    size_weights[sz] += nws
                    total_chars += nws
                    fn = str(sp.get("font", "")).lower()
                    if (int(sp.get("flags", 0)) & 16) or "bold" in fn or "black" in fn:
                        bold_chars += nws
            line_clean = re.sub(r"\s+", " ", normalize_text("".join(parts))).strip()
            if line_clean:
                lines_txt.append(line_clean)
        if not lines_txt:
            continue
        bx0, by0, bx1, by1 = blk.get("bbox", (0.0, 0.0, pw, ph))
        dom_sz = size_weights.most_common(1)[0][0] if size_weights else 11.0
        out.append(
            Block(
                kind="paragraph",
                text="\n".join(lines_txt),
                page=page_num,
                bbox=(bx0 / pw, by0 / ph, bx1 / pw, by1 / ph),
                font_size=dom_sz,
                is_bold=(total_chars > 0 and (bold_chars / total_chars) >= 0.5),
                is_ocr=False,
                confidence=1.0,
            )
        )
    return out


def ingest_pdf(
    path: Path,
    *,
    ocr_enabled: bool = True,
    page_range: str | None = None,
    max_pages: int | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> DocumentIR:
    """Ingest a digital, scanned, or hybrid PDF into Core `DocumentIR` using Vision OCR."""
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)

    doc = pymupdf.open(str(pdf_path))
    ir = DocumentIR(metadata=Metadata(source_format="pdf", source_filename=pdf_path.name))
    try:
        meta = doc.metadata or {}
        ir.metadata.title = normalize_text(str(meta.get("title") or "")).strip()
        ir.metadata.author = normalize_text(str(meta.get("author") or "")).strip()

        indices = parse_page_range(page_range, len(doc))
        if max_pages and max_pages > 0:
            indices = indices[:max_pages]
        total = len(indices)
        vision_ready = ocr_enabled and is_vision_available()
        logical_offset = 0

        for idx, page_idx in enumerate(indices, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise ConversionCancelled("Conversion cancelled.")
            if progress_callback is not None:
                progress_callback(idx, total, "ingesting")

            page = doc[page_idx]
            page_num = page_idx + 1 + logical_offset
            digital = _extract_digital_blocks(page, page_num)
            digital_chars = sum(len(b.text.strip()) for b in digital)

            if digital_chars < SCANNED_TEXT_THRESHOLD and _page_has_ink(page) and vision_ready:
                halves, rot_fixed = _render_upright_halves(page)
                if rot_fixed:
                    ir.stats.rotated_pages_fixed += 1
                for h_idx, png_bytes in enumerate(halves):
                    if cancel_event is not None and cancel_event.is_set():
                        raise ConversionCancelled("Conversion cancelled.")
                    sub_page = page_num + h_idx
                    v_lines, v_rot = ocr_image_lines(png_bytes)
                    if v_rot and not rot_fixed:
                        ir.stats.rotated_pages_fixed += 1
                    ir.stats.ocr_pages += 1
                    ir.metadata.ocr_engine = "vision"
                    for vl in v_lines:
                        ir.blocks.append(
                            Block(
                                kind="paragraph",
                                text=vl.text,
                                page=sub_page,
                                bbox=vl.bbox,
                                font_size=round((vl.bbox[3] - vl.bbox[1]) * 600.0, 2),
                                is_ocr=True,
                                confidence=vl.confidence,
                            )
                        )
                if len(halves) > 1:
                    logical_offset += len(halves) - 1
            else:
                ir.blocks.extend(digital)

        ir.metadata.page_count = total + logical_offset
    finally:
        doc.close()

    ir.refresh_language()
    return ir


__all__ = [
    "ingest_pdf",
    "is_rotated_portrait_scan",
    "parse_page_range",
]
