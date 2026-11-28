"""Stage 1 — Instant Apple Vision Scan + Geometric Layout Analysis (1D K-Means Clustering).

Runs Apple Vision OCR (or fast digital extraction for digital PDF pages) across all selected
pages, strips repeating running headers/footers and page numbers in the top/bottom 7% y-band,
clusters line heights `h` and vertical whitespace `Δy` via 1D K-Means to tag every block as
`H1`, `H2`, `BODY`, or `FOOTNOTE`, and immediately writes `stage1_vision.json` + `stage1_draft.txt`.
"""

from __future__ import annotations

import re
import statistics
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import pymupdf

from backend.cascade.checkpoints import CheckpointManager
from backend.cleaner.albanian import strip_stray_non_latin_artifacts
from backend.formats.pdf_ingest import (
    SCANNED_TEXT_THRESHOLD,
    _extract_digital_blocks,
    _is_landscape_spread,
    _page_has_rendered_ink,
    _render_page_halves_for_ocr,
    parse_page_range,
)
from backend.ir import ConversionCancelled, normalize_text
from backend.ocr.vision_ocr import is_vision_available, ocr_with_vision_boxes

MARGIN_BAND_RATIO = 0.07

_PAGE_NUM_RE = re.compile(
    r"^(?:[-–—•|\[\(]\s*)?(?:\d{1,4}|[ivxlcdm]{1,6})(?:\s*[-–—•|\]\)])?$",
    re.IGNORECASE,
)
_EXPLICIT_H1_RE = re.compile(
    r"^(?:KAPITULLI|CHAPTER|PJESA|PART|KREU|PARATHËNIE|PREFACE|PROLOGU?|EPILOGU?|HYRJA|HYRJE|PËRMBAJTJA|CONTENTS)\b",
    re.IGNORECASE,
)
_EXPLICIT_H2_RE = re.compile(
    r"^(?:\d{1,2}\.\d{1,2}\.?|[IVXLCDM]{1,5}\.)\s+\S+",
)
_FOOTNOTE_CUE_RE = re.compile(
    r"^(?:[¹²³⁴⁵⁶⁷⁸⁹⁰]{1,3}\)?|\d{1,3}[\)\.]\s|\*\s|\[\d{1,3}\]\s)"
)


def _norm_margin_key(text: str) -> str:
    cleaned = re.sub(r"\d+", "#", normalize_text(text).strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def kmeans_1d(values: list[float], k: int = 3, max_iter: int = 20) -> tuple[list[float], list[int]]:
    """Deterministic 1D K-Means clustering initialized at empirical quantiles.

    Returns ``(sorted_centroids, cluster_index_per_value)`` where cluster `0` has the
    smallest centroid and cluster `k-1` has the largest centroid.
    """
    if not values:
        return [], []
    uniq = sorted(set(round(v, 6) for v in values))
    eff_k = max(1, min(k, len(uniq)))
    if eff_k == 1:
        return [uniq[0]], [0] * len(values)

    # Deterministic quantile initialization
    centroids: list[float] = []
    for i in range(eff_k):
        pos = int(round(i * (len(uniq) - 1) / max(1, eff_k - 1)))
        centroids.append(uniq[pos])

    labels = [0] * len(values)
    for _ in range(max_iter):
        changed = False
        for idx, val in enumerate(values):
            best_c = min(range(eff_k), key=lambda c: abs(val - centroids[c]))
            if labels[idx] != best_c:
                labels[idx] = best_c
                changed = True
        new_centroids: list[float] = []
        for c in range(eff_k):
            members = [values[i] for i, lbl in enumerate(labels) if lbl == c]
            new_centroids.append(sum(members) / len(members) if members else centroids[c])
        centroids = new_centroids
        if not changed:
            break

    # Sort centroids ascending and remap labels
    order = sorted(range(eff_k), key=lambda c: centroids[c])
    remap = {old_c: new_c for new_c, old_c in enumerate(order)}
    sorted_centroids = [centroids[c] for c in order]
    remapped_labels = [remap[lbl] for lbl in labels]
    return sorted_centroids, remapped_labels


def _extract_digital_lines(page: pymupdf.Page, page_num: int) -> list[dict[str, Any]]:
    """Extract normalized `[x, y, w, h]` lines from a digital PDF page."""
    pw = max(1.0, float(page.rect.width))
    ph = max(1.0, float(page.rect.height))
    blocks = _extract_digital_blocks(page, page_num)
    lines: list[dict[str, Any]] = []
    for blk in blocks:
        if not blk.text.strip():
            continue
        bx0, by0, bx1, by1 = blk.bbox or (0.08 * pw, 0.1 * ph, 0.92 * pw, 0.12 * ph)
        sub_lines = [ln.strip() for ln in blk.text.splitlines() if ln.strip()]
        n = max(1, len(sub_lines))
        line_h = max(0.008, ((by1 - by0) / n) / ph)
        for idx, ln in enumerate(sub_lines):
            y_top = max(0.0, min(1.0, (by0 / ph) + idx * line_h))
            x_left = max(0.0, min(1.0, bx0 / pw))
            w_norm = max(0.01, min(1.0 - x_left, (bx1 - bx0) / pw))
            lines.append(
                {
                    "page": page_num,
                    "text": normalize_text(ln),
                    "confidence": 1.0,
                    "bbox": [round(x_left, 4), round(y_top, 4), round(w_norm, 4), round(line_h, 4)],
                }
            )
    return lines


def _vision_boxes_to_lines(boxes: list[dict[str, Any]], page_num: int) -> list[dict[str, Any]]:
    """Convert `ocr_with_vision_boxes` output to canonical `{page, text, confidence, bbox: [x,y,w,h]}`."""
    lines: list[dict[str, Any]] = []
    for item in boxes:
        txt = normalize_text(str(item.get("text") or "")).strip()
        if not txt:
            continue
        raw_bbox = item.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            x0, y0, x1, y1 = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
            w = max(0.005, x1 - x0)
            h = max(0.005, y1 - y0)
            bbox = [round(x0, 4), round(y0, 4), round(w, 4), round(h, 4)]
        else:
            bbox = [0.08, 0.10, 0.84, 0.018]
        conf = float(item.get("confidence", 0.90) or 0.90)
        lines.append(
            {
                "page": page_num,
                "text": txt,
                "confidence": round(max(0.0, min(1.0, conf)), 4),
                "bbox": bbox,
            }
        )
    return lines


def analyze_geometric_layout(pages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Strip repeating top/bottom 7% margin headers & page numbers and cluster lines into H1/H2/BODY/FOOTNOTE.

    Returns ``(annotated_pages, layout_stats)``.
    """
    # 1. Count repeating normalized strings in top/bottom 7% y-band across pages.
    top_counts: Counter[str] = Counter()
    bot_counts: Counter[str] = Counter()
    for p in pages:
        seen_top: set[str] = set()
        seen_bot: set[str] = set()
        for ln in p.get("lines", []):
            x, y, w, h = ln.get("bbox", [0.0, 0.5, 0.8, 0.02])
            key = _norm_margin_key(ln.get("text", ""))
            if not key:
                continue
            if y < MARGIN_BAND_RATIO:
                seen_top.add(key)
            elif (y + h) > (1.0 - MARGIN_BAND_RATIO):
                seen_bot.add(key)
        top_counts.update(seen_top)
        bot_counts.update(seen_bot)

    repeating_top = {k for k, c in top_counts.items() if c >= 2}
    repeating_bot = {k for k, c in bot_counts.items() if c >= 2}

    # 2. Filter margin headers/footers & page numbers, gather global line heights `h` and gaps `Δy`.
    stripped_headers = 0
    stripped_page_numbers = 0
    all_heights: list[float] = []
    all_gaps: list[float] = []
    filtered_pages: list[dict[str, Any]] = []

    for p in pages:
        kept_lines: list[dict[str, Any]] = []
        raw_lines = p.get("lines", [])
        # Sort top-to-bottom within page for reliable Δy calculation.
        sorted_lines = sorted(raw_lines, key=lambda item: (item["bbox"][1], item["bbox"][0]))
        for ln in sorted_lines:
            txt = ln.get("text", "").strip()
            if not txt:
                continue
            x, y, w, h = ln["bbox"]
            in_top = y < MARGIN_BAND_RATIO
            in_bot = (y + h) > (1.0 - MARGIN_BAND_RATIO)
            key = _norm_margin_key(txt)
            if (in_top or in_bot) and _PAGE_NUM_RE.match(txt):
                stripped_page_numbers += 1
                continue
            if in_top and key in repeating_top:
                stripped_headers += 1
                continue
            if in_bot and key in repeating_bot:
                stripped_headers += 1
                continue
            kept_lines.append(dict(ln))
            all_heights.append(float(h))

        for i in range(1, len(kept_lines)):
            prev_b = kept_lines[i - 1]["bbox"]
            cur_b = kept_lines[i]["bbox"]
            dy = cur_b[1] - (prev_b[1] + prev_b[3])
            if -0.005 <= dy <= 0.15:
                all_gaps.append(max(0.0, dy))

        p_copy = dict(p)
        p_copy["lines"] = kept_lines
        filtered_pages.append(p_copy)

    # 3. 1D K-Means clustering on line height `h` to estimate body height vs heading/footnote bands.
    h_body = statistics.median(all_heights) if all_heights else 0.018
    dy_body = statistics.median(all_gaps) if all_gaps else 0.008
    centroids, _ = kmeans_1d(all_heights, k=3)
    # Use the cluster closest to the median as the canonical body height.
    if centroids:
        h_body = min(centroids, key=lambda c: abs(c - h_body))
    h_body = max(0.006, h_body)
    dy_body = max(0.004, dy_body)

    # 4. Tag each line as H1, H2, BODY, or FOOTNOTE and group into readable blocks.
    h1_count = 0
    h2_count = 0
    footnote_count = 0

    for p in filtered_pages:
        lines = p["lines"]
        for i, ln in enumerate(lines):
            txt = ln["text"].strip()
            x, y, w, h = ln["bbox"]
            prev_dy = (y - (lines[i - 1]["bbox"][1] + lines[i - 1]["bbox"][3])) if i > 0 else 0.04
            words = txt.split()
            letters = [ch for ch in txt if ch.isalpha()]
            is_all_caps = len(letters) >= 4 and all(ch.isupper() for ch in letters)
            is_short_garbage = len(words) == 1 and len(txt) <= 5 and not re.fullmatch(r"[IVXLCDM]+\.?|\d+\.?", txt)

            tag = "BODY"
            if y >= 0.72 and (h <= h_body * 0.88 or _FOOTNOTE_CUE_RE.match(txt)):
                tag = "FOOTNOTE"
                footnote_count += 1
            elif not is_short_garbage and len(txt) <= 110 and not txt.endswith((".", ",", ";")):
                if (h >= h_body * 1.38) or (_EXPLICIT_H1_RE.match(txt) and len(words) <= 12):
                    tag = "H1"
                    h1_count += 1
                elif (
                    (h >= h_body * 1.16)
                    or (_EXPLICIT_H2_RE.match(txt) and len(words) <= 14)
                    or (is_all_caps and len(txt) <= 72 and prev_dy >= dy_body * 1.4)
                ):
                    tag = "H2"
                    h2_count += 1

            ln["tag"] = tag
            ln["dy_above"] = round(max(0.0, prev_dy), 4)

        # Build clean reflowed blocks for Stage 1 draft
        blocks: list[dict[str, Any]] = []
        buf_tag: str | None = None
        buf_lines: list[str] = []
        buf_confs: list[float] = []

        def _flush() -> None:
            nonlocal buf_tag, buf_lines, buf_confs
            if not buf_lines or buf_tag is None:
                return
            joined = _join_reflowed_lines(buf_lines)
            cleaned, _ = strip_stray_non_latin_artifacts(joined)
            cleaned = normalize_text(cleaned).strip()
            if cleaned:
                blocks.append(
                    {
                        "tag": buf_tag,
                        "text": cleaned,
                        "mean_confidence": round(sum(buf_confs) / len(buf_confs), 4),
                    }
                )
            buf_tag = None
            buf_lines = []
            buf_confs = []

        for ln in lines:
            tag = ln["tag"]
            dy = ln["dy_above"]
            if tag in ("H1", "H2"):
                _flush()
                buf_tag = tag
                buf_lines = [ln["text"]]
                buf_confs = [ln["confidence"]]
                _flush()
                continue
            # Start new paragraph on tag change or large vertical gap (> 1.85x normal line spacing)
            if buf_tag is not None and (tag != buf_tag or dy > max(dy_body * 1.9, h_body * 0.95)):
                _flush()
            buf_tag = tag
            buf_lines.append(ln["text"])
            buf_confs.append(ln["confidence"])
        _flush()

        p["blocks"] = blocks
        p["draft_text"] = _render_blocks_to_draft(blocks)

    stats = {
        "stripped_headers": stripped_headers,
        "stripped_page_numbers": stripped_page_numbers,
        "body_line_height": round(h_body, 5),
        "body_line_gap": round(dy_body, 5),
        "kmeans_centroids": [round(c, 5) for c in centroids],
        "h1_candidates": h1_count,
        "h2_candidates": h2_count,
        "footnote_lines": footnote_count,
    }
    return filtered_pages, stats


def _join_reflowed_lines(lines: list[str]) -> str:
    """Join consecutive body lines cleanly, repairing soft end-of-line hyphenation."""
    if not lines:
        return ""
    out = lines[0].strip()
    for nxt in lines[1:]:
        nxt_s = nxt.strip()
        if not nxt_s:
            continue
        if out.endswith(("-", "‐", "\u00ad")) and not out.endswith(" -") and nxt_s[0].islower():
            out = out[:-1] + nxt_s
        else:
            out = f"{out} {nxt_s}"
    return normalize_text(out)


def _render_blocks_to_draft(blocks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for blk in blocks:
        tag = blk["tag"]
        txt = blk["text"]
        if tag == "H1":
            parts.append(f"# {txt}")
        elif tag == "H2":
            parts.append(f"## {txt}")
        elif tag == "FOOTNOTE":
            parts.append(f"> {txt}")
        else:
            parts.append(txt)
    return "\n\n".join(parts)


def run_stage1_vision_layout(
    pdf_path: Path,
    checkpoint: CheckpointManager,
    *,
    page_range: str = "",
    max_pages: int = 0,
    progress_callback: Callable[[int, int, str], None] | None = None,
    on_draft_ready: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Execute Stage 1 (Instant Vision Scan + 1D K-Means Layout Analysis) and persist checkpoints."""
    t0 = time.perf_counter()
    doc = pymupdf.open(str(pdf_path))
    pages_raw: list[dict[str, Any]] = []
    vision_ready = is_vision_available()

    try:
        total_doc_pages = len(doc)
        selected_indices = parse_page_range(page_range or None, total_doc_pages)
        if max_pages and max_pages > 0:
            selected_indices = selected_indices[:max_pages]
        effective_pages = len(selected_indices)
        logical_page_offset = 0

        for idx, page_idx in enumerate(selected_indices, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise ConversionCancelled("Conversion cancelled during Stage 1.")
            if progress_callback is not None:
                progress_callback(idx, effective_pages, "stage1_vision")

            page = doc[page_idx]
            pw = float(page.rect.width)
            ph = float(page.rect.height)
            base_page_num = page_idx + 1 + logical_page_offset

            digital_lines = _extract_digital_lines(page, base_page_num)
            digital_chars = sum(len(ln["text"]) for ln in digital_lines)

            if digital_chars < SCANNED_TEXT_THRESHOLD and _page_has_rendered_ink(page) and vision_ready:
                halves = _render_page_halves_for_ocr(page)
                is_spread = _is_landscape_spread(pw, ph) and len(halves) > 1
                for half_idx, (png_bytes, half_w, half_h) in enumerate(halves):
                    if cancel_event is not None and cancel_event.is_set():
                        raise ConversionCancelled("Conversion cancelled during Stage 1.")
                    logical_p = base_page_num + half_idx
                    boxes = ocr_with_vision_boxes(png_bytes)
                    lines = _vision_boxes_to_lines(boxes, logical_p)
                    half_label = "full" if not is_spread else ("left" if half_idx == 0 else "right")
                    pages_raw.append(
                        {
                            "page": logical_p,
                            "pdf_page_index": page_idx,
                            "half": half_label,
                            "is_ocr": True,
                            "width": round(half_w, 1),
                            "height": round(half_h, 1),
                            "lines": lines,
                        }
                    )
                if is_spread:
                    logical_page_offset += len(halves) - 1
            else:
                pages_raw.append(
                    {
                        "page": base_page_num,
                        "pdf_page_index": page_idx,
                        "half": "full",
                        "is_ocr": False,
                        "width": round(pw, 1),
                        "height": round(ph, 1),
                        "lines": digital_lines,
                    }
                )
    finally:
        doc.close()

    annotated_pages, layout_stats = analyze_geometric_layout(pages_raw)
    draft_sections = [p["draft_text"] for p in annotated_pages if p.get("draft_text")]
    draft_text = normalize_text("\n\n".join(draft_sections)).strip()
    raw_vision_text = normalize_text(
        "\n\n".join(
            "\n".join(ln["text"] for ln in p.get("lines", []))
            for p in annotated_pages
            if p.get("lines")
        )
    ).strip()

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    payload: dict[str, Any] = {
        "stage": 1,
        "elapsed_ms": elapsed_ms,
        "page_count": len(annotated_pages),
        "ocr_page_count": sum(1 for p in annotated_pages if p.get("is_ocr")),
        "layout_stats": layout_stats,
        "raw_vision_text": raw_vision_text,
        "pages": annotated_pages,
    }
    checkpoint.save_json(checkpoint.stage1_vision_path, payload)
    checkpoint.save_text(checkpoint.stage1_draft_path, draft_text)
    checkpoint.update_manifest(stage1_completed=True, page_count=len(annotated_pages))

    if on_draft_ready is not None and draft_text:
        on_draft_ready(draft_text)

    return payload


__all__ = [
    "MARGIN_BAND_RATIO",
    "analyze_geometric_layout",
    "kmeans_1d",
    "run_stage1_vision_layout",
]
