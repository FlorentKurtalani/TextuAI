"""Core deterministic reflow, footnote isolation, heading detection & cross-page stitching (`core/clean/reflow.py`).

Enforces:
  1. Per-page body line-height normalization (resistant to perspective tilt).
  2. Bottom-band footnote isolation (`[^n]: ...`) BEFORE intra-page and cross-page de-hyphenation.
  3. Dialogue-safe paragraph grouping (lines starting with `- ` / `— ` start new paragraphs).
  4. Front-matter cross-page stitch guard (pages 1–5 with title/colophon cues stay cleanly separated).
  5. Strict heading filter (blocks 3–5 char OCR garbage like `Camc` and colophon lines like `Përktheu`).
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict

from core.ir import Block, DocumentIR, normalize_text

_FOOTNOTE_START_RE = re.compile(
    r"^(?:(?P<sup_num>[¹²³⁴⁵⁶⁷⁸⁹⁰]{1,3})\)?|(?P<dig_num>\d{1,3})[\)\.]\s|\[(?P<brk_num>\d{1,3})\]\s|\*\s)"
)
_SUP_TO_ASCII = str.maketrans("¹²³⁴⁵⁶⁷⁸⁹⁰", "1234567890")
_DIALOGUE_START_RE = re.compile(r"^(?:[-–—])\s+\S")

_EXPLICIT_H1_RE = re.compile(
    r"^(?:KAPITULLI|CHAPTER|PJESA|PART|KREU|PARATHËNIE|PREFACE|PROLOGU?|EPILOGU?|HYRJA|HYRJE|PËRMBAJTJA|CONTENTS)\b",
    re.IGNORECASE,
)
_EXPLICIT_H2_RE = re.compile(r"^(?:\d{1,2}\.\d{1,2}\.?|[IVXLCDM]{1,5}\.)\s+\S+")

_COLOPHON_CUE_RE = re.compile(
    r"(?:^|\b)(?:përkth(?:eu|yer|yesi)|shqipëroi|drejtues|redaktor|lektor|shtëpia\s+botuese|"
    r"botues|kolana|isbn|copyright|©|të\s+drejtën\s+ekskluzive|titulli\s+i\s+origjinalit|"
    r"kopertina|paraqitja\s+grafike|botimi\s+i\s+)(?:\b|$)",
    re.IGNORECASE,
)


def _format_footnote(text: str, seq: int) -> str:
    s = normalize_text(text).strip()
    m = _FOOTNOTE_START_RE.match(s)
    if m:
        raw_n = m.group("sup_num") or m.group("dig_num") or m.group("brk_num") or str(seq)
        num = raw_n.translate(_SUP_TO_ASCII)
        body = s[m.end():].strip() or s
        return f"[^{num}]: {body}"
    return f"[^{seq}]: {s}"


def _is_front_matter_page(page_num: int, page_blocks: list[Block]) -> bool:
    if page_num > 5:
        return False
    combined = "\n".join(b.text for b in page_blocks)
    if _EXPLICIT_H1_RE.search(combined):
        return False
    if _COLOPHON_CUE_RE.search(combined):
        return True
    total_chars = sum(len(b.text.strip()) for b in page_blocks)
    return total_chars <= 220


def _join_lines(lines: list[str]) -> tuple[str, int]:
    if not lines:
        return "", 0
    out = lines[0].strip()
    hyphens = 0
    for nxt in lines[1:]:
        s = nxt.strip()
        if not s:
            continue
        if out.endswith(("-", "‐", "\u00ad")) and not out.endswith(" -") and s[0].islower():
            out = out[:-1] + s
            hyphens += 1
        else:
            out = f"{out} {s}"
    return normalize_text(out), hyphens


def reflow_and_structure(doc: DocumentIR) -> DocumentIR:
    """Isolate footnotes, classify headings per page, reflow paragraphs, and stitch cross-page body continuations."""
    if not doc.blocks or doc.metadata.is_screenplay:
        return doc

    has_pages = any(b.page is not None and b.bbox is not None for b in doc.blocks)
    if not has_pages:
        return doc

    by_page: dict[int, list[Block]] = defaultdict(list)
    for blk in doc.blocks:
        p = int(blk.page or 1)
        by_page[p].append(blk)

    page_results: list[tuple[int, list[Block], bool]] = []
    fn_seq = 0

    for pno in sorted(by_page.keys()):
        p_blocks = sorted(
            by_page[pno],
            key=lambda b: (b.bbox[1] if b.bbox else 0.5, b.bbox[0] if b.bbox else 0.0),
        )
        heights = [max(0.004, b.bbox[3] - b.bbox[1]) for b in p_blocks if b.bbox is not None]
        h_body = statistics.median(heights) if heights else 0.018
        gaps = [
            max(0.0, p_blocks[i].bbox[1] - p_blocks[i - 1].bbox[3])
            for i in range(1, len(p_blocks))
            if p_blocks[i].bbox is not None and p_blocks[i - 1].bbox is not None
        ]
        valid_gaps = [g for g in gaps if g <= 0.12]
        dy_body = statistics.median(valid_gaps) if valid_gaps else 0.008

        # 1. Isolate bottom-band footnotes BEFORE body reflow!
        body_items: list[tuple[Block, str, float]] = []
        for idx, blk in enumerate(p_blocks):
            txt = blk.text.strip()
            if not txt:
                continue
            y0 = blk.bbox[1] if blk.bbox else 0.5
            h = (blk.bbox[3] - blk.bbox[1]) if blk.bbox else h_body
            prev_dy = (
                (blk.bbox[1] - p_blocks[idx - 1].bbox[3])
                if (idx > 0 and blk.bbox and p_blocks[idx - 1].bbox)
                else 0.04
            )

            if y0 >= 0.74 and (_FOOTNOTE_START_RE.match(txt) or h <= h_body * 0.82):
                fn_seq += 1
                doc.footnotes.append(Block(kind="footnote", text=_format_footnote(txt, fn_seq), page=pno, is_ocr=blk.is_ocr))
                doc.stats.footnotes_isolated += 1
                continue

            words = txt.split()
            is_short_garbage = len(words) == 1 and len(txt) <= 5 and not re.fullmatch(r"[IVXLCDM]+\.?|\d+\.?", txt)
            is_colophon = bool(_COLOPHON_CUE_RE.search(txt))

            tag = "BODY"
            if (
                not is_short_garbage
                and not is_colophon
                and not _DIALOGUE_START_RE.match(txt)
                and not txt[0].islower()
                and ". " not in txt
                and len(txt) <= 85
                and not txt.endswith((".", ",", ";"))
            ):
                if _EXPLICIT_H1_RE.match(txt) and len(words) <= 12:
                    tag = "H1"
                elif h >= h_body * 1.42 and len(words) <= 10:
                    tag = "H1"
                elif (_EXPLICIT_H2_RE.match(txt) and len(words) <= 12) or (h >= h_body * 1.24 and len(words) <= 10):
                    tag = "H2"
            body_items.append((blk, tag, max(0.0, prev_dy)))

        # 2. Reflow consecutive BODY lines into paragraphs (preserving dialogue turns!).
        reflowed: list[Block] = []
        buf_lines: list[str] = []
        buf_ocr = False

        def _flush_body() -> None:
            nonlocal buf_lines, buf_ocr
            if not buf_lines:
                return
            joined, h_cnt = _join_lines(buf_lines)
            doc.stats.hyphens_rejoined += h_cnt
            if len(buf_lines) > 1:
                doc.stats.paragraphs_repaired += 1
            reflowed.append(Block(kind="paragraph", text=joined, page=pno, is_ocr=buf_ocr))
            buf_lines = []

        for blk, tag, dy in body_items:
            txt = blk.text.strip()
            if tag in ("H1", "H2"):
                _flush_body()
                lvl = 1 if tag == "H1" else 2
                reflowed.append(Block(kind="heading", level=lvl, text=txt, page=pno, is_ocr=blk.is_ocr))
                doc.stats.headings_detected += 1
                continue

            starts_new_para = (
                bool(buf_lines)
                and (
                    dy > max(dy_body * 1.85, h_body * 0.90)
                    or bool(_DIALOGUE_START_RE.match(txt))
                    or bool(_COLOPHON_CUE_RE.search(txt))
                )
            )
            if starts_new_para:
                _flush_body()
            buf_lines.append(txt)
            buf_ocr = buf_ocr or blk.is_ocr
        _flush_body()

        is_fm = _is_front_matter_page(pno, reflowed)
        page_results.append((pno, reflowed, is_fm))

    # 3. Cross-page stitching strictly across non-front-matter BODY paragraphs (AFTER footnote isolation!).
    final_blocks: list[Block] = []
    for idx, (pno, blks, is_fm) in enumerate(page_results):
        if not blks:
            continue
        if (
            final_blocks
            and not is_fm
            and idx > 0
            and not page_results[idx - 1][2]
            and final_blocks[-1].kind == "paragraph"
            and blks[0].kind == "paragraph"
        ):
            prev_txt = final_blocks[-1].text.rstrip()
            nxt_txt = blks[0].text.lstrip()
            if prev_txt.endswith(("-", "‐", "\u00ad")) and not prev_txt.endswith(" -") and nxt_txt and nxt_txt[0].islower():
                final_blocks[-1].text = normalize_text(prev_txt[:-1] + nxt_txt)
                doc.stats.hyphens_rejoined += 1
                doc.stats.paragraphs_repaired += 1
                blks = blks[1:]
            elif prev_txt and prev_txt[-1] not in ".!?:\"»)”" and nxt_txt and nxt_txt[0].islower():
                final_blocks[-1].text = normalize_text(f"{prev_txt} {nxt_txt}")
                doc.stats.paragraphs_repaired += 1
                blks = blks[1:]
        final_blocks.extend(blks)

    doc.blocks = final_blocks
    return doc


__all__ = ["reflow_and_structure"]
