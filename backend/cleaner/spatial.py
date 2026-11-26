"""Pass 1: Deterministic spatial & frequency book/PDF body-text cleaner.

Removes repeating running headers and footers via top/bottom margin band +
multi-page frequency analysis, strips standalone Arabic and Roman page numbers,
de-splits cross-line hyphenated words (Albanian ë/ç/Ë/Ç & English aware), and
repairs soft-wrapped paragraphs while preserving headings, lists, code, and
screenplay structure.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import replace

from backend.ir import DocumentIR, TextBlock, normalize_text

# Block kinds that must never be soft-wrap joined or merged into neighbors.
PROTECTED_KINDS: frozenset[str] = frozenset(
    {
        "heading",
        "code",
        "list_item",
        "hr",
        "scene_heading",
        "action",
        "character",
        "parenthetical",
        "dialogue",
        "transition",
    }
)

SCREENPLAY_KINDS: frozenset[str] = frozenset(
    {
        "scene_heading",
        "action",
        "character",
        "parenthetical",
        "dialogue",
        "transition",
    }
)

# Terminal punctuation indicating the end of a complete sentence/clause.
_TERMINAL_PUNCT: frozenset[str] = frozenset({".", "!", "?", ":", "»", '"', "”", "…"})

# Letter character classes with full Albanian (ë, ç, Ë, Ç) and Latin diacritics.
_LETTER = r"A-Za-zÀ-ÖØ-öø-ÿËëÇç"
_LOWER = r"a-zà-öø-ÿëç"
_UPPER = r"A-ZÀ-ÖØ-ÞËÇ"
_HYPHEN = r"[-\u00ad\u2010\u2011]"

# Intra-block hyphenation patterns.
_INTRA_HYPHEN_LOWER_RE = re.compile(
    rf"([{_LETTER}]{{2,}}){_HYPHEN}[ \t]*\n[ \t]*([{_LOWER}]{{2,}})"
)
_INTRA_SOFT_HYPHEN_RE = re.compile(
    rf"([{_LETTER}]+)\u00ad[ \t]*\n[ \t]*([{_LOWER}]+)"
)
_INTRA_HYPHEN_UPPER_RE = re.compile(
    rf"([{_LETTER}]{{2,}})-[ \t]*\n[ \t]*([{_UPPER}][{_LOWER}]+)"
)

# Cross-block boundary hyphenation patterns.
_END_HYPHEN_RE = re.compile(rf"([{_LETTER}]{{2,}})({_HYPHEN})$")
_END_SOFT_HYPHEN_RE = re.compile(rf"([{_LETTER}]+)\u00ad$")
_START_LOWER_WORD_RE = re.compile(rf"^([{_LOWER}]{{2,}})")
_START_LOWER_ANY_RE = re.compile(rf"^([{_LOWER}])")
_START_UPPER_COMPOUND_RE = re.compile(rf"^([{_UPPER}][{_LOWER}]+)")

# Standalone page-number matchers (non-empty Roman numerals 1..399 via lookahead).
_ROMAN_NUMERAL_CORE = r"(?=[ivxlc])(?:c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})"
_ARABIC_PAGE_RE = re.compile(
    r"^(?:[-–—•|\[\(]\s*)?\d{1,5}(?:\s*[-–—•|\]\)])?$"
)
_FRACTION_PAGE_RE = re.compile(r"^\d{1,4}\s*/\s*\d{1,4}$")
_LABELED_PAGE_RE = re.compile(
    rf"^(?:page|pages|faqe|faqja|p\.|pp\.|pg\.|f\.)\s*(?:\d{{1,5}}|{_ROMAN_NUMERAL_CORE})"
    r"(?:\s*(?:of|nga|/)\s*\d{1,5})?$",
    re.IGNORECASE,
)
_ROMAN_PAGE_RE = re.compile(
    rf"^(?:[-–—•|\[\(]\s*)?({_ROMAN_NUMERAL_CORE})(?:\s*[-–—•|\]\)])?$",
    re.IGNORECASE,
)

# Margin-key normalization helpers.
_LABELED_PAGE_FRAGMENT_RE = re.compile(
    r"(?:^|\s)(?:page|pages|faqe|faqja|p\.|pp\.|pg\.|f\.)\s*\d+(?:\s*(?:of|nga|/)\s*\d+)?(?=\s|$)",
    re.IGNORECASE,
)
_EDGE_ROMAN_RE = re.compile(
    rf"(?:^(?:{_ROMAN_NUMERAL_CORE})(?:\s{{2,}}|\s*[—–\-|•]\s*)"
    rf"|(?:\s{{2,}}|\s*[—–\-|•]\s*)(?:{_ROMAN_NUMERAL_CORE})$)",
    re.IGNORECASE,
)


def _clean_spaces(text: str) -> str:
    """Replace non-breaking spaces with regular spaces while preserving newlines."""
    return normalize_text(text).replace("\u00a0", " ").replace("\u202f", " ")


def _in_top_margin(blk: TextBlock) -> bool:
    """Return True if a positioned block resides inside the top margin band."""
    if blk.bbox is None or not blk.page_height or blk.page_height <= 0:
        return False
    _, y0, _, y1 = blk.bbox
    h = blk.page_height
    if y1 <= 0.11 * h:
        return True
    # Guard against tall blocks that start near the top but extend deep into the body.
    return y0 <= 0.08 * h and y1 <= 0.18 * h


def _in_bottom_margin(blk: TextBlock) -> bool:
    """Return True if a positioned block resides inside the bottom margin band."""
    if blk.bbox is None or not blk.page_height or blk.page_height <= 0:
        return False
    _, y0, _, y1 = blk.bbox
    h = blk.page_height
    if y0 >= 0.89 * h:
        return True
    # Guard against tall blocks that start in the body and end near the bottom.
    return y1 >= 0.93 * h and y0 >= 0.82 * h


def _is_standalone_page_number(text: str) -> bool:
    """Detect standalone Arabic (1, - 12 -, Page 4, Faqe 12) or Roman (i..cccxcix) page numbers."""
    cleaned = _clean_spaces(text).strip()
    if not cleaned or "\n" in cleaned or len(cleaned) > 32:
        return False

    if _ARABIC_PAGE_RE.match(cleaned):
        return True
    if _FRACTION_PAGE_RE.match(cleaned):
        return True
    if _LABELED_PAGE_RE.match(cleaned):
        return True

    return bool(_ROMAN_PAGE_RE.match(cleaned))


def _normalize_margin_key(text: str) -> str:
    """Normalize a margin candidate for cross-page frequency matching.

    Strips digits, labeled page markers, and edge Roman numerals so combined
    header + page number lines (e.g., ``KRONIKA E GURIT    47``) normalize to
    the same key across all pages.
    """
    s = _clean_spaces(text)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""
    s = _LABELED_PAGE_FRAGMENT_RE.sub(" ", s)
    s = re.sub(r"\d+", "", s)
    s = _EDGE_ROMAN_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip(" -–—•|:.,/()[]")
    s = s.lower()
    # Require at least two alphabetic characters so pure punctuation is ignored.
    if sum(1 for ch in s if ch.isalpha()) < 2:
        return ""
    return normalize_text(s)


def _dehyphenate_and_unwrap_block(blk: TextBlock) -> tuple[str, int, int]:
    """Repair intra-block hyphenation and soft-wrapped lines for a paragraph block.

    Returns ``(new_text, hyphens_joined, paragraphs_repaired)``.
    """
    text = _clean_spaces(blk.text)
    if blk.kind != "paragraph":
        return normalize_text(blk.text), 0, 0

    hyphens_joined = 0
    repaired = 0

    if "\n" not in text:
        return normalize_text(text), 0, 0

    # 1. Join cross-line hyphenated words with lowercase continuation (Albanian & English).
    text, n_lower = _INTRA_HYPHEN_LOWER_RE.subn(r"\1\2", text)
    hyphens_joined += n_lower

    # 2. Join any remaining Unicode soft hyphens (\u00ad) across line breaks.
    text, n_soft = _INTRA_SOFT_HYPHEN_RE.subn(r"\1\2", text)
    hyphens_joined += n_soft

    # 3. Preserve intentional hyphenated proper compounds (e.g., Shqipëri-\nKosovë).
    text, n_upper = _INTRA_HYPHEN_UPPER_RE.subn(r"\1-\2", text)

    # 4. Join remaining intra-paragraph soft wraps into single spaces.
    if "\n" in text:
        text = re.sub(r"[ \t]*\n[ \t]*", " ", text)
        repaired = 1
    elif n_lower > 0 or n_soft > 0 or n_upper > 0:
        repaired = 1

    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return normalize_text(text), hyphens_joined, repaired


def _ends_with_terminal_punct(text: str) -> bool:
    """Return True if text ends with sentence-terminating punctuation."""
    stripped = text.rstrip()
    if not stripped:
        return True
    return stripped[-1] in _TERMINAL_PUNCT


def _should_merge_same_page_lines(
    prev_blk: TextBlock,
    last_bbox: tuple[float, float, float, float] | None,
    curr_blk: TextBlock,
) -> bool:
    """Detect tightly spaced wrapped PDF lines belonging to the same paragraph."""
    if prev_blk.page is None or prev_blk.page != curr_blk.page:
        return False
    if last_bbox is None or curr_blk.bbox is None:
        return False

    # Require compatible font size and bold weight.
    if prev_blk.font_size is not None and curr_blk.font_size is not None:
        if abs(prev_blk.font_size - curr_blk.font_size) > 1.0:
            return False
    if prev_blk.is_bold != curr_blk.is_bold:
        return False

    px0, py0, px1, py1 = last_bbox
    cx0, cy0, cx1, cy1 = curr_blk.bbox
    box_h = py1 - py0
    if box_h <= 0:
        return False
    # For multi-line paragraph blocks, box_h spans multiple lines; bound by font height.
    if prev_blk.font_size is not None and prev_blk.font_size > 0:
        line_h = min(box_h, prev_blk.font_size * 1.35)
    else:
        line_h = box_h

    # First-line paragraph indent indicates a new paragraph.
    if abs(cx0 - px0) > 6.0:
        return False

    vertical_gap = cy0 - py1
    if vertical_gap < -2.0 or vertical_gap > 0.75 * line_h:
        return False

    # A noticeably short prior line ending in terminal punctuation is a paragraph end.
    prev_w = px1 - px0
    curr_w = cx1 - cx0
    if prev_w <= 0 or curr_w <= 0:
        return False
    return prev_w >= 0.80 * curr_w


def _merge_consecutive_body_blocks(
    blocks: list[TextBlock],
) -> tuple[list[TextBlock], int, int]:
    """Repair hyphen splits and broken sentences across consecutive paragraph blocks.

    Returns ``(merged_blocks, hyphens_joined, paragraphs_repaired)``.
    """
    if not blocks:
        return [], 0, 0

    merged: list[TextBlock] = []
    # Track the bbox of the last merged line for accurate vertical-gap checks.
    last_bboxes: list[tuple[float, float, float, float] | None] = []
    hyphens_joined = 0
    paragraphs_repaired = 0

    for blk in blocks:
        if not merged or blk.kind != "paragraph" or merged[-1].kind != "paragraph":
            merged.append(blk)
            last_bboxes.append(blk.bbox)
            continue

        prev = merged[-1]
        prev_txt = prev.text.rstrip()
        curr_txt = blk.text.lstrip()

        if not prev_txt or not curr_txt:
            merged.append(blk)
            last_bboxes.append(blk.bbox)
            continue

        # Only merge across same page, immediately adjacent pages, or unpaginated blocks.
        pages_compatible = (
            prev.page is None
            or blk.page is None
            or blk.page == prev.page
            or blk.page == prev.page + 1
        )
        if not pages_compatible:
            merged.append(blk)
            last_bboxes.append(blk.bbox)
            continue

        # Case 1: Cross-block hyphenated word with lowercase continuation.
        m_end = _END_HYPHEN_RE.search(prev_txt)
        m_start_lower = _START_LOWER_WORD_RE.match(curr_txt)
        if m_end and m_start_lower:
            joined = normalize_text(prev_txt[:-1] + curr_txt)
            merged[-1] = replace(prev, text=joined)
            last_bboxes[-1] = blk.bbox
            hyphens_joined += 1
            paragraphs_repaired += 1
            continue

        # Case 1b: Explicit Unicode soft hyphen (\u00ad) at end of block.
        m_soft = _END_SOFT_HYPHEN_RE.search(prev_txt)
        if m_soft and _START_LOWER_ANY_RE.match(curr_txt):
            joined = normalize_text(prev_txt[:-1] + curr_txt)
            merged[-1] = replace(prev, text=joined)
            last_bboxes[-1] = blk.bbox
            hyphens_joined += 1
            paragraphs_repaired += 1
            continue

        # Case 1c: Intentional hyphenated proper compound (e.g., Shqipëri- / Kosovë).
        if prev_txt.endswith("-") and m_end and _START_UPPER_COMPOUND_RE.match(curr_txt):
            joined = normalize_text(prev_txt + curr_txt)
            merged[-1] = replace(prev, text=joined)
            last_bboxes[-1] = blk.bbox
            paragraphs_repaired += 1
            continue

        # Case 2: Broken sentence — prior lacks terminal punct and next starts lowercase.
        if not _ends_with_terminal_punct(prev_txt) and _START_LOWER_ANY_RE.match(curr_txt):
            joined = normalize_text(f"{prev_txt} {curr_txt}")
            merged[-1] = replace(prev, text=joined)
            last_bboxes[-1] = blk.bbox
            paragraphs_repaired += 1
            continue

        # Case 3: Tightly-spaced same-page PDF line continuation within the same paragraph.
        if _should_merge_same_page_lines(prev, last_bboxes[-1], blk):
            joined = normalize_text(f"{prev_txt} {curr_txt}")
            merged[-1] = replace(prev, text=joined)
            last_bboxes[-1] = blk.bbox
            paragraphs_repaired += 1
            continue

        merged.append(blk)
        last_bboxes.append(blk.bbox)

    return merged, hyphens_joined, paragraphs_repaired


def clean_document_spatial(ir: DocumentIR) -> DocumentIR:
    """Run Pass 1 deterministic spatial + frequency book cleaning on ``ir``.

    Snapshots ``ir.raw_markdown`` BEFORE any mutation so Before/After diffs
    always retain the original text.
    """
    ir.snapshot_raw()

    if not ir.blocks:
        return ir

    # Work on fresh copies of blocks.
    working: list[TextBlock] = [replace(b) for b in ir.blocks]

    distinct_pages = len({b.page for b in working if b.page is not None})
    is_multipage = distinct_pages >= 2

    # Index first and last non-empty block per page for fallback page-number/margin checks
    # when blocks have page numbers but no bbox (e.g., OCR-only pages).
    page_first_idx: dict[int, int] = {}
    page_last_idx: dict[int, int] = {}
    for idx, blk in enumerate(working):
        if blk.page is None or not blk.text.strip():
            continue
        if blk.page not in page_first_idx:
            page_first_idx[blk.page] = idx
        page_last_idx[blk.page] = idx

    # ------------------------------------------------------------------
    # Step 1: Remove standalone Arabic and Roman page numbers.
    # ------------------------------------------------------------------
    removed_indices: set[int] = set()
    for idx, blk in enumerate(working):
        if blk.kind in SCREENPLAY_KINDS or blk.kind in {"code", "hr"}:
            continue
        if not _is_standalone_page_number(blk.text):
            continue

        in_margin = _in_top_margin(blk) or _in_bottom_margin(blk)
        at_page_edge = (
            is_multipage
            and blk.page is not None
            and (
                idx == page_first_idx.get(blk.page)
                or idx == page_last_idx.get(blk.page)
            )
        )
        if in_margin or at_page_edge:
            removed_indices.add(idx)
            ir.clean_stats.page_numbers_removed += 1

    # ------------------------------------------------------------------
    # Step 2: Frequency filter for repeating top headers & bottom footers.
    # ------------------------------------------------------------------
    if is_multipage:
        min_pages = max(2, math.ceil(0.4 * distinct_pages))
        top_key_pages: dict[str, set[int]] = defaultdict(set)
        bottom_key_pages: dict[str, set[int]] = defaultdict(set)

        # Track candidate blocks per band so we remove only margin occurrences.
        top_candidates: list[tuple[int, str]] = []
        bottom_candidates: list[tuple[int, str]] = []

        # Recompute first/last non-removed block per page for bbox-less fallback.
        rem_first: dict[int, int] = {}
        rem_last: dict[int, int] = {}
        for idx, blk in enumerate(working):
            if idx in removed_indices or blk.page is None or not blk.text.strip():
                continue
            if blk.page not in rem_first:
                rem_first[blk.page] = idx
            rem_last[blk.page] = idx

        for idx, blk in enumerate(working):
            if idx in removed_indices or blk.page is None:
                continue
            if blk.kind in SCREENPLAY_KINDS or blk.kind in {"code", "hr"}:
                continue

            key = _normalize_margin_key(blk.text)
            if not key:
                continue

            is_top = _in_top_margin(blk) or (
                blk.bbox is None
                and idx == rem_first.get(blk.page)
                and "\n" not in blk.text.strip()
                and len(blk.text.strip()) <= 120
            )
            is_bottom = _in_bottom_margin(blk) or (
                blk.bbox is None
                and idx == rem_last.get(blk.page)
                and "\n" not in blk.text.strip()
                and len(blk.text.strip()) <= 120
            )

            if is_top:
                top_key_pages[key].add(blk.page)
                top_candidates.append((idx, key))
            elif is_bottom:
                bottom_key_pages[key].add(blk.page)
                bottom_candidates.append((idx, key))

        repeating_headers = {k for k, pages in top_key_pages.items() if len(pages) >= min_pages}
        repeating_footers = {k for k, pages in bottom_key_pages.items() if len(pages) >= min_pages}

        for idx, key in top_candidates:
            if key in repeating_headers and idx not in removed_indices:
                removed_indices.add(idx)
                ir.clean_stats.headers_removed += 1

        for idx, key in bottom_candidates:
            if key in repeating_footers and idx not in removed_indices:
                removed_indices.add(idx)
                ir.clean_stats.footers_removed += 1

    surviving: list[TextBlock] = [
        blk for idx, blk in enumerate(working) if idx not in removed_indices
    ]

    # ------------------------------------------------------------------
    # Step 3: Intra-block hyphenation de-splitting & soft-wrap repair.
    # ------------------------------------------------------------------
    unwrapped: list[TextBlock] = []
    for blk in surviving:
        if blk.kind == "paragraph":
            new_text, n_hyph, n_rep = _dehyphenate_and_unwrap_block(blk)
            ir.clean_stats.hyphens_joined += n_hyph
            ir.clean_stats.paragraphs_repaired += n_rep
            unwrapped.append(replace(blk, text=new_text))
        elif blk.kind not in {"code", "hr"}:
            # Normalize non-breaking spaces cleanly without touching structure or newlines.
            cleaned = _clean_spaces(blk.text)
            unwrapped.append(replace(blk, text=cleaned))
        else:
            unwrapped.append(blk)

    # ------------------------------------------------------------------
    # Step 4: Cross-block hyphenation & broken-sentence paragraph repair.
    # ------------------------------------------------------------------
    final_blocks, cross_hyph, cross_rep = _merge_consecutive_body_blocks(unwrapped)
    ir.clean_stats.hyphens_joined += cross_hyph
    ir.clean_stats.paragraphs_repaired += cross_rep

    ir.blocks = final_blocks
    if final_blocks:
        ir.refresh_language()

    return ir
