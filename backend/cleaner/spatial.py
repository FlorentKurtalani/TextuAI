"""Pass 1: Deterministic spatial & frequency book/PDF body-text cleaner.

Implements TextuAI's Kindle-Grade Reflowable Book & Footnote Pipeline:
1. Removes standalone Arabic and Roman page numbers.
2. Removes repeating running headers and footers via top/bottom margin band + frequency filter.
3. Detects and isolates bottom-of-page footnotes (separator rules, smaller typography, leading
   markers) out of the main reading flow BEFORE paragraph stitching, linking inline markers
   to canonical `[^n]` references.
4. Strips PDF fixed-layout hard line wraps and cross-line hyphenation splits (Albanian ë/ç/Ë/Ç
   & English aware) for zero-margin reflow.
5. Stitches sentences and hyphenated words seamlessly across page boundaries.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import replace

from backend.ir import DocumentIR, Footnote, TextBlock, normalize_text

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

# Footnote marker detection & superscript translation tables.
_SUP_TO_ASCII = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_ASCII_TO_SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_FOOTNOTE_LINE_START_RE = re.compile(
    r"^(?:"
    r"(?P<sup>[¹²³⁴⁵⁶⁷⁸⁹⁰]{1,3})\s+"
    r"|\[\^?(?P<brack>\d{1,3}|[*†‡§])\]:?\s+"
    r"|(?P<num>\d{1,3})[.)]\s+"
    r"|(?P<sym>[*†‡§])\s+"
    r")(?P<body>.+)$"
)
_FOOTNOTE_BARE_NUM_RE = re.compile(r"^(?P<num>\d{1,3})\s+(?P<body>\S.+)$")
_FOOTNOTE_RULE_TEXT_RE = re.compile(r"^[_—–\-─━]{4,}$")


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
    return y0 <= 0.08 * h and y1 <= 0.18 * h


def _in_bottom_margin(blk: TextBlock) -> bool:
    """Return True if a positioned block resides inside the bottom margin band."""
    if blk.bbox is None or not blk.page_height or blk.page_height <= 0:
        return False
    _, y0, _, y1 = blk.bbox
    h = blk.page_height
    if y0 >= 0.89 * h:
        return True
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
    """Normalize a margin candidate for cross-page frequency matching."""
    s = _clean_spaces(text)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""
    s = _LABELED_PAGE_FRAGMENT_RE.sub(" ", s)
    s = re.sub(r"\d+", "", s)
    s = _EDGE_ROMAN_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip(" -–—•|:.,/()[]")
    s = s.lower()
    if sum(1 for ch in s if ch.isalpha()) < 2:
        return ""
    return normalize_text(s)


def _estimate_surviving_body_median(blocks: list[TextBlock]) -> float:
    """Compute character-weighted median font size of surviving digital paragraph blocks."""
    weights: Counter[float] = Counter()
    for blk in blocks:
        if blk.kind != "paragraph" or blk.is_ocr or blk.font_size is None:
            continue
        txt = blk.text.strip()
        if not txt:
            continue
        rounded = round(blk.font_size * 2.0) / 2.0
        weights[rounded] += len(txt)

    if not weights:
        return 0.0
    total = sum(weights.values())
    mid = total / 2.0
    acc = 0.0
    for sz, cnt in sorted(weights.items()):
        acc += cnt
        if acc >= mid:
            return sz
    return weights.most_common(1)[0][0]


def _unwrap_plain_text(text: str) -> str:
    """De-hyphenate and unwrap soft line breaks inside a footnote body."""
    cleaned = _clean_spaces(text)
    if "\n" not in cleaned:
        return normalize_text(re.sub(r"[ \t]{2,}", " ", cleaned).strip())
    cleaned = _INTRA_HYPHEN_LOWER_RE.sub(r"\1\2", cleaned)
    cleaned = _INTRA_SOFT_HYPHEN_RE.sub(r"\1\2", cleaned)
    cleaned = _INTRA_HYPHEN_UPPER_RE.sub(r"\1-\2", cleaned)
    cleaned = re.sub(r"[ \t]*\n[ \t]*", " ", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return normalize_text(cleaned)


def _parse_footnote_entries(
    fn_blocks: list[TextBlock],
    *,
    allow_bare_number: bool,
) -> list[tuple[str, str]]:
    """Split one or more footnote blocks into `(marker, body_text)` tuples."""
    entries: list[tuple[str, list[str]]] = []

    for blk in fn_blocks:
        raw = _clean_spaces(blk.text).strip()
        if not raw or _FOOTNOTE_RULE_TEXT_RE.match(raw):
            continue
        for raw_line in raw.splitlines():
            line = raw_line.strip()
            if not line or _FOOTNOTE_RULE_TEXT_RE.match(line):
                continue

            m = _FOOTNOTE_LINE_START_RE.match(line)
            if m:
                raw_marker = (
                    m.group("sup")
                    or m.group("brack")
                    or m.group("num")
                    or m.group("sym")
                    or ""
                )
                marker = raw_marker.translate(_SUP_TO_ASCII).strip()
                entries.append((marker, [m.group("body").strip()]))
                continue

            if allow_bare_number:
                m_bare = _FOOTNOTE_BARE_NUM_RE.match(line)
                if m_bare:
                    entries.append((m_bare.group("num").strip(), [m_bare.group("body").strip()]))
                    continue

            if entries:
                entries[-1][1].append(line)
            else:
                # Unmarked footnote text below an explicit separator rule.
                entries.append(("", [line]))

    result: list[tuple[str, str]] = []
    for marker, lines in entries:
        body = _unwrap_plain_text("\n".join(lines))
        if body:
            result.append((marker, body))
    return result


def _link_inline_marker_in_page(
    page_blocks: list[TextBlock],
    orig_marker: str,
    global_id: str,
) -> bool:
    """Replace the matching inline footnote marker on a page with canonical `[^global_id]`."""
    if not orig_marker:
        return False

    canonical = f"[^{global_id}]"
    patterns: list[re.Pattern[str]] = []

    if orig_marker.isdigit():
        sup_seq = orig_marker.translate(_ASCII_TO_SUP)
        # 1. Unicode superscript digits (e.g., `shqiptare¹` or `prose.¹`)
        patterns.append(
            re.compile(rf"(?<![⁰¹²³⁴⁵⁶⁷⁸⁹]){re.escape(sup_seq)}(?![⁰¹²³⁴⁵⁶⁷⁸⁹])")
        )
        # 2. Bracketed reference `[1]` or `[^1]`
        patterns.append(re.compile(rf"\[\^?{re.escape(orig_marker)}\]"))
        # 3. Caret notation `^1`
        patterns.append(re.compile(rf"(?<!\[)\^{re.escape(orig_marker)}\b"))
    else:
        esc = re.escape(orig_marker)
        patterns.append(re.compile(rf"\[\^?{esc}\]"))
        patterns.append(re.compile(rf"(?<=[{_LETTER}.,;:!?»”\")\]]){esc}"))

    for pat in patterns:
        for blk in page_blocks:
            if blk.kind in {"code", "hr"} or not blk.text:
                continue
            new_text, count = pat.subn(canonical, blk.text, count=1)
            if count > 0:
                blk.text = normalize_text(new_text)
                return True
    return False


def _extract_and_link_footnotes(
    blocks: list[TextBlock],
    page_separator_ys: dict[int, list[float]],
    starting_id: int = 1,
) -> tuple[list[TextBlock], list[Footnote]]:
    """Detect bottom-of-page footnotes, isolate them from body flow, and link inline markers."""
    if not blocks:
        return blocks, []

    body_median = _estimate_surviving_body_median(blocks)

    # Group block indices by page while preserving original order.
    page_indices: dict[int, list[int]] = defaultdict(list)
    for idx, blk in enumerate(blocks):
        if blk.page is not None:
            page_indices[blk.page].append(idx)

    footnote_block_indices: set[int] = set()
    extracted: list[Footnote] = []
    next_fn_id = starting_id

    for page_num in sorted(page_indices.keys()):
        idxs = page_indices[page_num]
        sep_ys = page_separator_ys.get(page_num, [])
        # Use the lowest separator rule in the lower half of the page if multiple exist.
        sep_y = max(sep_ys) if sep_ys else None

        # Scan from the bottom of the page upward to capture contiguous bottom footnotes.
        page_fn_idxs: list[int] = []
        found_fn_below = False

        for idx in reversed(idxs):
            blk = blocks[idx]
            if blk.kind in PROTECTED_KINDS:
                if found_fn_below:
                    break
                continue

            txt = _clean_spaces(blk.text).strip()
            if not txt:
                continue

            # Text-only horizontal rule line (e.g. `_______`) immediately above footnotes.
            if _FOOTNOTE_RULE_TEXT_RE.match(txt):
                if found_fn_below:
                    footnote_block_indices.add(idx)
                    break
                continue

            has_bbox = blk.bbox is not None and bool(blk.page_height and blk.page_height > 0)
            y0 = blk.bbox[1] if (has_bbox and blk.bbox is not None) else 0.0
            ph = blk.page_height or 0.0
            in_lower_half = has_bbox and (y0 >= 0.52 * ph)
            in_lower_band = has_bbox and (y0 >= 0.65 * ph)

            below_sep = bool(sep_y is not None and has_bbox and y0 >= sep_y - 4.0)
            smaller_font = bool(
                blk.font_size is not None
                and body_median > 0
                and blk.font_size <= body_median * 0.90
            )
            first_line = txt.splitlines()[0].strip()
            has_lead_marker = bool(_FOOTNOTE_LINE_START_RE.match(first_line))
            has_bare_marker = bool(_FOOTNOTE_BARE_NUM_RE.match(first_line))

            is_footnote = False
            if below_sep:
                is_footnote = True
            elif in_lower_band and smaller_font and (has_lead_marker or has_bare_marker or found_fn_below):
                is_footnote = True
            elif in_lower_half and smaller_font and (has_lead_marker or found_fn_below):
                is_footnote = True
            elif in_lower_band and has_lead_marker and len(txt) <= 500:
                is_footnote = True
            elif not has_bbox and has_lead_marker and len(txt) <= 500 and idx == idxs[-1]:
                # OCR / bbox-less page with explicit footnote marker at the very bottom.
                is_footnote = True

            if is_footnote:
                page_fn_idxs.append(idx)
                footnote_block_indices.add(idx)
                found_fn_below = True
            elif found_fn_below:
                # Reached main body text above the footnote area.
                break

        if not page_fn_idxs:
            continue

        page_fn_idxs.reverse()
        fn_blocks = [blocks[i] for i in page_fn_idxs]
        allow_bare = bool(
            sep_y is not None
            or any(
                b.font_size is not None and body_median > 0 and b.font_size <= body_median * 0.90
                for b in fn_blocks
            )
        )
        parsed_entries = _parse_footnote_entries(fn_blocks, allow_bare_number=allow_bare)

        # Surviving body blocks on this same page for inline reference linking.
        page_body_blocks = [
            blocks[i] for i in idxs if i not in footnote_block_indices
        ]

        for orig_marker, fn_body in parsed_entries:
            fid = str(next_fn_id)
            next_fn_id += 1
            marker_label = orig_marker or fid
            _link_inline_marker_in_page(page_body_blocks, orig_marker, fid)
            extracted.append(
                Footnote(
                    id=fid,
                    marker=marker_label,
                    text=fn_body,
                    page=page_num,
                )
            )

    surviving = [blk for idx, blk in enumerate(blocks) if idx not in footnote_block_indices]
    return surviving, extracted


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

    # 4. Join remaining intra-paragraph soft wraps into single spaces for zero-margin reflow.
    if "\n" in text:
        text = re.sub(r"[ \t]*\n[ \t]*", " ", text)
        repaired = 1
    elif n_lower > 0 or n_soft > 0 or n_upper > 0:
        repaired = 1

    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return normalize_text(text), hyphens_joined, repaired


def _ends_with_terminal_punct(text: str) -> bool:
    """Return True if text ends with sentence-terminating punctuation (ignoring trailing footnote refs)."""
    stripped = re.sub(r"(?:\[\^[A-Za-z0-9_-]+\])+$", "", text.rstrip()).rstrip()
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

    if abs(cx0 - px0) > 6.0:
        return False

    vertical_gap = cy0 - py1
    if vertical_gap < -2.0 or vertical_gap > 0.75 * line_h:
        return False

    prev_w = px1 - px0
    curr_w = cx1 - cx0
    if prev_w <= 0 or curr_w <= 0:
        return False
    return prev_w >= 0.80 * curr_w


def _merge_consecutive_body_blocks(
    blocks: list[TextBlock],
) -> tuple[list[TextBlock], int, int, int]:
    """Repair hyphen splits and broken sentences across consecutive paragraph blocks & page breaks.

    Returns ``(merged_blocks, hyphens_joined, paragraphs_repaired, cross_page_joins)``.
    """
    if not blocks:
        return [], 0, 0, 0

    merged: list[TextBlock] = []
    last_bboxes: list[tuple[float, float, float, float] | None] = []
    hyphens_joined = 0
    paragraphs_repaired = 0
    cross_page_joins = 0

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

        is_cross_page = (
            prev.page is not None
            and blk.page is not None
            and blk.page == prev.page + 1
        )
        pages_compatible = (
            prev.page is None
            or blk.page is None
            or blk.page == prev.page
            or is_cross_page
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
            merged[-1] = replace(prev, text=joined, page=blk.page)
            last_bboxes[-1] = blk.bbox
            hyphens_joined += 1
            paragraphs_repaired += 1
            if is_cross_page:
                cross_page_joins += 1
            continue

        # Case 1b: Explicit Unicode soft hyphen (\u00ad) at end of block.
        m_soft = _END_SOFT_HYPHEN_RE.search(prev_txt)
        if m_soft and _START_LOWER_ANY_RE.match(curr_txt):
            joined = normalize_text(prev_txt[:-1] + curr_txt)
            merged[-1] = replace(prev, text=joined, page=blk.page)
            last_bboxes[-1] = blk.bbox
            hyphens_joined += 1
            paragraphs_repaired += 1
            if is_cross_page:
                cross_page_joins += 1
            continue

        # Case 1c: Intentional hyphenated proper compound (e.g., Shqipëri- / Kosovë).
        if prev_txt.endswith("-") and m_end and _START_UPPER_COMPOUND_RE.match(curr_txt):
            joined = normalize_text(prev_txt + curr_txt)
            merged[-1] = replace(prev, text=joined, page=blk.page)
            last_bboxes[-1] = blk.bbox
            paragraphs_repaired += 1
            if is_cross_page:
                cross_page_joins += 1
            continue

        # Case 2: Broken sentence — prior lacks terminal punct and next starts lowercase
        # OR crosses a page boundary mid-sentence (including capitalized proper nouns).
        if not _ends_with_terminal_punct(prev_txt) and (
            _START_LOWER_ANY_RE.match(curr_txt) or is_cross_page
        ):
            joined = normalize_text(f"{prev_txt} {curr_txt}")
            merged[-1] = replace(prev, text=joined, page=blk.page)
            last_bboxes[-1] = blk.bbox
            paragraphs_repaired += 1
            if is_cross_page:
                cross_page_joins += 1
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

    return merged, hyphens_joined, paragraphs_repaired, cross_page_joins


def clean_document_spatial(ir: DocumentIR) -> DocumentIR:
    """Run Pass 1 deterministic spatial + frequency book cleaning & reflow on ``ir``.

    Snapshots ``ir.raw_markdown`` BEFORE any mutation so Before/After diffs
    always retain the original text.
    """
    ir.snapshot_raw()

    if not ir.blocks:
        return ir

    working: list[TextBlock] = [replace(b) for b in ir.blocks]

    distinct_pages = len({b.page for b in working if b.page is not None})
    is_multipage = distinct_pages >= 2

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

        top_candidates: list[tuple[int, str]] = []
        bottom_candidates: list[tuple[int, str]] = []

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
    # Step 3: Isolate bottom-of-page footnotes BEFORE paragraph stitching.
    # ------------------------------------------------------------------
    surviving, extracted_footnotes = _extract_and_link_footnotes(
        surviving,
        ir.page_separator_ys,
        starting_id=len(ir.footnotes) + 1,
    )
    if extracted_footnotes:
        ir.footnotes.extend(extracted_footnotes)
        ir.clean_stats.footnotes_isolated += len(extracted_footnotes)

    # ------------------------------------------------------------------
    # Step 4: Zero-margin reflow — intra-block hyphen de-split & unwrap.
    # ------------------------------------------------------------------
    unwrapped: list[TextBlock] = []
    for blk in surviving:
        if blk.kind == "paragraph":
            new_text, n_hyph, n_rep = _dehyphenate_and_unwrap_block(blk)
            ir.clean_stats.hyphens_joined += n_hyph
            ir.clean_stats.paragraphs_repaired += n_rep
            unwrapped.append(replace(blk, text=new_text))
        elif blk.kind not in {"code", "hr"}:
            cleaned = _clean_spaces(blk.text)
            unwrapped.append(replace(blk, text=cleaned))
        else:
            unwrapped.append(blk)

    # ------------------------------------------------------------------
    # Step 5: Cross-page paragraph stitching & hyphen joining.
    # ------------------------------------------------------------------
    final_blocks, cross_hyph, cross_rep, cross_joins = _merge_consecutive_body_blocks(unwrapped)
    ir.clean_stats.hyphens_joined += cross_hyph
    ir.clean_stats.paragraphs_repaired += cross_rep
    ir.clean_stats.cross_page_joins += cross_joins
    ir.clean_stats.headings_detected = sum(1 for b in final_blocks if b.kind == "heading")

    ir.blocks = final_blocks
    if final_blocks:
        ir.refresh_language()

    return ir
