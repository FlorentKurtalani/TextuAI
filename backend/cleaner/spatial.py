"""Pass 1: Deterministic spatial & frequency book/PDF body-text cleaner.

Implements TextuAI's Kindle-Grade Reflowable Book & Footnote Pipeline:
1. Removes standalone Arabic and Roman page numbers.
2. Removes repeating running headers and footers via top/bottom margin band + frequency filter.
3. Deduplicates accidental consecutive duplicate/near-duplicate OCR lines & blocks.
4. Detects and isolates bottom-of-page & embedded OCR footnotes (separator rules, smaller
   typography, European `¹)`/`²)` and standard markers) out of the main reading flow BEFORE
   paragraph stitching, linking inline markers to canonical `[^n]` references.
5. Strips PDF fixed-layout hard line wraps and universal Unicode right/left-margin & inline
   hyphenation splits (Albanian ë/ç/Ë/Ç & English aware, including doubled-consonant OCR
   splits like `ban–\\nnorë` -> `banorë`) for zero-margin reflow.
6. Runs an editorial structure pass promoting standalone Albanian/English chapter & section
   headers (`KREU I`, `KAPITULLI 1`, `PJESA E PARË`, `CHAPTER 1`, `PART ONE`, standalone
   Roman numerals, centered short title-case headers) to semantic H1/H2/H3 headings.
7. Stitches sentences and hyphenated words seamlessly across page boundaries.
8. Runs Albanian/bilingual punctuation spacing & auto-detected diacritic normalization.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import replace

from backend.cleaner.albanian import (
    UNIVERSAL_DASH_CLASS,
    clean_albanian_document,
    deduplicate_adjacent_blocks,
    deduplicate_ocr_lines,
    dehyphenate_text,
    is_albanian_text,
    should_dedup_boundary_consonant,
)
from backend.cleaner.footnotes import (
    _estimate_surviving_body_median,
    _link_inline_marker_in_page,
    _parse_footnote_entries,
    _unwrap_plain_text,
    extract_and_link_footnotes,
)
from backend.ir import DocumentIR, TextBlock, normalize_text

# Backward-compatible alias for callers importing `_extract_and_link_footnotes` from spatial.
_extract_and_link_footnotes = extract_and_link_footnotes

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

# Letter character classes with full Albanian (ë, ç, Ë, Ç) and Latin Extended diacritics.
_LETTER = r"A-Za-zÀ-ÖØ-öø-ÿ\u0100-\u024f\u1e00-\u1eff"
_LOWER = r"a-zà-öø-ÿ\u0101-\u024f\u1e01-\u1eff"
_UPPER = r"A-ZÀ-ÖØ-Þ\u0100-\u024e\u1e00-\u1efe"

# Cross-block boundary hyphenation patterns (universal Unicode dashes).
_END_HYPHEN_RE = re.compile(rf"([{_LETTER}]{{2,}})({UNIVERSAL_DASH_CLASS})$")
_END_SOFT_HYPHEN_RE = re.compile(rf"([{_LETTER}]+)\u00ad$")
_END_LETTERS_RE = re.compile(rf"([{_LETTER}]{{2,}})$")
_START_LOWER_WORD_RE = re.compile(rf"^([{_LOWER}]{{2,}})")
_START_LOWER_ANY_RE = re.compile(rf"^([{_LOWER}])")
_START_UPPER_COMPOUND_RE = re.compile(rf"^([{_UPPER}][{_LOWER}]+)")
_START_LEFT_HYPHEN_LOWER_RE = re.compile(rf"^{UNIVERSAL_DASH_CLASS}([{_LOWER}]{{2,}})")
_DIALOGUE_OR_BULLET_START_RE = re.compile(r"^[—–\-•]\s+")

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

# Editorial Structure Pass heading detectors.
_ORDINAL_SQ = r"(?:I|E)\s+(?:PARË|DYTË|TRETË|KATËRT|PESTË|GJASHTË|SHTATË|TETË|NËNTË|DHJETË)"
_ORDINAL_EN = r"(?:ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|ELEVEN|TWELVE|FIRST|SECOND|THIRD)"
_H1_PREFIX_RE = re.compile(
    rf"^(?:"
    rf"(?:KREU|KAPITULLI|PJESA|LIBRI|SEKSIONI)\s+(?:{_ORDINAL_SQ}|[IVXLCDM]+|\d{{1,3}})"
    rf"|(?:CHAPTER|PART|BOOK|SECTION)\s+(?:{_ORDINAL_EN}|[IVXLCDM]+|\d{{1,3}})"
    rf")(?:\s*[:.\-—–]\s*.+)?$",
    re.IGNORECASE,
)
_H1_STANDALONE_RE = re.compile(
    r"^(?:"
    r"PARATHËNIE|PARATHËNIA|HYRJE|HYRJA|PASFJALË|PËRFUNDIM|PËRFUNDIME|BIBLIOGRAFIA|"
    r"SHËNIM\s+I\s+AUTORIT|PROLOGU|EPILOGU|"
    r"PREFACE|FOREWORD|INTRODUCTION|PROLOGUE|EPILOGUE|CONCLUSION|AFTERWORD|"
    r"APPENDIX|BIBLIOGRAPHY|REFERENCES"
    r")(?:\s*[—–\-:]\s*.+)?$",
    re.IGNORECASE,
)
_STANDALONE_UPPER_ROMAN_RE = re.compile(
    r"^(?=[IVXLCDM]+$)(?:X{0,3})(?:IX|IV|V?I{0,3})$"
)
_NUMBERED_SUBHEADING_RE = re.compile(
    rf"^(?P<num>\d{{1,2}}(?:\.\d{{1,2}}){{1,2}})\s+[{_UPPER}].{{1,80}}$"
)
_HEADING_FORBIDDEN_END_RE = re.compile(r"[.,;!?…]$")
_FN_MARKER_RE = re.compile(r"\[\^[A-Za-z0-9_-]+\]")
_TITLE_MINOR_WORDS: frozenset[str] = frozenset(
    {
        "e",
        "i",
        "të",
        "së",
        "në",
        "me",
        "për",
        "nga",
        "dhe",
        "ose",
        "pa",
        "mbi",
        "nën",
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "by",
        "with",
        "from",
        "as",
    }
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


def _dehyphenate_and_unwrap_block(
    blk: TextBlock,
    *,
    is_albanian: bool = False,
) -> tuple[str, int, int]:
    """Repair intra-block universal hyphenation and soft-wrapped lines for a paragraph block.

    Returns ``(new_text, hyphens_joined, paragraphs_repaired)``.
    """
    text = _clean_spaces(blk.text)
    if blk.kind != "paragraph":
        return normalize_text(blk.text), 0, 0

    had_newline = "\n" in text
    text, hyphens_joined = dehyphenate_text(text, is_albanian=is_albanian)
    repaired = 0

    # Join remaining intra-paragraph soft wraps into single spaces for zero-margin reflow.
    if "\n" in text:
        text = re.sub(r"[ \t]*\n[ \t]*", " ", text)
        repaired = 1
    elif had_newline or hyphens_joined > 0:
        repaired = 1

    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return normalize_text(text), hyphens_joined, repaired


def _is_title_case_line(text: str) -> bool:
    """Return True if a short line is ALL-CAPS or clean Title Case."""
    words = [w.strip("()[]\"“”«»„:,—–-") for w in text.split()]
    alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
    if not alpha_words:
        return False

    alpha_chars = [ch for ch in text if ch.isalpha()]
    if len(alpha_chars) >= 3 and text == text.upper():
        return True

    # First word must start uppercase.
    if not alpha_words[0][0].isupper():
        return False

    significant = [
        w for idx, w in enumerate(alpha_words)
        if idx == 0 or w.lower() not in _TITLE_MINOR_WORDS
    ]
    if not significant:
        return False
    upper_count = sum(1 for w in significant if w[0].isupper())
    return upper_count == len(significant)


def _classify_editorial_heading(blk: TextBlock) -> int:
    """Return semantic heading level (1, 2, or 3) if ``blk`` is an editorial header, else 0."""
    if blk.kind != "paragraph":
        return 0

    txt = _clean_spaces(blk.text).strip()
    if not txt or "\n" in txt or len(txt) > 95:
        return 0
    if _HEADING_FORBIDDEN_END_RE.search(txt) or _FN_MARKER_RE.search(txt):
        return 0

    words = txt.split()
    if len(words) > 14:
        return 0

    # 1. Explicit Albanian / English chapter, part, or major front/back-matter heading -> H1.
    if _H1_PREFIX_RE.match(txt):
        return 1
    if len(words) <= 6 and _H1_STANDALONE_RE.match(txt):
        # Require uppercase or capitalized start (avoid accidental lowercase fragment).
        if txt[0].isupper():
            return 1

    # 2. Standalone uppercase Roman numeral (`I`, `II`, `III`, `IV`, ... `XXXIX`) -> H2.
    if _STANDALONE_UPPER_ROMAN_RE.match(txt) and len(txt) <= 7:
        return 2

    # 3. Numbered subsection (`1.1 Title` -> H2, `1.1.1 Title` -> H3).
    m_sub = _NUMBERED_SUBHEADING_RE.match(txt)
    if m_sub:
        dot_count = m_sub.group("num").count(".")
        return 3 if dot_count >= 2 else 2

    # 4. Centered short title-case / ALL-CAPS line without terminal period -> H2.
    # Guard: NEVER promote single 3-5 char garbage/non-dictionary OCR tokens (e.g. `Camc`)
    # on front-matter pages or in isolation into headings.
    if (
        blk.bbox is not None
        and blk.page_width is not None
        and blk.page_width > 0
        and 3 <= len(txt) <= 80
        and len(words) <= 10
        and not txt.endswith(":")
    ):
        if len(words) == 1 and len(txt) <= 5:
            return 0
        x0, _, x1, _ = blk.bbox
        bw = x1 - x0
        cx = (x0 + x1) / 2.0
        px = blk.page_width / 2.0
        if 0 < bw <= 0.72 * blk.page_width and abs(cx - px) <= 0.08 * blk.page_width:
            if _is_title_case_line(txt):
                return 2

    return 0


def _promote_editorial_headings(blocks: list[TextBlock]) -> list[TextBlock]:
    """Promote unclassified standalone editorial chapter/section headers to semantic headings."""
    out: list[TextBlock] = []
    for blk in blocks:
        lvl = _classify_editorial_heading(blk)
        if lvl > 0:
            out.append(replace(blk, kind="heading", level=lvl))
        else:
            out.append(blk)
    return out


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


_FRONT_MATTER_CUES_RE = re.compile(
    r"\b(?:botues[ei]?|shtëpia\s+botuese|përkthyer|përkthyesi|përktheu|"
    r"drejtues[ei]?|kolana|seria|isbn|issn|copyright|redaktor[ei]?|"
    r"lektor[ei]?|të\s+dhënat\s+e\s+botimit|shtypur\s+në|tirazhi|"
    r"botimi\s+i|all\s+rights\s+reserved|published\s+by|translated\s+by|"
    r"first\s+edition|dita\s+2000)\b|©",
    re.IGNORECASE,
)
_BODY_CHAPTER_CUE_RE = re.compile(
    r"^(?:kapitulli|chapter|kreu|pjesa|part)\s+(?:[ivxlcdm]+|\d+)\b",
    re.IGNORECASE,
)


def _is_all_caps_title_block(text: str) -> bool:
    """Return True if a short block is predominantly ALL-CAPS (e.g. cover/title/series header)."""
    cleaned = text.strip()
    if not cleaned or len(cleaned) > 120:
        return False
    letters = [ch for ch in cleaned if ch.isalpha()]
    if len(letters) < 4:
        return False
    upper_count = sum(1 for ch in letters if ch.isupper())
    return (upper_count / len(letters)) >= 0.85


def _detect_front_matter_pages(blocks: list[TextBlock]) -> set[int]:
    """Identify front-matter pages (pages 1–5) that must never be stitched across page boundaries.

    Flags a page `p` in `1..5` as front-matter if it is NOT a body chapter page and:
    - It contains publisher/colophon cues (`Botues`, `Përkthyer`, `Drejtues`, `Kolana`, `ISBN`, `©`,
      `Shtëpia Botuese`, etc.), OR
    - It is a sparse title/half-title/blurb page (`<= 180` total chars without trailing hyphenation
      or multi-sentence narrative prose), OR
    - At least half of its non-heading blocks are ALL-CAPS title lines.
    """
    page_blocks: dict[int, list[TextBlock]] = defaultdict(list)
    for blk in blocks:
        if blk.page is None or blk.page < 1 or blk.page > 5:
            continue
        if blk.text.strip():
            page_blocks[blk.page].append(blk)

    front_pages: set[int] = set()
    for p, blks in page_blocks.items():
        texts = [b.text.strip() for b in blks]
        combined = "\n".join(texts)

        # Real chapter pages (`KAPITULLI I`, `CHAPTER 1`, `KREU I`) are body matter, not front-matter.
        has_chapter_heading = any(
            b.kind == "heading" and _BODY_CHAPTER_CUE_RE.match(b.text.strip())
            for b in blks
        )
        if has_chapter_heading:
            continue

        if _FRONT_MATTER_CUES_RE.search(combined):
            front_pages.add(p)
            continue

        para_texts = [b.text.strip() for b in blks if b.kind == "paragraph"]
        caps_blocks = sum(1 for t in para_texts if _is_all_caps_title_block(t))
        if para_texts and (caps_blocks / len(para_texts)) >= 0.5:
            front_pages.add(p)
            continue

        # Sparse title/blurb/dedication page (<= 180 chars, no trailing hyphen split, not multi-sentence prose).
        last_txt = texts[-1] if texts else ""
        has_trailing_hyphen = bool(_END_HYPHEN_RE.search(last_txt) or _END_SOFT_HYPHEN_RE.search(last_txt))
        sentence_count = len(re.findall(r"[.!?](?:\s|$)", combined))
        if len(combined) <= 180 and not has_trailing_hyphen and sentence_count == 0:
            front_pages.add(p)
    return front_pages


def _merge_consecutive_body_blocks(
    blocks: list[TextBlock],
    *,
    is_albanian: bool = False,
) -> tuple[list[TextBlock], int, int, int]:
    """Repair hyphen splits and broken sentences across consecutive paragraph blocks & page breaks.

    Strictly guards front-matter pages (pages 1–5 when short/sparse, ALL-CAPS title blocks, or
    containing publisher/colophon cues) against cross-page paragraph stitching.

    Returns ``(merged_blocks, hyphens_joined, paragraphs_repaired, cross_page_joins)``.
    """
    if not blocks:
        return [], 0, 0, 0

    front_matter_pages = _detect_front_matter_pages(blocks)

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

        # Front-Matter Cross-Page Stitch Guard: never stitch across front-matter pages
        # or merge ALL-CAPS title blocks / publisher colophon lines into adjacent paragraphs.
        prev_is_caps = _is_all_caps_title_block(prev_txt)
        curr_is_caps = _is_all_caps_title_block(curr_txt)
        if prev_is_caps or curr_is_caps:
            merged.append(blk)
            last_bboxes.append(blk.bbox)
            continue
        if is_cross_page and (
            (prev.page in front_matter_pages) or (blk.page in front_matter_pages)
        ):
            merged.append(blk)
            last_bboxes.append(blk.bbox)
            continue
        if (
            prev.page == blk.page
            and prev.page in front_matter_pages
            and (
                _FRONT_MATTER_CUES_RE.search(prev_txt)
                or _FRONT_MATTER_CUES_RE.search(curr_txt)
            )
        ):
            merged.append(blk)
            last_bboxes.append(blk.bbox)
            continue

        # Case 1: Cross-block right-margin universal dash with lowercase continuation.
        m_end = _END_HYPHEN_RE.search(prev_txt)
        m_start_lower = _START_LOWER_WORD_RE.match(curr_txt)
        if m_end and m_start_lower:
            prefix = m_end.group(1)
            suffix = m_start_lower.group(1)
            block_sq = is_albanian or is_albanian_text(prev_txt + " " + curr_txt)
            if should_dedup_boundary_consonant(prefix, suffix, is_albanian=block_sq):
                joined = normalize_text(prev_txt[:-1] + curr_txt[1:])
            else:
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

        # Case 1d: Cross-block left-margin dash on continuation (`ban` / `-orë` or `–orë`).
        m_end_letters = _END_LETTERS_RE.search(prev_txt)
        m_left_dash = _START_LEFT_HYPHEN_LOWER_RE.match(curr_txt)
        if m_end_letters and m_left_dash:
            prefix = m_end_letters.group(1)
            suffix = m_left_dash.group(1)
            block_sq = is_albanian or is_albanian_text(prev_txt + " " + curr_txt)
            remainder = curr_txt[1:]
            if should_dedup_boundary_consonant(prefix, suffix, is_albanian=block_sq):
                joined = normalize_text(prev_txt + remainder[1:])
            else:
                joined = normalize_text(prev_txt + remainder)
            merged[-1] = replace(prev, text=joined, page=blk.page)
            last_bboxes[-1] = blk.bbox
            hyphens_joined += 1
            paragraphs_repaired += 1
            if is_cross_page:
                cross_page_joins += 1
            continue

        # Never merge a dialogue line or list bullet (`— Mirëdita`, `– Po`, `- Item`) into previous block.
        if _DIALOGUE_OR_BULLET_START_RE.match(curr_txt):
            merged.append(blk)
            last_bboxes.append(blk.bbox)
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


def clean_document_spatial(ir: DocumentIR, *, albanian_fix: bool = True) -> DocumentIR:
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

    # Pre-detect Albanian context (including OCR-corrupted `è/é/ê/ẽ` Albanian).
    sample_text = "\n".join(b.text for b in surviving[:100] if b.kind not in {"code", "hr"} and b.text)
    doc_is_albanian = is_albanian_text(sample_text, ir.metadata.language)

    # ------------------------------------------------------------------
    # Step 2.5: Deduplicate consecutive OCR lines & blocks BEFORE footnote extraction
    #           (removes repeated lines immediately above footnote blocks cleanly).
    # ------------------------------------------------------------------
    deduped_surviving: list[TextBlock] = []
    pre_dups = 0
    for blk in surviving:
        if blk.kind in PROTECTED_KINDS:
            deduped_surviving.append(blk)
            continue
        new_txt, n_dup = deduplicate_ocr_lines(blk.text)
        pre_dups += n_dup
        deduped_surviving.append(replace(blk, text=new_txt))
    surviving, block_dups = deduplicate_adjacent_blocks(deduped_surviving)
    ir.clean_stats.duplicate_lines_removed += pre_dups + block_dups

    # ------------------------------------------------------------------
    # Step 3: Isolate bottom-of-page & embedded footnotes BEFORE paragraph stitching.
    # ------------------------------------------------------------------
    surviving, extracted_footnotes = extract_and_link_footnotes(
        surviving,
        ir.page_separator_ys,
        starting_id=len(ir.footnotes) + 1,
        is_albanian=doc_is_albanian,
    )
    if extracted_footnotes:
        ir.footnotes.extend(extracted_footnotes)
        ir.clean_stats.footnotes_isolated += len(extracted_footnotes)

    # ------------------------------------------------------------------
    # Step 4: Zero-margin reflow — universal intra-block hyphen de-split & unwrap.
    # ------------------------------------------------------------------
    unwrapped: list[TextBlock] = []
    for blk in surviving:
        if blk.kind == "paragraph":
            new_text, n_hyph, n_rep = _dehyphenate_and_unwrap_block(
                blk,
                is_albanian=doc_is_albanian,
            )
            ir.clean_stats.hyphens_joined += n_hyph
            ir.clean_stats.paragraphs_repaired += n_rep
            unwrapped.append(replace(blk, text=new_text))
        elif blk.kind not in {"code", "hr"}:
            cleaned = _clean_spaces(blk.text)
            unwrapped.append(replace(blk, text=cleaned))
        else:
            unwrapped.append(blk)

    # ------------------------------------------------------------------
    # Step 4.5: Editorial Structure Pass — promote standalone chapter/section headers.
    # ------------------------------------------------------------------
    structured = _promote_editorial_headings(unwrapped)

    # ------------------------------------------------------------------
    # Step 5: Cross-page paragraph stitching & universal cross-block hyphen joining.
    # ------------------------------------------------------------------
    final_blocks, cross_hyph, cross_rep, cross_joins = _merge_consecutive_body_blocks(
        structured,
        is_albanian=doc_is_albanian,
    )
    ir.clean_stats.hyphens_joined += cross_hyph
    ir.clean_stats.paragraphs_repaired += cross_rep
    ir.clean_stats.cross_page_joins += cross_joins
    ir.clean_stats.headings_detected = sum(1 for b in final_blocks if b.kind == "heading")

    ir.blocks = final_blocks

    # ------------------------------------------------------------------
    # Step 6: Albanian/bilingual punctuation spacing, dedup, & diacritic normalization.
    # ------------------------------------------------------------------
    clean_albanian_document(ir, enabled=albanian_fix)

    if ir.blocks:
        ir.refresh_language()

    return ir


__all__ = [
    "PROTECTED_KINDS",
    "SCREENPLAY_KINDS",
    "_estimate_surviving_body_median",
    "_extract_and_link_footnotes",
    "_link_inline_marker_in_page",
    "_parse_footnote_entries",
    "_unwrap_plain_text",
    "clean_document_spatial",
]
