"""Footnote extraction, embedded-OCR splitting, and inline marker linking.

Supports all European/Albanian and standard footnote conventions at both
footnote-definition line starts and inline body positions:
- Superscript + paren: `¹)`, `²)`, `³)` ... (`[¹²³⁴⁵⁶⁷⁸⁹⁰]{1,3}\\)`)
- Number + paren: `1)`, `2)` ... (`\\d{1,3}\\)`)
- Bracketed: `[1]`, `[^1]`
- Bare superscript: `¹`, `²`
- Numbered dot: `1.`, `2.`
- Asterisk & symbols: `*`, `†`, `‡`, `§`

Handles digital PDFs (separator rules, lower-band smaller fonts), trailing
bbox-less/OCR blocks, AND footnotes embedded at the bottom of a single OCR'd
text block. Cleans extracted footnote bodies with the universal de-hyphenator.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import replace

from backend.cleaner.albanian import dehyphenate_text, is_albanian_text
from backend.ir import Footnote, TextBlock, normalize_text

# Block kinds that must never be split or treated as footnote containers.
_PROTECTED_KINDS: frozenset[str] = frozenset(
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

_LETTER = r"A-Za-zÀ-ÖØ-öø-ÿËëÇç\u0100-\u024f\u1e00-\u1eff"

# Superscript <-> ASCII digit translation tables.
_SUP_TO_ASCII = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_ASCII_TO_SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")

# Footnote-definition line-start matcher (checks `¹)` BEFORE bare `¹`).
_FOOTNOTE_LINE_START_RE = re.compile(
    r"^(?:"
    r"(?P<sup_paren>[¹²³⁴⁵⁶⁷⁸⁹⁰]{1,3})\)\s*"
    r"|(?P<sup>[¹²³⁴⁵⁶⁷⁸⁹⁰]{1,3})\s+"
    r"|\[\^?(?P<brack>\d{1,3}|[*†‡§])\]:?\s+"
    r"|(?P<num>\d{1,3})[.)]\s+"
    r"|(?P<sym>[*†‡§])\s+"
    r")(?P<body>\S.*)$"
)

# Unambiguously footnote-only markers (never confused with ordinary numbered/bulleted lists).
_STRONG_FOOTNOTE_START_RE = re.compile(
    r"^(?:"
    r"(?P<sup_paren>[¹²³⁴⁵⁶⁷⁸⁹⁰]{1,3})\)\s*"
    r"|(?P<sup>[¹²³⁴⁵⁶⁷⁸⁹⁰]{1,3})\s+"
    r"|\[\^?(?P<brack>\d{1,3}|[*†‡§])\]:?\s+"
    r"|(?P<sym>[†‡§])\s+"
    r")(?P<body>\S.*)$"
)

# Bare-number footnote line used when below an explicit separator rule or smaller footnote font.
_FOOTNOTE_BARE_NUM_RE = re.compile(r"^(?P<num>\d{1,3})\s+(?P<body>\S.+)$")

# Text-only horizontal rule line separating body text from footnotes.
_FOOTNOTE_RULE_TEXT_RE = re.compile(r"^[_—–\-─━=]{4,}$")

# Terminal sentence punctuation indicating a complete footnote (not continuing to next page).
_FN_TERMINAL_PUNCT: frozenset[str] = frozenset({".", "!", "?", "»", "”", '"', "…"})


def _ends_with_terminal_punct(text: str) -> bool:
    """Return True if ``text`` ends with terminal sentence punctuation."""
    stripped = normalize_text(text).rstrip()
    if not stripped:
        return True
    return stripped[-1] in _FN_TERMINAL_PUNCT


def _stitch_footnote_continuation(
    prev_text: str,
    cont_text: str,
    *,
    is_albanian: bool = False,
) -> str:
    """Append a multi-page footnote continuation cleanly onto ``prev_text``."""
    left = normalize_text(prev_text).rstrip()
    right = normalize_text(cont_text).lstrip()
    if not left:
        return right
    if not right:
        return left
    # Handle hyphenated word split across page break inside a footnote.
    if left[-1] in "-\u00ad\u00ac\u2010\u2011\u2012\u2013\u2014\u2212":
        joined, n_joined = dehyphenate_text(f"{left}\n{right}", is_albanian=is_albanian)
        if n_joined > 0:
            return _unwrap_plain_text(joined, is_albanian=is_albanian)
    return normalize_text(f"{left} {right}")


def _clean_spaces(text: str) -> str:
    """Replace non-breaking spaces with regular spaces while preserving newlines."""
    return normalize_text(text).replace("\u00a0", " ").replace("\u202f", " ")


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


def _unwrap_plain_text(text: str, *, is_albanian: bool = False) -> str:
    """Universally de-hyphenate and unwrap soft line breaks inside a footnote body."""
    cleaned = _clean_spaces(text)
    if not cleaned:
        return ""
    cleaned, _ = dehyphenate_text(cleaned, is_albanian=is_albanian)
    if "\n" in cleaned:
        cleaned = re.sub(r"[ \t]*\n[ \t]*", " ", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return normalize_text(cleaned)


def _extract_marker_from_match(match: re.Match[str]) -> str:
    """Normalize a regex match group from `_FOOTNOTE_LINE_START_RE` to canonical ASCII marker."""
    groups = match.groupdict()
    raw_marker = (
        groups.get("sup_paren")
        or groups.get("sup")
        or groups.get("brack")
        or groups.get("num")
        or groups.get("sym")
        or ""
    )
    return raw_marker.translate(_SUP_TO_ASCII).strip()


def _build_inline_patterns(orig_marker: str) -> list[re.Pattern[str]]:
    """Build ordered inline-reference patterns for ``orig_marker``.

    Critically matches `¹)` / `²)` BEFORE bare `¹` / `²` so no stray `)` is ever
    left behind, and only matches `1)` inline when attached to a word or punctuation
    (never matching standalone numbered list items like `1) First item`).
    """
    patterns: list[re.Pattern[str]] = []
    if orig_marker.isdigit():
        sup_seq = orig_marker.translate(_ASCII_TO_SUP)
        # 1. Superscript + closing paren (`filozofinë¹)`, `Heraklitit²)`) — MUST precede bare superscript!
        patterns.append(
            re.compile(rf"(?<![⁰¹²³⁴⁵⁶⁷⁸⁹]){re.escape(sup_seq)}\)")
        )
        # 2. Bare Unicode superscript digits (`shqiptare¹`, `prose.¹`)
        patterns.append(
            re.compile(rf"(?<![⁰¹²³⁴⁵⁶⁷⁸⁹]){re.escape(sup_seq)}(?![⁰¹²³⁴⁵⁶⁷⁸⁹])")
        )
        # 3. Bracketed reference (`[1]` or `[^1]`)
        patterns.append(re.compile(rf"\[\^?{re.escape(orig_marker)}\]"))
        # 4. Caret notation (`^1`)
        patterns.append(re.compile(rf"(?<!\[)\^{re.escape(orig_marker)}\b"))
        # 5. Word/punctuation-attached number + paren (`filozofinë1)`, `fjalë.1)`)
        patterns.append(
            re.compile(rf"(?<=[{_LETTER}.,;:!?»”\"'\]]){re.escape(orig_marker)}\)")
        )
    else:
        esc = re.escape(orig_marker)
        patterns.append(re.compile(rf"\[\^?{esc}\]"))
        patterns.append(re.compile(rf"(?<=[{_LETTER}.,;:!?»”\")\]]){esc}\)"))
        patterns.append(re.compile(rf"(?<=[{_LETTER}.,;:!?»”\")\]]){esc}"))
    return patterns


def _has_inline_marker_in_text(text: str, marker: str) -> bool:
    """Return True if ``text`` contains an inline occurrence of ``marker``."""
    if not text or not marker:
        return False
    return any(pat.search(text) for pat in _build_inline_patterns(marker))


def _parse_footnote_entries(
    fn_blocks: list[TextBlock],
    *,
    allow_bare_number: bool,
    is_albanian: bool = False,
) -> list[tuple[str, str]]:
    """Split one or more footnote blocks into ``(marker, body_text)`` tuples."""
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
                marker = _extract_marker_from_match(m)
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
        body = _unwrap_plain_text("\n".join(lines), is_albanian=is_albanian)
        if body:
            result.append((marker, body))
    return result


def _link_inline_marker_in_page(
    page_blocks: list[TextBlock],
    orig_marker: str,
    global_id: str,
    *,
    claimed_canonical_ids: set[str] | None = None,
) -> bool:
    """Replace the matching inline footnote marker on a page with canonical ``[^global_id]``."""
    if not orig_marker:
        return False

    canonical = f"[^{global_id}]"
    patterns = _build_inline_patterns(orig_marker)
    claimed = claimed_canonical_ids if claimed_canonical_ids is not None else set()

    for pat in patterns:
        for blk in page_blocks:
            if blk.kind in {"code", "hr"} or not blk.text:
                continue

            # Avoid re-matching a canonical `[^id]` already assigned to a prior footnote on this page.
            if (
                orig_marker in claimed
                and pat.pattern == rf"\[\^?{re.escape(orig_marker)}\]"
            ):
                # Only match `[1]` (without caret) when `[^1]` was already claimed.
                non_caret_pat = re.compile(rf"\[{re.escape(orig_marker)}\]")
                new_text, count = non_caret_pat.subn(canonical, blk.text, count=1)
            else:
                new_text, count = pat.subn(canonical, blk.text, count=1)

            if count > 0:
                blk.text = normalize_text(new_text)
                claimed.add(global_id)
                return True
    return False


def _split_embedded_footnotes_from_block(
    blk: TextBlock,
    preceding_page_text: str,
    *,
    is_bottom_block: bool = True,
) -> tuple[str, str, bool] | None:
    """Split footnotes embedded at the bottom of a single paragraph/OCR block.

    Handles both:
    - Case A: An explicit text horizontal rule (`____`, `----`, `———`) inside the block
      followed by footnote lines.
    - Case B: Trailing lines starting with strong footnote markers (`¹)`, `²)`, `¹ `,
      `[1]`, `[^1]`, `†`, `‡`, `§`) OR ambiguous markers (`1)`, `1.`, `*`) confirmed
      by a matching inline marker in the preceding body text on the page.

    Returns ``(body_text, footnote_text, had_rule)`` or ``None`` if no embedded footnotes found.
    """
    if blk.kind != "paragraph":
        return None

    cleaned = _clean_spaces(blk.text)
    if "\n" not in cleaned:
        return None

    lines = cleaned.splitlines()
    non_empty_indices = [i for i, ln in enumerate(lines) if ln.strip()]
    if len(non_empty_indices) < 2:
        return None

    # Case A: Explicit horizontal rule line separating body prose from bottom footnotes.
    for i in reversed(non_empty_indices[:-1]):
        if _FOOTNOTE_RULE_TEXT_RE.match(lines[i].strip()):
            before_lines = [ln for ln in lines[:i] if ln.strip()]
            after_lines = [ln for ln in lines[i + 1 :] if ln.strip()]
            if before_lines and after_lines:
                first_after = after_lines[0].strip()
                if (
                    _FOOTNOTE_LINE_START_RE.match(first_after)
                    or _FOOTNOTE_BARE_NUM_RE.match(first_after)
                    or (is_bottom_block and len("\n".join(after_lines)) <= 600)
                ):
                    body_text = "\n".join(lines[:i]).strip()
                    fn_text = "\n".join(lines[i + 1 :]).strip()
                    return body_text, fn_text, True

    # Case B: Trailing footnote lines starting at some line index > first non-empty line.
    first_body_idx = non_empty_indices[0]
    split_idx: int | None = None

    for idx in non_empty_indices[1:]:
        line = lines[idx].strip()
        m_strong = _STRONG_FOOTNOTE_START_RE.match(line)
        if m_strong:
            split_idx = idx
            break

        m_any = _FOOTNOTE_LINE_START_RE.match(line)
        if m_any:
            marker = _extract_marker_from_match(m_any)
            context_before = preceding_page_text + "\n" + "\n".join(lines[:idx])
            if _has_inline_marker_in_text(context_before, marker):
                split_idx = idx
                break

    if split_idx is None or split_idx <= first_body_idx:
        return None

    body_part = "\n".join(lines[:split_idx]).strip()
    fn_part = "\n".join(lines[split_idx:]).strip()
    if not body_part or not fn_part:
        return None

    # Sanity check: if blank lines occur inside the footnote tail, each new paragraph
    # after a blank line should still begin with a footnote marker so we never swallow body text.
    fn_raw_lines = lines[split_idx:]
    saw_blank = False
    for raw_ln in fn_raw_lines[1:]:
        stripped = raw_ln.strip()
        if not stripped:
            saw_blank = True
            continue
        if saw_blank:
            if not _FOOTNOTE_LINE_START_RE.match(stripped):
                return None
            saw_blank = False

    return body_part, fn_part, False


def extract_and_link_footnotes(
    blocks: list[TextBlock],
    page_separator_ys: dict[int, list[float]] | None = None,
    starting_id: int = 1,
    *,
    is_albanian: bool | None = None,
) -> tuple[list[TextBlock], list[Footnote]]:
    """Detect bottom-of-page & embedded OCR footnotes, isolate them, and link inline markers.

    Returns ``(surviving_blocks, extracted_footnotes)``.
    """
    if not blocks:
        return blocks, []

    sep_map = page_separator_ys or {}
    body_median = _estimate_surviving_body_median(blocks)

    if is_albanian is None:
        sample = "\n".join(b.text for b in blocks[:80] if b.kind not in {"code", "hr"} and b.text)
        doc_is_albanian = is_albanian_text(sample)
    else:
        doc_is_albanian = is_albanian

    # Work on shallow copies so inline mutations never alias caller objects unexpectedly.
    working: list[TextBlock] = [replace(b) for b in blocks]

    # Group block indices by page while preserving document order; group `page=None` together.
    page_order: list[int | None] = []
    page_indices: dict[int | None, list[int]] = defaultdict(list)
    for idx, blk in enumerate(working):
        if blk.page not in page_indices:
            page_order.append(blk.page)
        page_indices[blk.page].append(idx)

    # Sort numeric pages in ascending order, keeping None group at the end if present.
    sorted_pages: list[int | None] = sorted(p for p in page_order if p is not None)
    if None in page_indices:
        sorted_pages.append(None)

    footnote_block_indices: set[int] = set()
    extracted: list[Footnote] = []
    next_fn_id = starting_id
    last_fn_end_page: int | None = None

    for page_num in sorted_pages:
        idxs = page_indices[page_num]
        sep_ys = sep_map.get(page_num, []) if page_num is not None else []
        sep_y = max(sep_ys) if sep_ys else None

        # Multi-page footnote continuation check: did Page N-1 end with an incomplete footnote?
        prev_fn_open = bool(
            extracted
            and page_num is not None
            and last_fn_end_page is not None
            and page_num == last_fn_end_page + 1
            and not _ends_with_terminal_punct(extracted[-1].text)
        )

        # Precompute preceding text lookup for inline confirmation on bbox-less pages.
        page_fn_blocks_rev: list[TextBlock] = []
        found_fn_below = False
        had_embedded_rule = False

        for pos in range(len(idxs) - 1, -1, -1):
            idx = idxs[pos]
            blk = working[idx]
            if blk.kind in _PROTECTED_KINDS:
                if found_fn_below:
                    break
                continue

            txt = _clean_spaces(blk.text).strip()
            if not txt:
                continue

            # Text-only horizontal rule line (`_______`) immediately above footnotes.
            if _FOOTNOTE_RULE_TEXT_RE.match(txt):
                if found_fn_below:
                    footnote_block_indices.add(idx)
                    had_embedded_rule = True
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
            m_lead = _FOOTNOTE_LINE_START_RE.match(first_line)
            m_strong = _STRONG_FOOTNOTE_START_RE.match(first_line)
            has_lead_marker = bool(m_lead)
            has_strong_marker = bool(m_strong)
            has_bare_marker = bool(_FOOTNOTE_BARE_NUM_RE.match(first_line))
            starts_continuation = bool(
                first_line
                and not has_lead_marker
                and not has_bare_marker
                and (first_line[0].islower() or first_line[0] in ",;:—–-")
            )

            is_footnote = False
            if below_sep:
                is_footnote = True
            elif in_lower_band and smaller_font and (
                has_lead_marker
                or has_bare_marker
                or found_fn_below
                or (prev_fn_open and not has_lead_marker and (starts_continuation or pos == len(idxs) - 1))
            ):
                is_footnote = True
            elif in_lower_half and smaller_font and (
                has_lead_marker
                or found_fn_below
                or (prev_fn_open and starts_continuation)
            ):
                is_footnote = True
            elif in_lower_band and has_lead_marker and len(txt) <= 500:
                is_footnote = True
            elif not has_bbox and len(txt) <= 600 and (pos == len(idxs) - 1 or found_fn_below):
                if has_strong_marker:
                    is_footnote = True
                elif m_lead:
                    marker = _extract_marker_from_match(m_lead)
                    preceding_txt = "\n".join(
                        working[idxs[k]].text for k in range(pos) if idxs[k] not in footnote_block_indices
                    )
                    if found_fn_below or _has_inline_marker_in_text(preceding_txt, marker):
                        is_footnote = True

            if is_footnote:
                page_fn_blocks_rev.append(blk)
                footnote_block_indices.add(idx)
                found_fn_below = True
                continue

            # Not a pure footnote block: check if footnotes are embedded at the bottom of this block
            # (e.g., an OCR page merged body prose + optional rule + `¹) ...` / `²) ...` into one block).
            preceding_txt = "\n".join(
                working[idxs[k]].text for k in range(pos) if idxs[k] not in footnote_block_indices
            )
            split_result = _split_embedded_footnotes_from_block(
                blk,
                preceding_txt,
                is_bottom_block=(pos == len(idxs) - 1 or found_fn_below),
            )
            if split_result is not None:
                body_part, fn_part, rule_found = split_result
                working[idx] = replace(blk, text=normalize_text(body_part))
                page_fn_blocks_rev.append(replace(blk, text=normalize_text(fn_part)))
                if rule_found:
                    had_embedded_rule = True
                found_fn_below = True
                break

            if found_fn_below:
                # Reached main body text above the footnote area.
                break

        if not page_fn_blocks_rev:
            continue

        page_fn_blocks_rev.reverse()
        fn_blocks = page_fn_blocks_rev
        allow_bare = bool(
            sep_y is not None
            or had_embedded_rule
            or any(
                b.font_size is not None and body_median > 0 and b.font_size <= body_median * 0.90
                for b in fn_blocks
            )
        )
        parsed_entries = _parse_footnote_entries(
            fn_blocks,
            allow_bare_number=allow_bare,
            is_albanian=doc_is_albanian,
        )

        # Surviving body blocks on this same page for inline reference linking.
        page_body_blocks = [
            working[i] for i in idxs if i not in footnote_block_indices
        ]
        claimed_ids: set[str] = set()

        for entry_idx, (orig_marker, fn_body) in enumerate(parsed_entries):
            # Multi-page footnote continuation stitching: append unmarked continuation
            # directly onto the previous incomplete footnote instead of creating an orphan.
            if entry_idx == 0 and not orig_marker and prev_fn_open and extracted:
                extracted[-1] = replace(
                    extracted[-1],
                    text=_stitch_footnote_continuation(
                        extracted[-1].text,
                        fn_body,
                        is_albanian=doc_is_albanian,
                    ),
                )
                last_fn_end_page = page_num
                continue

            fid = str(next_fn_id)
            next_fn_id += 1
            marker_label = orig_marker or fid
            _link_inline_marker_in_page(
                page_body_blocks,
                orig_marker,
                fid,
                claimed_canonical_ids=claimed_ids,
            )
            extracted.append(
                Footnote(
                    id=fid,
                    marker=marker_label,
                    text=fn_body,
                    page=page_num,
                )
            )
            last_fn_end_page = page_num

    surviving = [blk for idx, blk in enumerate(working) if idx not in footnote_block_indices]
    return surviving, extracted


__all__ = [
    "_estimate_surviving_body_median",
    "_link_inline_marker_in_page",
    "_parse_footnote_entries",
    "_unwrap_plain_text",
    "extract_and_link_footnotes",
]
