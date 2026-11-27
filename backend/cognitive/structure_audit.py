"""3-Filter Structural Sequence Auditor for TextuAI v2.0.0.

Scans existing `heading` blocks for Roman (`I, II, III, IV, V...`, `KREU I`,
`KAPITULLI I`, `PJESA I`, `CHAPTER I`, `PART I`) and Arabic (`1., 2., 3., ...`)
sequences. When a sequence starts late (e.g. first detected heading is `V. Përfundimi`
on page 8) or has interior gaps (e.g. `2 -> 4`), re-scans preceding/intervening pages
and promotes missing headings ONLY when they pass ALL 3 deterministic filters:
1. Geometrically isolated single line (`"\\n" not in txt`, `len(txt) <= 90`, not prose).
2. Strictly monotonic page & block order (`page(I) < page(II) < ...` or same-page monotonic index).
3. No trailing sentence-continuation punctuation (never ends with `,` or `;`).

Genuinely absent sequence members are logged in `ir.ai_audit.advisory_notes`.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any

from backend.cognitive.ollama_client import OllamaClient
from backend.ir import DocumentIR, TextBlock, normalize_text

# Canonical Roman numerals 1..40.
_INT_TO_ROMAN: dict[int, str] = {
    1: "I",
    2: "II",
    3: "III",
    4: "IV",
    5: "V",
    6: "VI",
    7: "VII",
    8: "VIII",
    9: "IX",
    10: "X",
    11: "XI",
    12: "XII",
    13: "XIII",
    14: "XIV",
    15: "XV",
    16: "XVI",
    17: "XVII",
    18: "XVIII",
    19: "XIX",
    20: "XX",
    21: "XXI",
    22: "XXII",
    23: "XXIII",
    24: "XXIV",
    25: "XXV",
    26: "XXVI",
    27: "XXVII",
    28: "XXVIII",
    29: "XXIX",
    30: "XXX",
    31: "XXXI",
    32: "XXXII",
    33: "XXXIII",
    34: "XXXIV",
    35: "XXXV",
    36: "XXXVI",
    37: "XXXVII",
    38: "XXXVIII",
    39: "XXXIX",
    40: "XL",
}
_ROMAN_TO_INT: dict[str, int] = {rom: val for val, rom in _INT_TO_ROMAN.items()}

_ROMAN_CORE = r"(?:XL|X{0,3}(?:IX|IV|V?I{0,3}))"

_PREFIX_ROMAN_RE = re.compile(
    rf"^(?P<prefix>KREU|KAPITULLI|PJESA|CHAPTER|PART|SECTION|SEKSIONI)\s+"
    rf"(?P<num>{_ROMAN_CORE})(?:(?:\s*[:.\-–—]\s*|\s+)(?P<rest>.*))?$",
    re.IGNORECASE,
)
_PREFIX_ARABIC_RE = re.compile(
    r"^(?P<prefix>KREU|KAPITULLI|PJESA|CHAPTER|PART|SECTION|SEKSIONI)\s+"
    r"(?P<num>\d{1,2})(?:(?:\s*[:.\-–—]\s*|\s+)(?P<rest>.*))?$",
    re.IGNORECASE,
)
# Standalone or titled Roman heading: `I. Hyrja`, `V. Përfundimi`, `III: Analiza`, `IV — Kthesa`, or bare `IV`.
_ROMAN_HEADING_RE = re.compile(
    rf"^(?P<num>{_ROMAN_CORE})(?:(?P<sep>[.:—–\-])\s*(?P<rest>\S.*)?|\s+(?P<bare_rest>[A-ZËÇÀ-ÖØ-Þ]\S.*))?$"
)
# OCR tolerance for Roman `I.` misread as `l.` or `1.`.
_OCR_ROMAN_ONE_RE = re.compile(
    r"^(?:[l1I])[.:—–\-]\s*(?P<rest>[A-ZËÇÀ-ÖØ-Þ]\S.*)?$"
)
_ARABIC_HEADING_RE = re.compile(
    r"^(?P<num>\d{1,2})(?P<sep>[.)])\s+(?P<rest>\S.*)$"
)
_MULTI_SENTENCE_RE = re.compile(r"[.!?]\s+[A-ZËÇÀ-ÖØ-Þa-zëç]")

MAX_HEADING_LINE_LEN = 90
MAX_LATE_START_NUM = 25
MAX_INTERIOR_GAP = 15


@dataclass(frozen=True)
class _HeadingAnchor:
    family: tuple[str, str]
    number: int
    block_idx: int
    page: int | None
    level: int
    text: str


def _parse_roman(raw: str) -> int | None:
    key = raw.strip().upper()
    if not key:
        return None
    return _ROMAN_TO_INT.get(key)


def _format_numeral(family: tuple[str, str], number: int) -> str:
    kind, prefix = family
    if kind == "roman_prefix":
        return f"{prefix} {_INT_TO_ROMAN.get(number, str(number))}"
    if kind == "roman":
        return _INT_TO_ROMAN.get(number, str(number))
    if kind == "arabic_prefix":
        return f"{prefix} {number}"
    return f"{number}."


def _parse_heading_sequence(text: str) -> tuple[tuple[str, str], int, str] | None:
    """Parse a heading string into `(family_key, number, remainder_title)` or `None`."""
    txt = normalize_text(text).strip()
    if not txt or "\n" in txt:
        return None

    m_pr = _PREFIX_ROMAN_RE.match(txt)
    if m_pr:
        num = _parse_roman(m_pr.group("num"))
        if num is not None:
            prefix = m_pr.group("prefix").upper()
            return (("roman_prefix", prefix), num, (m_pr.group("rest") or "").strip())

    m_pa = _PREFIX_ARABIC_RE.match(txt)
    if m_pa:
        num = int(m_pa.group("num"))
        if 1 <= num <= 99:
            prefix = m_pa.group("prefix").upper()
            return (("arabic_prefix", prefix), num, (m_pa.group("rest") or "").strip())

    m_rom = _ROMAN_HEADING_RE.match(txt)
    if m_rom and m_rom.group("num"):
        raw_num = m_rom.group("num")
        # Require uppercase Roman numeral (avoids lowercase `i`, `v`, `x` words).
        if raw_num == raw_num.upper():
            num = _parse_roman(raw_num)
            if num is not None:
                sep = m_rom.group("sep") or ""
                rest = (m_rom.group("rest") or m_rom.group("bare_rest") or "").strip()
                # Avoid English pronoun "I Something" unless separated by `.`, `:`, `—`, `-` or bare `I`.
                if raw_num == "I" and not sep and rest:
                    return None
                return (("roman", ""), num, rest)

    m_ar = _ARABIC_HEADING_RE.match(txt)
    if m_ar:
        num = int(m_ar.group("num"))
        if 1 <= num <= 99:
            return (("arabic", ""), num, (m_ar.group("rest") or "").strip())

    return None


def _passes_filter_1_and_3(blk: TextBlock, rest_title: str) -> bool:
    """Filter 1 (isolated single line, <= 90 chars, not prose) + Filter 3 (no `,`/`;`)."""
    txt = normalize_text(blk.text).strip()
    if not txt:
        return False
    # Filter 1: Geometrically isolated single line.
    if "\n" in txt:
        return False
    if len(txt) > MAX_HEADING_LINE_LEN:
        return False
    # Reject multi-sentence prose inside the title body.
    if rest_title and _MULTI_SENTENCE_RE.search(rest_title):
        return False
    # Filter 3: No trailing sentence-continuation punctuation (`,` or `;`).
    if txt.rstrip().endswith((",", ";")):
        return False
    return True


def _is_adjacent_to_ordered_list(blocks: list[TextBlock], cand_idx: int) -> bool:
    """Guard against mistaking `1. First item` of an ordered list for OCR-corrupted Roman `I.`."""
    cand = blocks[cand_idx]
    if cand.kind == "ordered_list_item":
        return True
    if cand_idx + 1 < len(blocks):
        nxt = blocks[cand_idx + 1]
        if nxt.page == cand.page:
            nxt_txt = normalize_text(nxt.text).strip()
            if nxt.kind == "ordered_list_item" or re.match(r"^2[.)]\s+", nxt_txt):
                return True
    return False


def _matches_target_numeral(
    blocks: list[TextBlock],
    cand_idx: int,
    family: tuple[str, str],
    target_num: int,
    *,
    allow_ocr_one_fallback: bool = False,
) -> bool:
    """Check if `blocks[cand_idx]` matches `family` + `target_num` and passes Filters 1 & 3."""
    blk = blocks[cand_idx]
    if blk.kind in {"heading", "code", "hr", "table", "figure_ref", "list_item"}:
        return False
    if family[0] in {"roman", "roman_prefix"} and blk.kind == "ordered_list_item":
        return False

    txt = normalize_text(blk.text).strip()
    if not txt:
        return False

    parsed = _parse_heading_sequence(txt)
    if parsed is not None:
        cand_fam, cand_num, rest = parsed
        if cand_fam == family and cand_num == target_num:
            return _passes_filter_1_and_3(blk, rest)

    # OCR fallback for Roman `I.` misread as `l.` or `1.` (only when explicitly enabled).
    if allow_ocr_one_fallback and family == ("roman", "") and target_num == 1:
        if not _is_adjacent_to_ordered_list(blocks, cand_idx):
            m_one = _OCR_ROMAN_ONE_RE.match(txt)
            if m_one:
                rest = (m_one.group("rest") or "").strip()
                return _passes_filter_1_and_3(blk, rest)

    return False


def _select_monotonic_candidates(
    blocks: list[TextBlock],
    missing_nums: list[int],
    family: tuple[str, str],
    lo_idx: int,
    hi_idx: int,
    lo_page: int | None,
    hi_page: int | None,
) -> dict[int, int]:
    """Select the highest-coverage strictly monotonic sequence of candidate block indices.

    Enforces Filter 2: strictly increasing block index and monotonic page order
    (`page(m_a) < page(m_b)` preferred, or same-page strictly increasing block index).
    """
    cand_map: dict[int, list[int]] = {}
    for num in missing_nums:
        exact: list[int] = []
        for idx in range(lo_idx + 1, hi_idx):
            p = blocks[idx].page
            if lo_page is not None and p is not None and p < lo_page:
                continue
            if hi_page is not None and p is not None and p > hi_page:
                continue
            if _matches_target_numeral(blocks, idx, family, num, allow_ocr_one_fallback=False):
                exact.append(idx)
        if not exact and family == ("roman", "") and num == 1:
            for idx in range(lo_idx + 1, hi_idx):
                p = blocks[idx].page
                if lo_page is not None and p is not None and p < lo_page:
                    continue
                if hi_page is not None and p is not None and p > hi_page:
                    continue
                if _matches_target_numeral(blocks, idx, family, num, allow_ocr_one_fallback=True):
                    exact.append(idx)
        cand_map[num] = exact

    # Backtracking search over the small missing sequence (<= 25) to maximize recovered count
    # and prefer strictly increasing page numbers across headings.
    best_solution: dict[int, int] = {}
    best_score: tuple[int, int] = (-1, -1)

    def _dfs(pos: int, prev_idx: int, prev_page: int | None, strict_page_steps: int, chosen: dict[int, int]) -> None:
        nonlocal best_solution, best_score
        remaining = len(missing_nums) - pos
        if len(chosen) + remaining < best_score[0]:
            return
        if pos == len(missing_nums):
            score = (len(chosen), strict_page_steps)
            if score > best_score:
                best_score = score
                best_solution = dict(chosen)
            return

        num = missing_nums[pos]
        found_any = False
        for idx in cand_map.get(num, []):
            if idx <= prev_idx:
                continue
            p = blocks[idx].page
            if prev_page is not None and p is not None and p < prev_page:
                continue
            # Ensure compatibility with upper anchor page (prefer strictly before hi_page if possible, allow <= hi_page).
            if hi_page is not None and p is not None and p > hi_page:
                continue
            step_bonus = 1 if (prev_page is not None and p is not None and p > prev_page) else 0
            chosen[num] = idx
            found_any = True
            _dfs(pos + 1, idx, p if p is not None else prev_page, strict_page_steps + step_bonus, chosen)
            del chosen[num]

        # Also allow skipping this numeral if genuinely absent so later numerals can still match.
        if not found_any or len(chosen) + remaining - 1 >= best_score[0]:
            _dfs(pos + 1, prev_idx, prev_page, strict_page_steps, chosen)

    _dfs(0, lo_idx, lo_page, 0, {})
    return best_solution


def audit_heading_sequence(
    ir: DocumentIR,
    ollama_client: OllamaClient | None = None,
    use_ollama: bool = True,
) -> list[dict[str, Any]]:
    """Run the 3-Filter Structural Sequence Auditor across `ir.blocks`.

    Promotes recovered subtle headings (`I–IV` before `V`, interior gaps `2 -> 4`, etc.)
    to `kind="heading"` matching the sequence's heading level, logs them to
    `ir.ai_audit.recovered_headings`, and records genuinely absent numerals in
    `ir.ai_audit.advisory_notes`.
    """
    _ = (ollama_client, use_ollama)  # Deterministic 3-Filter auditor needs zero LLM hallucination risk.

    if not ir.blocks:
        return []

    family_anchors: dict[tuple[str, str], list[_HeadingAnchor]] = defaultdict(list)
    for idx, blk in enumerate(ir.blocks):
        if blk.kind != "heading":
            continue
        parsed = _parse_heading_sequence(blk.text)
        if parsed is None:
            continue
        fam, num, _ = parsed
        family_anchors[fam].append(
            _HeadingAnchor(
                family=fam,
                number=num,
                block_idx=idx,
                page=blk.page,
                level=max(1, blk.level or 1),
                text=blk.text.strip(),
            )
        )

    recovered: list[dict[str, Any]] = []
    promoted_indices: set[int] = set()

    for fam, raw_anchors in family_anchors.items():
        # Keep monotonically increasing anchor chain in document order.
        anchors: list[_HeadingAnchor] = []
        seen_nums: set[int] = set()
        for anc in sorted(raw_anchors, key=lambda a: a.block_idx):
            if anc.number in seen_nums:
                continue
            if anchors and anc.number <= anchors[-1].number:
                continue
            seen_nums.add(anc.number)
            anchors.append(anc)

        if not anchors:
            continue

        family_label = f"{fam[0]}:{fam[1]}" if fam[1] else fam[0]

        # Build list of `(missing_nums, lo_idx, hi_idx, lo_page, hi_page, target_level, context_desc)` windows.
        windows: list[tuple[list[int], int, int, int | None, int | None, int, str]] = []

        # 1. Late start (e.g. first detected heading is `V. Përfundimi` -> search for `I..IV`).
        first = anchors[0]
        if 1 < first.number <= MAX_LATE_START_NUM:
            missing_prefix = list(range(1, first.number))
            windows.append(
                (
                    missing_prefix,
                    -1,
                    first.block_idx,
                    None,
                    first.page,
                    first.level,
                    f"before '{first.text}'",
                )
            )

        # 2. Interior gaps (e.g. `2 -> 4` -> search for `3`).
        for prev_anc, next_anc in zip(anchors, anchors[1:]):
            gap = next_anc.number - prev_anc.number
            if 1 < gap <= MAX_INTERIOR_GAP:
                missing_mid = list(range(prev_anc.number + 1, next_anc.number))
                windows.append(
                    (
                        missing_mid,
                        prev_anc.block_idx,
                        next_anc.block_idx,
                        prev_anc.page,
                        next_anc.page,
                        prev_anc.level,
                        f"between '{prev_anc.text}' and '{next_anc.text}'",
                    )
                )

        for missing_nums, lo_idx, hi_idx, lo_page, hi_page, target_level, ctx_desc in windows:
            chosen = _select_monotonic_candidates(
                ir.blocks,
                missing_nums,
                fam,
                lo_idx,
                hi_idx,
                lo_page,
                hi_page,
            )

            for num in missing_nums:
                cand_idx = chosen.get(num)
                if cand_idx is not None and cand_idx not in promoted_indices:
                    blk = ir.blocks[cand_idx]
                    ir.blocks[cand_idx] = replace(blk, kind="heading", level=target_level)
                    promoted_indices.add(cand_idx)
                    rec_entry = {
                        "text": ir.blocks[cand_idx].text.strip(),
                        "page": ir.blocks[cand_idx].page,
                        "level": target_level,
                        "sequence": family_label,
                        "number": num,
                        "block_index": cand_idx,
                    }
                    recovered.append(rec_entry)
                    ir.ai_audit.recovered_headings.append(rec_entry)
                elif cand_idx is None:
                    num_label = _format_numeral(fam, num)
                    note = (
                        f"Heading sequence gap: expected '{num_label}' {ctx_desc}, "
                        "not found in source document."
                    )
                    if note not in ir.ai_audit.advisory_notes:
                        ir.ai_audit.advisory_notes.append(note)

    return recovered


__all__ = [
    "audit_heading_sequence",
]
