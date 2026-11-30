"""Authoritative Core margin cleaner (`core/clean/margins.py`): running headers, footers & page numbers."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher

from core.ir import Block, DocumentIR

MARGIN_BAND = 0.12

_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^(?:(?:faqe|page|pg|p|f)\.?\s*)?[-–—•|\[\(]*\s*(?:\d{1,4}|[ivxlcdm]{1,6})\s*[-–—•|\]\)]*$",
    re.IGNORECASE,
)
_EXPLICIT_CHAPTER_RE = re.compile(
    r"^(?:KAPITULLI|CHAPTER|PJESA|PART|KREU|PARATHËNIE|PREFACE|PROLOGU?|EPILOGU?)\b",
    re.IGNORECASE,
)


def _norm_key(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", text.casefold()) if ch.isalpha())


def _fuzzy_same(a: str, b: str) -> bool:
    if a == b:
        return True
    lo, hi = sorted((len(a), len(b)))
    return lo >= 6 and lo >= 0.82 * hi and SequenceMatcher(None, a, b).ratio() >= 0.85


def _margin_zone(blk: Block) -> str:
    if blk.bbox is None:
        return ""
    _, y0, _, y1 = blk.bbox
    if y0 <= MARGIN_BAND:
        return "top"
    if y1 >= (1.0 - MARGIN_BAND):
        return "bottom"
    return ""


def strip_margins(doc: DocumentIR) -> DocumentIR:
    """Remove standalone page numbers and repeating running headers/footers in top/bottom 12% bands."""
    if not doc.blocks or doc.metadata.is_screenplay:
        return doc

    pages_present = {b.page for b in doc.blocks if b.page is not None}
    num_pages = max(1, len(pages_present))

    # 1. Collect candidate keys in top and bottom margin bands across pages.
    occ: dict[str, dict[str, set[int]]] = {"top": defaultdict(set), "bottom": defaultdict(set)}
    parity_totals = [0, 0]
    for p in pages_present:
        parity_totals[int(p) % 2] += 1

    for blk in doc.blocks:
        zone = _margin_zone(blk)
        if not zone or blk.page is None:
            continue
        txt = blk.text.strip()
        if not txt or len(txt) > 100 or _EXPLICIT_CHAPTER_RE.match(txt):
            continue
        if _STANDALONE_PAGE_NUM_RE.match(txt):
            continue
        key = _norm_key(txt)
        if len(key) >= 4:
            occ[zone][key].add(int(blk.page))

    repeating: dict[str, set[str]] = {"top": set(), "bottom": set()}
    for zone, key_map in occ.items():
        for key, pages in key_map.items():
            matched = set(pages)
            for other, other_pages in key_map.items():
                if other != key and _fuzzy_same(key, other):
                    matched.update(other_pages)
            min_global = max(2, math.ceil(0.35 * num_pages))
            is_rep = len(matched) >= min_global or any(
                sum(p % 2 == par for p in matched) >= max(2, math.ceil(0.40 * tot))
                for par, tot in enumerate(parity_totals)
                if tot >= 2
            )
            if is_rep:
                repeating[zone].add(key)

    # 2. Filter blocks cleanly.
    kept: list[Block] = []
    for blk in doc.blocks:
        zone = _margin_zone(blk)
        txt = blk.text.strip()
        if zone and txt:
            if _STANDALONE_PAGE_NUM_RE.match(txt):
                doc.stats.page_numbers_removed += 1
                continue
            key = _norm_key(txt)
            if key in repeating[zone]:
                if zone == "top":
                    doc.stats.headers_removed += 1
                else:
                    doc.stats.footers_removed += 1
                continue
        kept.append(blk)

    doc.blocks = kept
    return doc


__all__ = ["MARGIN_BAND", "strip_margins"]
