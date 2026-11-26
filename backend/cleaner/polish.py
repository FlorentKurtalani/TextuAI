"""Pass 2: Deterministic typographic polish & conservative bilingual OCR repair.

Cleans stray OCR whitespace before punctuation, removes invisible soft-hyphen
and zero-width artifacts, normalizes dash/quote spacing, and optionally runs
conservative bilingual paragraph continuity repair while enforcing a strict
Albanian diacritic preservation invariant (ë, ç, Ë, Ç are never stripped).

Note: Local MLX VLM models such as GLM-OCR are Vision-Language OCR models,
not text-only chat LLMs. Pass 2 therefore never sends text-only prompts to a
VLM that could hallucinate or corrupt Albanian diacritics.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

from backend.ir import DocumentIR, TextBlock, normalize_text

_ALBANIAN_DIACRITICS: tuple[str, str, str, str] = ("ë", "ç", "Ë", "Ç")

_VERBATIM_KINDS: frozenset[str] = frozenset({"code", "hr"})

_LIGATURE_MAP: dict[str, str] = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}

_ZERO_WIDTH_RE = re.compile(r"[\u00ad\u200b\u200c\u200d\u2060\ufeff]")
_SPECIAL_SPACES_RE = re.compile(r"[\u00a0\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f]")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([,;:!?])")
# Avoid collapsing intentionally spaced ellipses (`. . .`) while fixing stray `word .`.
_SPACE_BEFORE_PERIOD_RE = re.compile(r"(?<!\.)[ \t]+\.(?!\s*\.)")
_SPACE_AFTER_OPEN_PAREN_RE = re.compile(r"([(\[])[ \t]+")
_SPACE_BEFORE_CLOSE_PAREN_RE = re.compile(r"[ \t]+([)\]])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_ASCII_EMDASH_RE = re.compile(r"[ \t]+---?[ \t]+")
_EMDASH_SPACING_RE = re.compile(r"[ \t]*—[ \t]*")

# Extra conservative quote/OCR patterns used in enhanced Pass 2 polish.
_OPEN_SMART_QUOTE_SPACE_RE = re.compile(r"([“«„])[ \t]+")
_CLOSE_SMART_QUOTE_SPACE_RE = re.compile(r"[ \t]+([”»])")
_OCR_DOUBLE_COMMA_RE = re.compile(r"(^|[\s(]),,(?=[A-Za-zÀ-ÖØ-öø-ÿËëÇç])")
_OCR_TERMINAL_PUNCT: frozenset[str] = frozenset({".", "!", "?", ":", "»", '"', "”", "…"})
_LOWER_START_RE = re.compile(r"^[a-zà-öø-ÿëç]")
_LETTER = r"A-Za-zÀ-ÖØ-öø-ÿËëÇç"
_LOWER = r"a-zà-öø-ÿëç"
_STRAY_LINE_HYPHEN_RE = re.compile(rf"([{_LETTER}]{{2,}})-[ \t]*\n[ \t]*([{_LOWER}]{{2,}})")


def count_albanian_diacritics(text: str) -> tuple[int, int, int, int]:
    """Return exact counts of ``(ë, ç, Ë, Ç)`` in NFC-normalized text."""
    nfc = normalize_text(text)
    return (
        nfc.count("ë"),
        nfc.count("ç"),
        nfc.count("Ë"),
        nfc.count("Ç"),
    )


def diacritics_preserved(before: str, after: str) -> bool:
    """Return True iff no Albanian diacritic (ë, ç, Ë, Ç) was reduced."""
    before_counts = count_albanian_diacritics(before)
    after_counts = count_albanian_diacritics(after)
    return all(a >= b for b, a in zip(before_counts, after_counts, strict=True))


def apply_with_diacritic_guard(
    original: str,
    transform: Callable[[str], str],
) -> str:
    """Apply ``transform`` to ``original``; roll back if any Albanian diacritic is lost."""
    base = normalize_text(original)
    candidate = normalize_text(transform(base))
    if not diacritics_preserved(base, candidate):
        return base
    return candidate


def _polish_line_deterministic(line: str) -> str:
    """Apply deterministic spacing, invisible-char, and punctuation cleanup to one line."""
    s = _SPECIAL_SPACES_RE.sub(" ", line)
    s = _ZERO_WIDTH_RE.sub("", s)
    for lig, replacement in _LIGATURE_MAP.items():
        if lig in s:
            s = s.replace(lig, replacement)

    s = _ASCII_EMDASH_RE.sub(" — ", s)
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    s = _SPACE_BEFORE_PERIOD_RE.sub(".", s)
    s = _SPACE_AFTER_OPEN_PAREN_RE.sub(r"\1", s)
    s = _SPACE_BEFORE_CLOSE_PAREN_RE.sub(r"\1", s)
    s = _MULTI_SPACE_RE.sub(" ", s)
    return s.strip()


def _polish_text_deterministic(text: str) -> str:
    """Clean a non-verbatim text block line by line."""
    nfc = normalize_text(text)
    if not nfc:
        return ""
    lines = [_polish_line_deterministic(line) for line in nfc.split("\n")]
    return normalize_text("\n".join(lines).strip())


def _polish_text_enhanced(text: str) -> str:
    """Enhanced deterministic bilingual OCR/typography polish (strictly diacritic-safe)."""
    s = _polish_text_deterministic(text)
    if not s:
        return ""
    # Repair any remaining cross-line hyphen breaks inside prose.
    s = _STRAY_LINE_HYPHEN_RE.sub(r"\1\2", s)
    # Tighten stray spaces inside smart quotes & guillemets.
    s = _OPEN_SMART_QUOTE_SPACE_RE.sub(r"\1", s)
    s = _CLOSE_SMART_QUOTE_SPACE_RE.sub(r"\1", s)
    # Normalize spaced em-dashes cleanly (`word  —  word` -> `word — word`).
    if " — " in s or "—" in s:
        s = re.sub(r"(?<=\S)[ \t]+—[ \t]+(?=\S)", " — ", s)
    # Repair OCR doubled-comma quote artifact (e.g. ``,,Shqipëria`` -> ``„Shqipëria``).
    s = _OCR_DOUBLE_COMMA_RE.sub(r"\1„", s)
    s = _MULTI_SPACE_RE.sub(" ", s)
    return normalize_text(s.strip())


def _repair_ocr_paragraph_continuity(blocks: list[TextBlock]) -> tuple[list[TextBlock], int]:
    """Conservatively stitch OCR-fragmented consecutive paragraph blocks."""
    if len(blocks) < 2:
        return blocks, 0

    repaired_blocks: list[TextBlock] = []
    repairs = 0

    for blk in blocks:
        if (
            repaired_blocks
            and blk.kind == "paragraph"
            and repaired_blocks[-1].kind == "paragraph"
            and (blk.is_ocr or repaired_blocks[-1].is_ocr)
        ):
            prev = repaired_blocks[-1]
            prev_txt = prev.text.rstrip()
            curr_txt = blk.text.lstrip()
            pages_ok = (
                prev.page is None
                or blk.page is None
                or blk.page in (prev.page, prev.page + 1)
            )
            if (
                pages_ok
                and prev_txt
                and curr_txt
                and prev_txt[-1] not in _OCR_TERMINAL_PUNCT
                and _LOWER_START_RE.match(curr_txt)
            ):
                candidate = normalize_text(f"{prev_txt} {curr_txt}")
                combined_original = f"{prev_txt} {curr_txt}"
                if diacritics_preserved(combined_original, candidate):
                    repaired_blocks[-1] = replace(prev, text=candidate)
                    repairs += 1
                    continue
        repaired_blocks.append(blk)

    return repaired_blocks, repairs


def polish_document(ir: DocumentIR, use_mlx: bool = False) -> DocumentIR:
    """Run Pass 2 deterministic cleanup (and optional bilingual OCR polish) on ``ir``.

    Guarantees that Albanian diacritics (``ë``, ``ç``, ``Ë``, ``Ç``) are never
    reduced on any block or across the full document. Sets
    ``ir.clean_stats.mlx_polished = True`` only when ``use_mlx=True`` and all
    diacritic invariants pass.
    """
    ir.snapshot_raw()

    if not ir.blocks:
        if use_mlx:
            ir.clean_stats.mlx_polished = True
        return ir

    doc_before = "\n".join(b.text for b in ir.blocks)
    transform_fn = _polish_text_enhanced if use_mlx else _polish_text_deterministic

    polished_blocks: list[TextBlock] = []
    for blk in ir.blocks:
        if blk.kind in _VERBATIM_KINDS:
            polished_blocks.append(replace(blk))
            continue

        polished_text = apply_with_diacritic_guard(blk.text, transform_fn)
        if not polished_text and blk.text.strip():
            # Never silently erase non-empty content.
            polished_text = normalize_text(blk.text)
        polished_blocks.append(replace(blk, text=polished_text))

    if use_mlx:
        polished_blocks, ocr_repairs = _repair_ocr_paragraph_continuity(polished_blocks)
        ir.clean_stats.paragraphs_repaired += ocr_repairs

    doc_after = "\n".join(b.text for b in polished_blocks)
    if not diacritics_preserved(doc_before, doc_after):
        # Document-level safety rollback if anything ever violated the invariant.
        return ir

    ir.blocks = polished_blocks
    if use_mlx:
        ir.clean_stats.mlx_polished = True

    return ir
