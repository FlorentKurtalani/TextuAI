"""Pass 2: Deterministic typographic polish & conservative bilingual OCR repair.

Cleans stray OCR whitespace before punctuation, removes invisible soft-hyphen
and zero-width artifacts, normalizes dash/quote spacing, and optionally runs
conservative bilingual paragraph continuity repair & constrained OCR proofreading
while enforcing a strict Albanian diacritic preservation invariant (ë, ç, Ë, Ç
are never stripped).

Note: Local MLX VLM models such as GLM-OCR are Vision-Language OCR models,
not text-only chat LLMs. Pass 2 therefore never sends text-only prompts to a
VLM that could hallucinate or corrupt Albanian diacritics.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

from backend.ir import DocumentIR, Footnote, TextBlock, normalize_text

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
_SPACE_BEFORE_PERIOD_RE = re.compile(r"(?<![.\s])[ \t]+\.(?!\s*\.)")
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

# Protected IPA/phonetic brackets skipped during OCR proofreading.
_IPA_PROTECTED_RE = re.compile(
    r"(\[[^\]\n]+\]|(?<![^\W_])/[^\s/\n](?:[^/\n]{0,60}[^\s/\n])?/(?![^\W_]))"
)

# High-confidence whole-word OCR confusion dictionary (Albanian + English).
# Strictly zero-false-positive patterns: none of the keys are valid words.
_OCR_EXACT_WORD_FIXES: dict[str, str] = {
    # Classic Albanian OCR character confusions
    "afëherë": "atëherë",
    "afeherë": "atëherë",
    "afëhere": "atëherë",
    "afehere": "atëherë",
    "atherë": "atëherë",
    "athere": "atëherë",
    "atëhere": "atëherë",
    "ateherë": "atëherë",
    "filozofikc": "filozofike",
    "historikc": "historike",
    "politikc": "politike",
    "kulturorc": "kulturore",
    "shkencorc": "shkencore",
    "shqiptarc": "shqiptare",
    "gjuhësorc": "gjuhësore",
    "natyrorc": "natyrore",
    "shoqërorc": "shoqërore",
    "ekonomikc": "ekonomike",
    "teorikc": "teorike",
    "praktikc": "praktike",
    "filozotia": "filozofia",
    "fitozofi": "filozofi",
    "fitozofia": "filozofia",
    "vërtef": "vërtet",
    "vërtefë": "vërtetë",
    "vërtcf": "vërtet",
    "objekfif": "objektiv",
    "objekfive": "objektive",
    # Albanian `rn` -> `m` confusions
    "rnund": "mund",
    "rnë": "më",
    "rnes": "mes",
    "rnarrë": "marrë",
    "rnarrëdhënie": "marrëdhënie",
    "rnarrëdhëniet": "marrëdhëniet",
    # Albanian `cl` -> `d` confusions
    "clhe": "dhe",
    "cluke": "duke",
    "cleri": "deri",
    "clrejt": "drejt",
    "clrejtë": "drejtë",
    "clrejtim": "drejtim",
    # English high-confidence OCR confusions
    "tbe": "the",
    "tbis": "this",
    "tbat": "that",
    "witb": "with",
    "frorn": "from",
    "sorne": "some",
    "tirne": "time",
    "corne": "come",
    "sarne": "same",
    "narne": "name",
    "inforrnation": "information",
    "governrnent": "government",
    "developrnent": "development",
    "cornmon": "common",
    "cornplete": "complete",
    "hurnan": "human",
    "rnany": "many",
    "rnore": "more",
    "rnost": "most",
    "rnake": "make",
    "rnust": "must",
    "clifferent": "different",
    "cluring": "during",
    "realify": "reality",
    "philosophicai": "philosophical",
}

# High-confidence inflected-stem OCR confusions (prefix -> clean prefix).
# Covers full Albanian & English inflectional paradigms (e.g. `diatektikë`, `diatektika`,
# `realifet`, `realifeti`, `realifetin`, `docurnent`, `docurnentation`, etc.).
_OCR_STEM_PREFIX_FIXES: tuple[tuple[str, str], ...] = (
    ("diatektik", "dialektik"),
    ("realifet", "realitet"),
    ("aktivifet", "aktivitet"),
    ("autorifet", "autoritet"),
    ("universifet", "universitet"),
    ("kualifet", "kualitet"),
    ("identifet", "identitet"),
    ("personalifet", "personalitet"),
    ("fitozofik", "filozofik"),
    ("shqipërif", "shqipërit"),
    ("rnetod", "metod"),
    ("rnendim", "mendim"),
    ("shkrirn", "shkrim"),
    ("zhvillirn", "zhvillim"),
    ("ndryshirn", "ndryshim"),
    ("kërkirn", "kërkim"),
    ("përpunirn", "përpunim"),
    ("botirn", "botim"),
    ("shënirn", "shënim"),
    ("njohirn", "njohim"),
    ("kuptirn", "kuptim"),
    ("problern", "problem"),
    ("sistern", "sistem"),
    ("clorëshkrim", "dorëshkrim"),
    ("clokument", "dokument"),
    ("clispozit", "dispozit"),
    ("docurnent", "document"),
    ("clocument", "document"),
    ("systern", "system"),
    ("exarnple", "example"),
    ("nurnber", "number"),
)

_PROOFREAD_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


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


def _match_word_case(source: str, replacement: str) -> str:
    """Preserve capitalization style (UPPER, Title, lower) from ``source`` on ``replacement``."""
    if not source or not replacement:
        return replacement
    if source.isupper():
        return replacement.upper()
    if source[0].isupper() and (len(source) == 1 or source[1:].islower()):
        return replacement[0].upper() + replacement[1:]
    return replacement


def _proofread_ocr_text(text: str) -> tuple[str, int]:
    """Fix high-confidence Albanian/English OCR word confusions while preserving case & IPA."""
    nfc = normalize_text(text)
    if not nfc:
        return "", 0

    segments = _IPA_PROTECTED_RE.split(nfc)
    out_segments: list[str] = []
    fixes = 0

    for idx, seg in enumerate(segments):
        if not seg:
            continue
        if idx % 2 == 1:
            out_segments.append(seg)
            continue

        def _replace_token(match: re.Match[str]) -> str:
            nonlocal fixes
            tok = match.group(0)
            low = tok.lower()

            exact = _OCR_EXACT_WORD_FIXES.get(low)
            if exact is not None:
                fixes += 1
                return _match_word_case(tok, exact)

            for bad_prefix, good_prefix in _OCR_STEM_PREFIX_FIXES:
                if low.startswith(bad_prefix):
                    suffix = tok[len(bad_prefix) :]
                    rebuilt = _match_word_case(tok[: len(bad_prefix)], good_prefix) + suffix
                    if tok.isupper():
                        rebuilt = (good_prefix + suffix).upper()
                    fixes += 1
                    return rebuilt

            return tok

        out_segments.append(_PROOFREAD_WORD_RE.sub(_replace_token, seg))

    candidate = normalize_text("".join(out_segments))
    if not diacritics_preserved(nfc, candidate):
        return nfc, 0
    return candidate, fixes


def proofread_ocr_document(ir: DocumentIR, enabled: bool = False) -> DocumentIR:
    """Run an optional, strictly constrained OCR proofreading pass on ``ir``.

    Off by default (`enabled=False` is a strict no-op). When `enabled=True`,
    repairs only high-confidence Albanian/English OCR character confusions
    (e.g., `diatektikë` -> `dialektikë`, `afëherë` -> `atëherë`, `atherë` ->
    `atëherë`, `realifet` -> `realitet`, `filozofikc` -> `filozofike`) across
    non-verbatim blocks and footnotes while preserving capitalization, IPA
    brackets, original wording, and Albanian diacritics (`apply_with_diacritic_guard`).
    Updates `ir.clean_stats.ocr_proofread_fixes`.
    """
    if not enabled:
        return ir

    ir.snapshot_raw()
    total_fixes = 0

    new_blocks: list[TextBlock] = []
    for blk in ir.blocks:
        if blk.kind in _VERBATIM_KINDS or not blk.text:
            new_blocks.append(replace(blk))
            continue

        block_fixes = 0

        def _tx(src: str) -> str:
            nonlocal block_fixes
            fixed, count = _proofread_ocr_text(src)
            block_fixes = count
            return fixed

        guarded = apply_with_diacritic_guard(blk.text, _tx)
        if guarded != normalize_text(blk.text):
            total_fixes += block_fixes
        new_blocks.append(replace(blk, text=guarded))

    new_footnotes: list[Footnote] = []
    for fn in ir.footnotes:
        if not fn.text:
            new_footnotes.append(replace(fn))
            continue

        fn_fixes = 0

        def _tx_fn(src: str) -> str:
            nonlocal fn_fixes
            fixed, count = _proofread_ocr_text(src)
            fn_fixes = count
            return fixed

        guarded = apply_with_diacritic_guard(fn.text, _tx_fn)
        if guarded != normalize_text(fn.text):
            total_fixes += fn_fixes
        new_footnotes.append(replace(fn, text=guarded))

    ir.blocks = new_blocks
    ir.footnotes = new_footnotes
    ir.clean_stats.ocr_proofread_fixes += total_fixes
    return ir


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


__all__ = [
    "apply_with_diacritic_guard",
    "count_albanian_diacritics",
    "diacritics_preserved",
    "polish_document",
    "proofread_ocr_document",
]
