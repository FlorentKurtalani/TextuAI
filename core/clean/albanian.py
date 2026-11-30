"""Core Albanian & universal deterministic text hygiene (`core/clean/albanian.py`).

Handles:
  - Strict UTF-8 NFC normalization.
  - OCR-confused `e` accents (`ě/ĕ/ė/è/é/ê/ẽ/ē/ę -> ë`) and `ğ -> ç` (protecting IPA & loanwords).
  - Unambiguous stripped Albanian word restoration (`eshte -> është`, `cdo -> çdo`, `nje -> një`, ...).
  - BOTH cross-line (`word-\\nnext`) AND inline OCR broken-hyphen repair (`njerë- zit`, `megji - thatë`,
    `tole - rances`) while strictly protecting dialogue dashes (`- Çfarë?`, `,- i them unë.-`).
  - Stray non-Latin logo/ornament stripping in Latin-script books.
"""

from __future__ import annotations

import re

from core.ir import DocumentIR, normalize_text

_OCR_E_TRANS = str.maketrans("èéêẽēėęěĕÈÉÊẼĒĖĘĚĔğĞ", "ëëëëëëëëëËËËËËËËËËçÇ")
_OCR_E_RE = re.compile(r"[èéêẽēėęěĕÈÉÊẼĒĖĘĚĔğĞ]")
_IPA_RE = re.compile(r"(\[[^\]]{1,40}\]|/[^/\n]{1,40}/)")
_WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)

_LOANWORDS = frozenset(
    {
        "café", "résumé", "naïve", "cliché", "attaché", "fiancé", "fiancée", "exposé",
        "protégé", "soin", "entrée", "passé", "touché", "déjà", "vis-à-vis", "crème",
        "être", "raison", "d'être", "über", "für", "schön", "zur", "vorträgen",
    }
)

# Unambiguous stripped Albanian words (case-preserving)
_STRIPPED_SQ_MAP: dict[str, str] = {
    "eshte": "është",
    "cdo": "çdo",
    "nje": "një",
    "shume": "shumë",
    "tjeter": "tjetër",
    "njerez": "njerëz",
    "njerezit": "njerëzit",
    "njerezve": "njerëzve",
    "shqiperi": "Shqipëri",
    "shqiperia": "Shqipëria",
    "shqiperise": "Shqipërisë",
    "ceshtje": "çështje",
    "ceshtja": "çështja",
    "ceshtjen": "çështjen",
}
_STRIPPED_SQ_RE = re.compile(
    r"\b(" + "|".join(_STRIPPED_SQ_MAP.keys()) + r")\b",
    re.IGNORECASE,
)

# Cross-line soft hyphen (`autenti-\ncitetit`)
_CROSS_LINE_HYPHEN_RE = re.compile(r"([A-Za-zëçËÇ]{2,})[-‐\u00ad]\s*\n\s*([a-zëç]{2,})")

# Inline OCR broken hyphen (`njerë- zit`, `va- venë`, `megji - thatë`, `tole - rances`)
# Strictly requires >=2 letters before hyphen (no punctuation like `,-`), and >=2 lowercase letters after!
_INLINE_HYPHEN_RE = re.compile(r"(?<![,\.\?!;:])\b([A-Za-zëçËÇ]{2,})\s?[-‐\u00ad]\s+([a-zëç]{2,})\b")

# Common standalone words that must NOT be glued across a spaced dash (`e - dhin` vs `he - dhin`? wait:
# standalone 2-letter prepositions/conjunctions like `me`, `në`, `të`, `që`, `se`, `si`, `po`, `pa`, `sa`, `ja`, `ka`, `do`
# before ` - ` might be a real em-dash clause separator!)
_STANDALONE_SHORT_WORDS = frozenset(
    {
        "me", "në", "ne", "të", "te", "që", "qe", "se", "si", "po", "pa", "sa", "ja",
        "ka", "do", "ai", "jo", "ku", "në", "unë", "une", "ti", "ju", "na", "ta", "is", "in", "to", "of", "or", "an", "as", "at", "by", "on", "no", "so", "we",
    }
)

# Stray non-Latin script tokens (Devanagari, CJK, Arabic, Hebrew, Thai, Cyrillic) hallucinated on logos
_NON_LATIN_RE = re.compile(
    r"[\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF]{1,}"
)


def dehyphenate_text(text: str) -> tuple[str, int]:
    """Repair cross-line and inline OCR broken hyphens while protecting dialogue dashes."""
    nfc = normalize_text(text)
    fixes = 0

    def _join_cross(m: re.Match[str]) -> str:
        nonlocal fixes
        fixes += 1
        return m.group(1) + m.group(2)

    out = _CROSS_LINE_HYPHEN_RE.sub(_join_cross, nfc)

    def _join_inline(m: re.Match[str]) -> str:
        nonlocal fixes
        left, right = m.group(1), m.group(2)
        full = m.group(0)
        # If there is a space BEFORE the hyphen (`word - next`), only join if left is NOT a standalone short word
        # and right is NOT a standalone short word (prevents merging real spaced en-dash clauses like `nderit - siç`).
        if " -" in full or " ‐" in full:
            if left.lower() in _STANDALONE_SHORT_WORDS or right.lower() in _STANDALONE_SHORT_WORDS:
                return full
            # Also require left to look like a truncated syllable (<= 6 chars or ends in consonant cluster / vowel fragment)
            if len(left) >= 7:
                return full
        else:
            # Tight `word- next` (no space before hyphen, space after): almost always OCR line-wrap artifact!
            if left.lower() in _STANDALONE_SHORT_WORDS and len(left) <= 2:
                return full
        fixes += 1
        return left + right

    out = _INLINE_HYPHEN_RE.sub(_join_inline, out)
    return out, fixes


def fix_albanian_diacritics(text: str, *, is_albanian: bool = True) -> tuple[str, int]:
    """Normalize OCR-confused `ë`/`ç` accents and unambiguous stripped Albanian words."""
    nfc = normalize_text(text)
    if not nfc or not is_albanian:
        return nfc, 0
    fixes = 0

    if _OCR_E_RE.search(nfc):
        parts = _IPA_RE.split(nfc)
        rebuilt: list[str] = []
        for idx, seg in enumerate(parts):
            if idx % 2 == 1:
                rebuilt.append(seg)
                continue

            def _rep_tok(m: re.Match[str]) -> str:
                nonlocal fixes
                tok = m.group(0)
                if tok.lower() in _LOANWORDS or not _OCR_E_RE.search(tok):
                    return tok
                fixes += len(_OCR_E_RE.findall(tok))
                return tok.translate(_OCR_E_TRANS)

            rebuilt.append(_WORD_RE.sub(_rep_tok, seg))
        nfc = "".join(rebuilt)

    def _rep_sq(m: re.Match[str]) -> str:
        nonlocal fixes
        tok = m.group(0)
        repl = _STRIPPED_SQ_MAP.get(tok.lower())
        if not repl:
            return tok
        fixes += 1
        if tok.isupper():
            return repl.upper()
        if tok[0].isupper():
            return repl[0].upper() + repl[1:]
        return repl.lower()

    nfc = _STRIPPED_SQ_RE.sub(_rep_sq, nfc)
    return normalize_text(nfc), fixes


def strip_stray_non_latin(text: str) -> str:
    """Strip stray Devanagari/CJK/Arabic/Cyrillic logo hallucinations from Latin-script text."""
    if not _NON_LATIN_RE.search(text):
        return text
    cleaned = _NON_LATIN_RE.sub("", text)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def apply_albanian_hygiene(doc: DocumentIR, *, albanian_fix: bool = True) -> DocumentIR:
    """Apply Unicode de-hyphenation, stray non-Latin stripping, and Albanian diacritic hygiene."""
    is_sq = doc.metadata.language in ("sq", "bilingual")
    for blk in doc.blocks:
        if blk.kind in ("code", "hr"):
            continue
        txt = strip_stray_non_latin(blk.text)
        txt, h_fix = dehyphenate_text(txt)
        doc.stats.hyphens_rejoined += h_fix
        if albanian_fix and is_sq:
            txt, d_fix = fix_albanian_diacritics(txt, is_albanian=True)
            doc.stats.diacritics_fixed += d_fix
        blk.text = normalize_text(txt).strip()
    doc.blocks = [b for b in doc.blocks if b.text or b.kind == "hr"]

    for fn in doc.footnotes:
        txt = strip_stray_non_latin(fn.text)
        txt, h_fix = dehyphenate_text(txt)
        doc.stats.hyphens_rejoined += h_fix
        if albanian_fix and is_sq:
            txt, d_fix = fix_albanian_diacritics(txt, is_albanian=True)
            doc.stats.diacritics_fixed += d_fix
        fn.text = normalize_text(txt).strip()
    doc.footnotes = [f for f in doc.footnotes if f.text]
    return doc


__all__ = [
    "apply_albanian_hygiene",
    "dehyphenate_text",
    "fix_albanian_diacritics",
    "strip_stray_non_latin",
]
