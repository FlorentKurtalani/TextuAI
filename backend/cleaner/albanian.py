"""Albanian & bilingual KDP-grade typography, diacritic normalization, and OCR deduplication.

Provides:
- `normalize_albanian_diacritics`: converts OCR-confused `e` accents (`è, é, ê, ẽ, ē, ė, ę`
  and uppercase counterparts) to Albanian `ë`/`Ë` while strictly protecting IPA/phonetic
  brackets (`/.../`, `[...]`) and common foreign loanwords.
- `fix_ocr_punctuation_spacing`: repairs stray horizontal spacing around parentheses,
  brackets, guillemets, smart quotes, and punctuation without breaking `. . .` ellipses.
- `deduplicate_ocr_lines` & `deduplicate_adjacent_blocks`: removes accidental consecutive
  duplicate or near-duplicate OCR lines and paragraph blocks while protecting verbatim and
  screenplay blocks.
- `dehyphenate_text`: universal right-margin, left-margin, and inline Unicode OCR
  de-hyphenator with Albanian doubled-consonant deduplication (`ban–\\nnorë` -> `banorë`).
- `clean_albanian_document`: orchestrates deduplication, punctuation spacing, and
  auto-detected Albanian diacritic normalization across blocks and footnotes.
"""

from __future__ import annotations

import re
from dataclasses import replace
from difflib import SequenceMatcher

from backend.ir import DocumentIR, Footnote, TextBlock, normalize_text

# Block kinds never touched by prose/punctuation/diacritic transformations.
_VERBATIM_KINDS: frozenset[str] = frozenset({"code", "hr"})

# Block kinds never deduplicated against adjacent blocks.
_DEDUP_PROTECTED_KINDS: frozenset[str] = frozenset(
    {
        "code",
        "hr",
        "heading",
        "list_item",
        "scene_heading",
        "action",
        "character",
        "parenthetical",
        "dialogue",
        "transition",
    }
)

# OCR-confused `e` accent -> Albanian `ë` / `Ë` and `ğ`/`Ğ` -> `ç`/`Ç` translation table.
_OCR_E_LOWER = "èéêẽēėęěĕ"
_OCR_E_UPPER = "ÈÉÊẼĒĖĘĚĔ"
_OCR_C_LOWER = "ğ"
_OCR_C_UPPER = "Ğ"
_OCR_CONFUSED_CHARS: frozenset[str] = frozenset(
    _OCR_E_LOWER + _OCR_E_UPPER + _OCR_C_LOWER + _OCR_C_UPPER
)
_OCR_E_TRANSLATE = str.maketrans(
    _OCR_E_LOWER + _OCR_E_UPPER + _OCR_C_LOWER + _OCR_C_UPPER,
    "ë" * len(_OCR_E_LOWER)
    + "Ë" * len(_OCR_E_UPPER)
    + "ç" * len(_OCR_C_LOWER)
    + "Ç" * len(_OCR_C_UPPER),
)
_OCR_E_RE = re.compile(f"[{_OCR_E_LOWER}{_OCR_E_UPPER}{_OCR_C_LOWER}{_OCR_C_UPPER}]")

# Common foreign loanwords strictly protected from `e`-accent normalization (case-insensitive).
PROTECTED_LOANWORDS: frozenset[str] = frozenset(
    normalize_text(w).lower()
    for w in (
        "café",
        "cafés",
        "résumé",
        "résumés",
        "cliché",
        "clichés",
        "naïve",
        "attaché",
        "attachés",
        "fiancé",
        "fiancés",
        "fiancée",
        "fiancées",
        "protégé",
        "protégés",
        "exposé",
        "exposés",
        "passé",
        "touché",
        "soirée",
        "soirées",
        "matinée",
        "matinées",
        "entrée",
        "entrées",
        "entré",
        "risqué",
        "sauté",
        "fête",
        "fêtes",
        "tête-à-tête",
        "crème",
        "première",
        "premières",
        "ampère",
        "ampères",
        "élite",
        "élites",
        "déjà",
        "vis-à-vis",
        "voilà",
        "über",
        "née",
        "blasé",
        "appliqué",
        "communiqué",
        "communiqués",
        "détente",
        "élan",
        "éclair",
        "éclairs",
        "éminence",
        "étude",
        "études",
        "flambé",
        "frappé",
        "mêlée",
        "mêlées",
        "négligée",
        "papier-mâché",
        "pâté",
        "pâtés",
        "purée",
        "purées",
        "rosé",
        "séance",
        "séances",
        "soufflé",
        "soufflés",
    )
)

# Protected IPA / phonetic bracket spans: `[...]` and `/.../` (single-line).
_IPA_PROTECTED_RE = re.compile(
    r"(\[[^\]\n]+\]|(?<![^\W_])/[^\s/\n](?:[^/\n]{0,60}[^\s/\n])?/(?![^\W_]))"
)

# Unicode word token (including hyphenated compounds and Latin Extended Additional like ẽ/Ẽ).
_WORD_TOKEN_RE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)

# Stray OCR punctuation spacing patterns (horizontal whitespace only; preserves newlines).
_SPACE_AFTER_OPEN_DELIM_RE = re.compile(r"([(\[«„“])[ \t]+(?=\S)")
_SPACE_BEFORE_CLOSE_DELIM_RE = re.compile(r"(?<!\s)[ \t]+([)\]»”])")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"(?<!\s)[ \t]+([,;:!?])")
# Fix stray `fjalë .` without breaking spaced ellipses `. . .` or `...`.
_SPACE_BEFORE_PERIOD_RE = re.compile(r"(?<![.\s])[ \t]+\.(?!\s*\.)")

# Classic Albanian OCR dropped-ë word (`at–\nherë` -> `atherë` -> `atëherë`).
_ATHERE_RE = re.compile(r"\b(ather[ëe])\b", re.IGNORECASE)

# Unambiguous Albanian stop-words and high-frequency lexical cues (excludes English "me").
_ALBANIAN_STOPWORDS_RE = re.compile(
    r"\b("
    r"dhe|për|në|të|është|nga|një|që|çdo|janë|këtë|cili|cila|cilët|ishte|nuk|"
    r"edhe|sepse|kështu|atëherë|atherë|gjithë|shumë|vetëm|mund|bëhet|duke|"
    r"sipas|midis|ndërsa|banorë|fjalë|gjuhë|gjuhën|shqip|shqipe|shqipëri|shqipërisë|"
    r"shënime|shënim|çështje|vërtet|vërtetë|bërë|filozofinë|filozofia|lindjes|"
    r"tiranë|shkodër|prishtinë|kosovë"
    r")\b",
    re.IGNORECASE,
)

# Universal letter classes including Albanian ë/ç/Ë/Ç and Latin Extended accents (è/é/ê/ẽ/ē/ė/ę).
_LETTER = r"A-Za-zÀ-ÖØ-öø-ÿ\u0100-\u024f\u1e00-\u1eff"
_LOWER = r"a-zà-öø-ÿ\u0101-\u024f\u1e01-\u1eff"
_UPPER = r"A-ZÀ-ÖØ-Þ\u0100-\u024e\u1e00-\u1efe"

# All Unicode hyphen/dash variants encountered at OCR & PDF line breaks.
UNIVERSAL_DASH_CLASS = r"[-\u00ad\u00ac\u2010\u2011\u2012\u2013\u2014\u2212]"
ASCII_HYPHEN_CLASS = r"[-\u2010\u2011]"

# Multi-line universal de-hyphenation patterns.
_RIGHT_MARGIN_LOWER_RE = re.compile(
    rf"([{_LETTER}]{{2,}}){UNIVERSAL_DASH_CLASS}[ \t]*\n[ \t]*([{_LOWER}]{{2,}})"
)
_RIGHT_MARGIN_SOFT_RE = re.compile(
    rf"([{_LETTER}]+)\u00ad[ \t]*\n[ \t]*([{_LOWER}]+)"
)
_RIGHT_MARGIN_UPPER_COMPOUND_RE = re.compile(
    rf"([{_LETTER}]{{2,}}){ASCII_HYPHEN_CLASS}[ \t]*\n[ \t]*([{_UPPER}][{_LOWER}]+)"
)
# Left-margin dash on continuation line (`ban\n-orë` or `ban\n–orë`), strictly requiring
# zero space after dash and >= 2 lowercase letters so dialogue (`— Mirëdita`, `– Po`)
# and list bullets (`- Item`) are NEVER touched.
_LEFT_MARGIN_LOWER_RE = re.compile(
    rf"([{_LETTER}]{{2,}})[ \t]*\n[ \t]*{UNIVERSAL_DASH_CLASS}([{_LOWER}]{{2,}})"
)
# Inline intra-line OCR dash/soft-hyphen artifacts (`ban–norë`, `Lin–djes`, `at–herë`):
# ONLY matches en-dash/figure-dash/soft-hyphen/not-sign/minus with letters on both sides
# and lowercase continuation (never touches `1990–1999`, `— Mirëdita`, `e-book`, `Shqipëri-Kosovë`).
_INLINE_OCR_HYPHEN_RE = re.compile(
    rf"([{_LETTER}]{{2,}})[\u2013\u2012\u00ad\u00ac\u2212]([{_LOWER}]{{2,}})"
)

# Consonants eligible for Albanian OCR doubled-consonant deduplication (excludes Albanian `ll` and `rr`).
_ALBANIAN_DEDUP_CONSONANTS: frozenset[str] = frozenset("bcçdfghjkmnpqstvwxz")

# Common English double-consonant word suffixes/fragments protected in bilingual texts.
_ENGLISH_DOUBLE_SUFFIX_PREFIXES: tuple[str, ...] = (
    "ning",
    "ting",
    "ping",
    "ming",
    "ding",
    "bing",
    "ging",
    "ter",
    "ted",
    "ten",
    "ton",
    "tle",
    "mon",
    "men",
    "mer",
    "mit",
    "nal",
    "ner",
    "net",
    "ser",
    "ses",
    "sed",
    "sion",
    "sive",
    "sible",
    "sic",
    "fer",
    "fect",
    "fic",
    "fice",
    "port",
    "pose",
    "ply",
    "press",
    "gress",
    "gest",
    "dress",
    "cur",
    "cup",
    "count",
    "cess",
    "cel",
    "cept",
    "cide",
    "per",
    "ped",
    "pen",
    "ple",
    "der",
    "ded",
    "den",
    "dle",
    "ber",
    "bed",
    "ble",
    "ger",
    "ged",
    "gle",
    "zer",
    "zed",
    "zle",
)


def _match_case(source: str, target: str) -> str:
    """Apply the capitalization pattern of ``source`` onto ``target``."""
    if not source or not target:
        return target
    if source.isupper():
        return target.upper()
    if source[0].isupper() and (len(source) == 1 or source[1:].islower()):
        return target[0].upper() + target[1:]
    return target


def _normalize_token_diacritics(token: str) -> tuple[str, int]:
    """Normalize OCR-confused `e` accents in a single word token unless protected."""
    low = token.lower()
    if low in PROTECTED_LOANWORDS:
        return token, 0

    if "-" in token:
        parts = token.split("-")
        out_parts: list[str] = []
        total_fixes = 0
        for part in parts:
            if part.lower() in PROTECTED_LOANWORDS or not _OCR_E_RE.search(part):
                out_parts.append(part)
            else:
                fixes = len(_OCR_E_RE.findall(part))
                out_parts.append(part.translate(_OCR_E_TRANSLATE))
                total_fixes += fixes
        return "-".join(out_parts), total_fixes

    if not _OCR_E_RE.search(token):
        return token, 0

    fixes = len(_OCR_E_RE.findall(token))
    return token.translate(_OCR_E_TRANSLATE), fixes


def normalize_albanian_diacritics(
    text: str, *, protected_words: frozenset[str] = frozenset()
) -> tuple[str, int]:
    """Normalize OCR-confused `e` accents (`è, é, ê, ẽ, ē, ė, ę, ě, ĕ` -> `ë`) and `ğ`/`Ğ` -> `ç`/`Ç`.

    Strictly protects IPA/phonetic brackets (`/.../` and `[...]`) and common foreign
    loanwords (case-insensitive, preserving original capitalization).

    Returns ``(normalized_text, fix_count)``.
    """
    nfc = normalize_text(text)
    if not nfc or not _OCR_E_RE.search(nfc):
        return nfc, 0

    segments = _IPA_PROTECTED_RE.split(nfc)
    out_segments: list[str] = []
    total_fixes = 0

    for idx, seg in enumerate(segments):
        if not seg:
            continue
        # Odd indices are regex capture groups (protected IPA `[...]` or `/.../`).
        if idx % 2 == 1:
            out_segments.append(seg)
            continue

        def _replace_word(match: re.Match[str]) -> str:
            nonlocal total_fixes
            tok = match.group(0)
            if tok.lower() in protected_words:
                return tok
            fixed, count = _normalize_token_diacritics(tok)
            total_fixes += count
            return fixed

        out_segments.append(_WORD_TOKEN_RE.sub(_replace_word, seg))

    return normalize_text("".join(out_segments)), total_fixes


def is_albanian_text(text: str, metadata_lang: str = "") -> bool:
    """Detect whether a document or text snippet is Albanian or bilingual (even when OCR-corrupted)."""
    if metadata_lang in {"sq", "bilingual"}:
        return True

    nfc = normalize_text(text)
    if not nfc.strip():
        return False

    # Native Albanian diacritics (`ë`/`ç`) are an immediate strong signal.
    if any(ch in nfc for ch in ("ë", "ç", "Ë", "Ç")):
        return True

    if _ALBANIAN_STOPWORDS_RE.search(nfc):
        return True

    # Handle heavily OCR-corrupted Albanian where all `ë` became `è`/`é`/`ê`/`ẽ`/`ē`/`ė`/`ę`.
    if _OCR_E_RE.search(nfc):
        trial, fixes = normalize_albanian_diacritics(nfc)
        if fixes > 0 and _ALBANIAN_STOPWORDS_RE.search(trial):
            return True

    return False


def should_dedup_boundary_consonant(
    prefix: str,
    suffix: str,
    *,
    is_albanian: bool = False,
) -> bool:
    """Return True if joining ``prefix + suffix`` across an OCR dash should drop a doubled consonant.

    Example: ``ban`` + ``norë`` -> ``banorë`` (drops duplicate ``n``).
    Protects Albanian digraphs ``ll``/``rr`` and legitimate English doubles
    (``running``, ``letter``, ``better``, ``common``, ``stopping``).
    """
    if not prefix or not suffix:
        return False

    last_ch = prefix[-1].lower()
    first_ch = suffix[0].lower()
    if last_ch != first_ch:
        return False
    if last_ch not in _ALBANIAN_DEDUP_CONSONANTS:
        return False

    combined = prefix + suffix
    has_sq_diacritic = any(ch in combined for ch in ("ë", "ç", "Ë", "Ç"))
    has_ocr_e_accent = bool(_OCR_E_RE.search(combined))

    if has_sq_diacritic or has_ocr_e_accent:
        # Word itself carries Albanian diacritics (or OCR-confused Albanian accent like `norè`).
        return True

    if not is_albanian:
        return False

    # Even in an Albanian/bilingual document, protect common English doubled-consonant words.
    low_suffix = suffix.lower()
    if any(low_suffix.startswith(eng) for eng in _ENGLISH_DOUBLE_SUFFIX_PREFIXES):
        return False

    return True


def dehyphenate_text(text: str, *, is_albanian: bool = False) -> tuple[str, int]:
    """Apply universal right-margin, left-margin, and inline Unicode OCR de-hyphenation.

    Handles all Unicode dashes (`-`, `‐`, `‑`, `‒`, `–`, `—`, `−`, soft hyphen, `¬`),
    left-margin continuation dashes (`ban\\n-orë`, `ban\\n–orë`), Albanian doubled-consonant
    OCR splits (`ban–\\nnorë` -> `banorë`), and inline OCR en-dash/soft-hyphen splits
    (`ban–norë`, `Lin–djes`) while preserving proper compounds (`Shqipëri-Kosovë`),
    ASCII hyphenated compounds (`e-book`, `mid-century`), numeric ranges (`1990–1999`),
    dialogue (`— Mirëdita`, `– Po`), and list bullets (`- Item`).

    Returns ``(dehyphenated_text, hyphens_joined)``.
    """
    cleaned = normalize_text(text)
    if not cleaned:
        return "", 0

    block_is_sq = is_albanian or is_albanian_text(cleaned)
    hyphens_joined = 0

    def _join_pair(match: re.Match[str]) -> str:
        nonlocal hyphens_joined
        prefix = match.group(1)
        suffix = match.group(2)
        hyphens_joined += 1
        if should_dedup_boundary_consonant(prefix, suffix, is_albanian=block_is_sq):
            return prefix + suffix[1:]
        return prefix + suffix

    if "\n" in cleaned:
        # 1. Right-margin universal dash + newline + lowercase continuation.
        cleaned = _RIGHT_MARGIN_LOWER_RE.sub(_join_pair, cleaned)

        # 2. Remaining soft hyphens (\u00ad) across line breaks (including 1-letter prefix/suffix).
        cleaned, n_soft = _RIGHT_MARGIN_SOFT_RE.subn(r"\1\2", cleaned)
        hyphens_joined += n_soft

        # 3. Left-margin universal dash at start of continuation line (`ban\n-orë`, `ban\n–orë`).
        cleaned = _LEFT_MARGIN_LOWER_RE.sub(_join_pair, cleaned)

        # 4. Preserve intentional hyphenated proper compounds (e.g., `Shqipëri-\nKosovë`).
        cleaned = _RIGHT_MARGIN_UPPER_COMPOUND_RE.sub(r"\1-\2", cleaned)

    # 5. Inline intra-line OCR en-dash/soft-hyphen artifacts (`ban–norë`, `Lin–djes`).
    cleaned = _INLINE_OCR_HYPHEN_RE.sub(_join_pair, cleaned)

    return normalize_text(cleaned), hyphens_joined


def fix_ocr_punctuation_spacing(text: str) -> str:
    """Fix stray OCR horizontal whitespace around delimiters and punctuation.

    Repairs `( i cili` -> `(i cili`, `[ fjala` -> `[fjala`, `« fjala` -> `«fjala`,
    `„ fjala` -> `„fjala`, `“ fjala` -> `“fjala`, `fjala »` -> `fjala»`,
    `fjala ”` -> `fjala”`, `fjala )` -> `fjala)`, `fjalë ,` -> `fjalë,`,
    `fjalë ;` -> `fjalë;`, `fjalë :` -> `fjalë:`, `fjalë !` -> `fjalë!`,
    `fjalë ?` -> `fjalë?`, and `fjalë .` -> `fjalë.` without breaking `. . .`.
    """
    nfc = normalize_text(text)
    if not nfc:
        return ""
    s = _SPACE_AFTER_OPEN_DELIM_RE.sub(r"\1", nfc)
    s = _SPACE_BEFORE_CLOSE_DELIM_RE.sub(r"\1", s)
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    s = _SPACE_BEFORE_PERIOD_RE.sub(".", s)
    return normalize_text(s)


def _norm_compare_key(line: str) -> str:
    """Produce a normalized comparison key for near-duplicate OCR line detection."""
    s = normalize_text(line).translate(_OCR_E_TRANSLATE).lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _lines_are_near_duplicate(a: str, b: str, *, min_len: int = 12, threshold: float = 0.90) -> bool:
    """Return True if two lines (>= ``min_len`` chars) are identical or near-duplicate OCR lines."""
    na = _norm_compare_key(a)
    nb = _norm_compare_key(b)
    if len(na) < min_len or len(nb) < min_len:
        return False
    if na == nb:
        return True
    # Fast length-ratio pre-filter before SequenceMatcher.
    shorter, longer = (len(na), len(nb)) if len(na) <= len(nb) else (len(nb), len(na))
    if (2.0 * shorter) / (shorter + longer) < threshold:
        return False
    return SequenceMatcher(None, na, nb).ratio() >= threshold


def _ocr_variant_quality(text: str) -> tuple[int, int, int]:
    """Score OCR text quality so deduplication retains the cleaner/longer variant."""
    bad_chars = sum(text.count(c) for c in _OCR_CONFUSED_CHARS) + text.count("\ufffd")
    bad_spaces = len(re.findall(r"[ \t]+[,.;:!?)\]»”]|[(\[«„“][ \t]+", text))
    good_sq = sum(text.count(c) for c in ("ë", "ç", "Ë", "Ç"))
    return (-(bad_chars * 3 + bad_spaces), good_sq, len(text.strip()))


def _choose_cleaner_variant(a: str, b: str) -> str:
    """Return the cleaner (or longer on equal quality) variant between two near-duplicate strings."""
    if _ocr_variant_quality(b) > _ocr_variant_quality(a):
        return b
    return a


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…»”])\s+(?=[A-ZÀ-ÖØ-ÞËÇ«„“\"—–])")


def _deduplicate_consecutive_sentences(text: str) -> tuple[str, int]:
    """Remove accidental consecutive identical/near-identical sentences inside an unwrapped OCR paragraph."""
    if len(text) < 48:
        return text, 0
    parts = _SENTENCE_SPLIT_RE.split(text)
    if len(parts) < 2:
        return text, 0

    kept: list[str] = []
    removed = 0
    for sent in parts:
        if kept and len(sent.strip()) >= 24 and _lines_are_near_duplicate(kept[-1], sent):
            kept[-1] = _choose_cleaner_variant(kept[-1], sent)
            removed += 1
        else:
            kept.append(sent)
    if removed == 0:
        return text, 0
    return normalize_text(" ".join(kept)), removed


def deduplicate_ocr_lines(text: str) -> tuple[str, int]:
    """Detect and remove consecutive identical or near-identical OCR lines/sentences within a block.

    Uses normalized comparison and ``SequenceMatcher`` ratio >= 0.90 on lines >= 12 chars
    (and unwrapped consecutive sentences >= 24 chars), retaining the cleaner/longer variant.

    Returns ``(deduplicated_text, removed_count)``.
    """
    nfc = normalize_text(text)
    removed = 0

    if "\n" in nfc:
        lines = nfc.split("\n")
        kept: list[str] = []
        for line in lines:
            if not line.strip():
                kept.append(line)
                continue
            if kept and kept[-1].strip() and _lines_are_near_duplicate(kept[-1], line):
                kept[-1] = _choose_cleaner_variant(kept[-1], line)
                removed += 1
            else:
                kept.append(line)
        nfc = normalize_text("\n".join(kept))

    if "\n" not in nfc:
        nfc, sent_removed = _deduplicate_consecutive_sentences(nfc)
        removed += sent_removed

    return nfc, removed


def deduplicate_adjacent_blocks(blocks: list[TextBlock]) -> tuple[list[TextBlock], int]:
    """Detect and remove consecutive duplicate/near-duplicate paragraph blocks or edge lines.

    Never deduplicates ``code``, ``hr``, ``heading``, ``list_item``, or screenplay blocks.
    Handles:
    1. Consecutive near-duplicate paragraph/blockquote blocks (retaining cleaner/longer).
    2. A single-line block duplicating the trailing line of the previous paragraph block
       (e.g., an OCR line repeated right above a footnote).
    3. A single-line previous block duplicating the leading line of the next paragraph block.

    Returns ``(deduplicated_blocks, removed_count)``.
    """
    if len(blocks) < 2:
        return list(blocks), 0

    out: list[TextBlock] = []
    removed = 0

    for blk in blocks:
        if not out:
            out.append(blk)
            continue

        prev = out[-1]
        if (
            blk.kind in _DEDUP_PROTECTED_KINDS
            or prev.kind in _DEDUP_PROTECTED_KINDS
            or blk.kind != prev.kind
        ):
            out.append(blk)
            continue

        pages_close = (
            prev.page is None
            or blk.page is None
            or abs(prev.page - blk.page) <= 1
        )
        if not pages_close:
            out.append(blk)
            continue

        # 1. Whole-block duplicate or near-duplicate.
        if _lines_are_near_duplicate(prev.text, blk.text):
            chosen_text = _choose_cleaner_variant(prev.text, blk.text)
            if chosen_text == blk.text and chosen_text != prev.text:
                out[-1] = replace(blk, text=normalize_text(chosen_text))
            else:
                out[-1] = replace(prev, text=normalize_text(chosen_text))
            removed += 1
            continue

        prev_lines = [ln for ln in prev.text.split("\n") if ln.strip()]
        curr_lines = [ln for ln in blk.text.split("\n") if ln.strip()]

        # 2. Single-line block duplicating the last line of a multi-line previous block.
        if len(curr_lines) == 1 and len(prev_lines) >= 2:
            if _lines_are_near_duplicate(prev_lines[-1], curr_lines[0]):
                best_last = _choose_cleaner_variant(prev_lines[-1], curr_lines[0])
                updated_lines = prev_lines[:-1] + [best_last]
                out[-1] = replace(prev, text=normalize_text("\n".join(updated_lines)))
                removed += 1
                continue

        # 3. Single-line previous block duplicating the first line of a multi-line next block.
        if len(prev_lines) == 1 and len(curr_lines) >= 2:
            if _lines_are_near_duplicate(prev_lines[0], curr_lines[0]):
                best_first = _choose_cleaner_variant(prev_lines[0], curr_lines[0])
                updated_lines = [best_first] + curr_lines[1:]
                out[-1] = replace(blk, text=normalize_text("\n".join(updated_lines)))
                removed += 1
                continue

        out.append(blk)

    return out, removed


def _fix_albanian_dropped_e_words(text: str) -> str:
    """Normalize classic Albanian OCR dropped-ë word `atherë`/`athere` -> `atëherë`."""
    if "ather" not in text.lower():
        return text

    def _sub(match: re.Match[str]) -> str:
        return _match_case(match.group(1), "atëherë")

    return _ATHERE_RE.sub(_sub, text)


# Stray non-Latin Unicode script blocks hallucinated by OCR on publisher logos / decorative ornaments
# inside Latin-script books (Devanagari, Indic, Thai/Lao/Tibetan/Myanmar, Hebrew, Arabic, CJK, Cyrillic).
_NON_LATIN_SCRIPT_CHAR_RE = re.compile(
    r"[\u0400-\u052F\u0590-\u05FF\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF"
    r"\u0900-\u0DFF\u0E00-\u109F\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF"
    r"\uAC00-\uD7AF\uF900-\uFAFF\uFB50-\uFDFF\uFE70-\uFEFF]"
)
_NON_LATIN_TOKEN_RE = re.compile(
    r"(?<!\S)\S*[\u0400-\u052F\u0590-\u05FF\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF"
    r"\u0900-\u0DFF\u0E00-\u109F\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF"
    r"\uAC00-\uD7AF\uF900-\uFAFF\uFB50-\uFDFF\uFE70-\uFEFF]\S*(?!\S)"
)
_LATIN_ALPHA_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ\u0100-\u024F\u1E00-\u1EFF]")
_IPA_BRACKET_SPLIT_RE = re.compile(r"(\[[^\]\n]{1,40}\]|/[^/\n]{1,40}/)")


def is_latin_script_document(text: str) -> bool:
    """Return True if the document is predominantly Latin-script (>= 80% Latin alphabetic chars)."""
    if not text:
        return False
    alpha_count = sum(1 for ch in text if ch.isalpha())
    if alpha_count == 0:
        return False
    latin_count = len(_LATIN_ALPHA_RE.findall(text))
    return (latin_count / alpha_count) >= 0.80


def strip_stray_non_latin_artifacts(text: str) -> tuple[str, int]:
    """Strip stray non-Latin OCR logo/ornament hallucinations (e.g. `गाडर`, CJK, Arabic, Cyrillic)
    from Latin-script text while preserving newlines and IPA brackets (`[...]`, `/.../`).

    Returns ``(cleaned_text, removed_token_count)``.
    """
    nfc = normalize_text(text)
    if not nfc or not _NON_LATIN_SCRIPT_CHAR_RE.search(nfc):
        return nfc, 0

    removed = 0
    out_lines: list[str] = []
    for line in nfc.split("\n"):
        if not _NON_LATIN_SCRIPT_CHAR_RE.search(line):
            out_lines.append(line)
            continue
        segments = _IPA_BRACKET_SPLIT_RE.split(line)
        rebuilt: list[str] = []
        for idx, seg in enumerate(segments):
            if not seg:
                continue
            if idx % 2 == 1:
                rebuilt.append(seg)
                continue
            cleaned_seg, n_rem = _NON_LATIN_TOKEN_RE.subn("", seg)
            removed += n_rem
            rebuilt.append(cleaned_seg)
        joined_line = re.sub(r"[ \t]{2,}", " ", "".join(rebuilt)).strip()
        if joined_line:
            out_lines.append(joined_line)

    return normalize_text("\n".join(out_lines)), removed


def clean_albanian_document(ir: DocumentIR, enabled: bool = True) -> DocumentIR:
    """Run deduplication, OCR punctuation spacing, non-Latin logo filtering, and Albanian diacritic cleanup.

    - Always runs `deduplicate_ocr_lines`, `deduplicate_adjacent_blocks`, and
      `fix_ocr_punctuation_spacing` across non-verbatim blocks and footnotes
      (updating `ir.clean_stats.duplicate_lines_removed`).
    - In Latin-script books, strips stray non-Latin Unicode blocks (Devanagari, CJK, Arabic,
      Thai, Hebrew, stray Cyrillic) caused by OCR misreading publisher logos/ornaments.
    - Auto-detects Albanian/bilingual content (including OCR-corrupted `è/é/ê/ẽ` Albanian).
    - When `enabled=True` and Albanian is detected, runs `normalize_albanian_diacritics`
      on all non-verbatim blocks and `ir.footnotes` (updating `ir.clean_stats.diacritics_fixed`)
      and repairs classic dropped-ë `atherë` -> `atëherë`.
    """
    # 1. Deduplicate consecutive OCR lines inside non-verbatim blocks.
    working_blocks: list[TextBlock] = []
    dup_removed = 0
    for blk in ir.blocks:
        if blk.kind in _VERBATIM_KINDS or blk.kind in _DEDUP_PROTECTED_KINDS:
            working_blocks.append(replace(blk))
            continue
        deduped_text, n_dup = deduplicate_ocr_lines(blk.text)
        dup_removed += n_dup
        working_blocks.append(replace(blk, text=deduped_text))

    # 2. Deduplicate consecutive duplicate/near-duplicate paragraph blocks.
    working_blocks, block_dups = deduplicate_adjacent_blocks(working_blocks)
    dup_removed += block_dups

    # 3. Fix stray OCR punctuation spacing across non-verbatim blocks.
    spaced_blocks: list[TextBlock] = []
    for blk in working_blocks:
        if blk.kind in _VERBATIM_KINDS:
            spaced_blocks.append(blk)
            continue
        spaced_blocks.append(replace(blk, text=fix_ocr_punctuation_spacing(blk.text)))

    # 4. Deduplicate lines & fix punctuation spacing in footnotes.
    cleaned_footnotes: list[Footnote] = []
    for fn in ir.footnotes:
        fn_text, fn_dups = deduplicate_ocr_lines(fn.text)
        dup_removed += fn_dups
        fn_text = fix_ocr_punctuation_spacing(fn_text)
        cleaned_footnotes.append(replace(fn, text=fn_text))

    ir.clean_stats.duplicate_lines_removed += dup_removed

    # 4b. Strip stray non-Latin OCR logo/ornament hallucinations in Latin-script books.
    combined_sample = "\n".join(
        [b.text for b in spaced_blocks[:120] if b.kind not in _VERBATIM_KINDS and b.text]
        + [f.text for f in cleaned_footnotes[:40] if f.text]
    )
    if is_latin_script_document(combined_sample):
        latin_blocks: list[TextBlock] = []
        for blk in spaced_blocks:
            if blk.kind in _VERBATIM_KINDS:
                latin_blocks.append(blk)
                continue
            cleaned_txt, n_non_latin = strip_stray_non_latin_artifacts(blk.text)
            if n_non_latin > 0:
                if not cleaned_txt.strip():
                    continue
                cleaned_txt = fix_ocr_punctuation_spacing(cleaned_txt)
            latin_blocks.append(replace(blk, text=cleaned_txt))
        spaced_blocks = latin_blocks

        latin_footnotes: list[Footnote] = []
        for fn in cleaned_footnotes:
            cleaned_fn, n_non_latin = strip_stray_non_latin_artifacts(fn.text)
            if n_non_latin > 0:
                cleaned_fn = fix_ocr_punctuation_spacing(cleaned_fn)
            if cleaned_fn.strip():
                latin_footnotes.append(replace(fn, text=cleaned_fn))
        cleaned_footnotes = latin_footnotes

    # 5. Auto-detect Albanian and normalize OCR-confused `e` accents when enabled.
    albanian_detected = is_albanian_text(combined_sample, ir.metadata.language)

    diacritics_fixed = 0
    if enabled and albanian_detected:
        final_blocks: list[TextBlock] = []
        for blk in spaced_blocks:
            if blk.kind in _VERBATIM_KINDS:
                final_blocks.append(blk)
                continue
            fixed_text, n_fix = normalize_albanian_diacritics(blk.text)
            fixed_text = _fix_albanian_dropped_e_words(fixed_text)
            diacritics_fixed += n_fix
            final_blocks.append(replace(blk, text=fixed_text))
        spaced_blocks = final_blocks

        final_footnotes: list[Footnote] = []
        for fn in cleaned_footnotes:
            fixed_fn, n_fix = normalize_albanian_diacritics(fn.text)
            fixed_fn = _fix_albanian_dropped_e_words(fixed_fn)
            diacritics_fixed += n_fix
            final_footnotes.append(replace(fn, text=fixed_fn))
        cleaned_footnotes = final_footnotes

        ir.clean_stats.diacritics_fixed += diacritics_fixed

    ir.blocks = spaced_blocks
    ir.footnotes = cleaned_footnotes

    if diacritics_fixed > 0 and (ir.blocks or ir.footnotes):
        ir.refresh_language()

    return ir


__all__ = [
    "PROTECTED_LOANWORDS",
    "UNIVERSAL_DASH_CLASS",
    "clean_albanian_document",
    "deduplicate_adjacent_blocks",
    "deduplicate_ocr_lines",
    "dehyphenate_text",
    "fix_ocr_punctuation_spacing",
    "is_albanian_text",
    "is_latin_script_document",
    "normalize_albanian_diacritics",
    "should_dedup_boundary_consonant",
    "strip_stray_non_latin_artifacts",
]
