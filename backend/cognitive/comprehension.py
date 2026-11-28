"""Layer 0: Evidence-Quoted Book Comprehension & Unified Colophon Extractor.

Inspects opening pages (`1..10`) of a `DocumentIR` using a deterministic bilingual
Albanian/English colophon parser combined with optional local Ollama JSON extraction.
Enforces the STRICT EVIDENCE RULE: every extracted field must carry a verbatim
`{"quote": ..., "page": ...}` entry verified programmatically against `page_texts[page]`.
Any field lacking verbatim text evidence is rejected and left blank (zero hallucination).
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from backend.cognitive.ollama_client import OllamaClient
from backend.ir import (
    BookIntelligence,
    DocumentIR,
    TextBlock,
    detect_language,
    normalize_text,
)

MAX_OPENING_PAGES = 10

# Dirty scanner / Office / colophon-heading strings that must NEVER be accepted as Title or Author.
_DIRTY_TITLE_RE = re.compile(
    r"^(?:"
    r"microsoft\s+word\b.*"
    r"|untitled(?:\s+document)?$"
    r"|document\d*$"
    r"|scan(?:_?raw|\d+)?$"
    r"|të\s+dhënat\s+e\s+botimit$"
    r"|te\s+dhenat\s+e\s+botimit$"
    r"|katalogimi\s+në\s+botim.*"
    r"|cip\b.*"
    r"|copyright\b.*"
    r"|isbn\b.*"
    r"|faqe\s+\d+$"
    r"|page\s+\d+$"
    r")",
    re.IGNORECASE,
)

_DIRTY_PERSON_RE = re.compile(
    r"^(?:"
    r"administrator"
    r"|admin"
    r"|user"
    r"|owner"
    r"|unknown"
    r"|anonymous"
    r"|microsoft.*"
    r"|të\s+dhënat\s+e\s+botimit"
    r"|isbn.*"
    r")$",
    re.IGNORECASE,
)

# Explicit bilingual colophon label regexes (checked in strict order so Translator/Editor != Author).
_COLOPHON_LABEL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "series",
        re.compile(
            r"^(?:(?:Kolana|Seria|Seri|Collection)\s*[:—–-]\s*(.+)|(Kolana\s+e\s+.+))$",
            re.IGNORECASE,
        ),
    ),
    (
        "translator",
        re.compile(
            r"^(?:Përkthyesi|Përkthyes|Përktheu|Përkthyer\s+nga(?:\s+(?:anglishtja|frëngjishtja|gjermanishtja|italishtja|rusishtja|greqishtja|spanjishtja|latinishtja|origjinali))?"
            r"|Shqipëroi|Shqipëruar\s+nga|Translator|Translated\s+by)\s*[:—–-]?\s+(.+)$",
            re.IGNORECASE,
        ),
    ),
    (
        "editor",
        re.compile(
            r"^(?:Drejtues(?:i)?\s+(?:i\s+)?(?:kolanës|botimit|shkencor|serisë)"
            r"|Redaktori|Redaktor|Redaktoi|Redaktuar\s+nga|Botues\s+shkencor"
            r"|Editor|Edited\s+by)\s*[:—–-]?\s+(.+)$",
            re.IGNORECASE,
        ),
    ),
    (
        "proofreader_lektor",
        re.compile(
            r"^(?:Lektori|Lektor|Lektoroi|Korrektori|Korrektor|Korrektura"
            r"|Proofreader|Copy-?editor)\s*[:—–-]?\s+(.+)$",
            re.IGNORECASE,
        ),
    ),
    (
        "author",
        re.compile(
            r"^(?:Autori|Autor|Shkroi|Author|Written\s+by)\s*[:—–-]\s*(.+)$",
            re.IGNORECASE,
        ),
    ),
    (
        "publisher",
        re.compile(
            r"^(?:Botuesi|Botues|Shtëpia\s+Botuese|Shtepia\s+Botuese|Botimet"
            r"|Publisher|Published\s+by)\s*[:—–-]?\s+(.+)$",
            re.IGNORECASE,
        ),
    ),
    (
        "year",
        re.compile(
            r"^(?:Viti\s+i\s+botimit|Viti|Botuar\s+më|Year|Published|Copyright|©)"
            r"\s*[:—–-]?\s*(.+)$",
            re.IGNORECASE,
        ),
    ),
    (
        "title",
        re.compile(
            r"^(?:Titulli(?:\s+i\s+librit)?|Title)\s*[:—–-]\s*(.+)$",
            re.IGNORECASE,
        ),
    ),
    (
        "subtitle",
        re.compile(
            r"^(?:Nëntitulli|Subtitle)\s*[:—–-]\s*(.+)$",
            re.IGNORECASE,
        ),
    ),
)

_SERIES_LINE_RE = re.compile(
    r"^(?:KOLANA\s+E\b|KOLANA\s*[:—–-]|SERIA\s*[:—–-]|COLLECTION\s*[:—–-])",
    re.IGNORECASE,
)
_KNOWN_PUBLISHER_INLINE_RE = re.compile(
    r"\b(?:Shtëpia\s+Botuese\s+[A-ZËÇÀ-ÖØ-Þ][\wËëÇç\s\-&]{1,40}|Dita\s+2000(?:\s*[-–/,]\s*ISP)?|Onufri|Toena|Dudaj|Pegi|Albas|Ombra\s+GVG|UET\s+Press|Botimet\s+[A-ZËÇÀ-ÖØ-Þ][\wËëÇç\-]{2,30})\b",
    re.IGNORECASE,
)
_ROLE_PREFIX_ONLY_RE: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "translator",
        re.compile(
            r"^(?:Përkthyesi|Përkthyes|Përktheu|Përkthyer\s+nga(?:\s+\w+)?|Shqipëroi|Translator|Translated\s+by)\s*[:—–-]?$",
            re.IGNORECASE,
        ),
    ),
    (
        "editor",
        re.compile(
            r"^(?:Drejtues(?:i)?\s+(?:i\s+)?(?:kolanës|botimit|shkencor|serisë)|Redaktori?|Editor|Edited\s+by)\s*[:—–-]?$",
            re.IGNORECASE,
        ),
    ),
    (
        "proofreader_lektor",
        re.compile(
            r"^(?:Lektori?|Korrektori?|Korrektura|Proofreader)\s*[:—–-]?$",
            re.IGNORECASE,
        ),
    ),
    (
        "publisher",
        re.compile(
            r"^(?:Botuesi?|Shtëpia\s+Botuese|Publisher|Published\s+by)\s*[:—–-]?$",
            re.IGNORECASE,
        ),
    ),
)

_YEAR_4DIGIT_RE = re.compile(r"\b(1[5-9]\d{2}|20[0-3]\d)\b")
_ISBN_LINE_RE = re.compile(r"^\s*ISBN\b", re.IGNORECASE)
_ANY_COLOPHON_LABEL_RE = re.compile(
    r"^(?:Autori?|Përkthyes[ia]?|Përktheu|Redaktor[ia]?|Lektor[ia]?|Korrektor[ia]?|"
    r"Botues[ia]?|Viti(?:\s+i\s+botimit)?|ISBN|Copyright|©|Titulli|Nëntitulli|"
    r"Author|Translator|Editor|Proofreader|Publisher|Year|Title|Subtitle)\b",
    re.IGNORECASE,
)
# Split unwrapped single-line colophons (`Autori: X Përkthyesi: Y ...`) at explicit labeled boundaries.
_COLOPHON_INLINE_SPLIT_RE = re.compile(
    r"\s+(?=(?:Autori|Autor|Shkroi|Author|Written\s+by|"
    r"Përkthyesi|Përkthyes|Përktheu|Përkthyer\s+nga|Shqipëroi|Shqipëruar\s+nga|Translator|Translated\s+by|"
    r"Redaktori|Redaktor|Redaktoi|Redaktuar\s+nga|Botues\s+shkencor|Editor|Edited\s+by|"
    r"Lektori|Lektor|Lektoroi|Korrektori|Korrektor|Korrektura|Proofreader|Copy-?editor|"
    r"Botuesi|Botues|Shtëpia\s+Botuese|Shtepia\s+Botuese|Botimet|Publisher|Published\s+by|"
    r"Viti\s+i\s+botimit|Viti|Botuar\s+më|Year|Published|Copyright|©|Titulli|Nëntitulli|Title|Subtitle)"
    r"\s*[:—–-]|\bISBN\s+[0-9X\-]+)",
    re.IGNORECASE,
)

# Special front-matter notes (Albanian & English).
_SPECIAL_NOTE_INLINE_RE = re.compile(
    r"^(?P<label>Parathënie|Parathënia|Kushtim|Kushtimi|Shënim\s+i\s+përkthyesit|"
    r"Shënim\s+i\s+redaktorit|Shënim\s+i\s+botuesit|Shënim\s+i\s+autorit|"
    r"Preface|Foreword|Dedication|Translator['’]s\s+Note|Editor['’]s\s+Note|Author['’]s\s+Note)"
    r"\s*[:—–-]\s*(?P<body>\S.+)$",
    re.IGNORECASE,
)

_SPECIAL_NOTE_HEADING_RE = re.compile(
    r"^(?P<label>Parathënie|Parathënia|Kushtim|Kushtimi|Shënim\s+i\s+përkthyesit|"
    r"Shënim\s+i\s+redaktorit|Shënim\s+i\s+botuesit|Shënim\s+i\s+autorit|"
    r"Preface|Foreword|Dedication|Translator['’]s\s+Note|Editor['’]s\s+Note|Author['’]s\s+Note)"
    r"\s*\.?$",
    re.IGNORECASE,
)

_TOC_HEADING_RE = re.compile(
    r"^(?:Përmbajtja|Pasqyra\s+e\s+lëndës|Tabela\s+e\s+përmbajtjes|Contents|Table\s+of\s+Contents)\s*:?$",
    re.IGNORECASE,
)
_TOC_TRAILING_PAGE_RE = re.compile(r"[\s.·…_–-]+\d{1,4}\s*$")
_PROPER_NAME_RE = re.compile(
    r"^[A-ZËÇÀ-ÖØ-Þ][a-zëçà-öø-ÿ\-'.]+(?:\s+[A-ZËÇÀ-ÖØ-Þ][a-zëçà-öø-ÿ\-'.]+){1,3}$"
)

_EVIDENCED_SCALAR_FIELDS: tuple[str, ...] = (
    "title",
    "subtitle",
    "author",
    "translator",
    "editor",
    "proofreader_lektor",
    "publisher",
    "year",
    "series",
    "genre",
)

_OLLAMA_SYSTEM_PROMPT = (
    "You are a strict archival librarian extracting bibliographic metadata from opening pages of a book. "
    "NEVER guess or use outside memory. Extract ONLY facts explicitly printed in the provided page texts. "
    "Every bibliographic field MUST include an exact verbatim `quote` copied character-for-character from that page and its integer `page` number. "
    "If a field is not explicitly printed in the pages, return empty string for `value` and `quote`. "
    "STRICT ROLE SEPARATION RULES: "
    "- `Kolana / Kolana e ... / Seri / Collection` -> `series` (NEVER `title`). "
    "- `Përkthyer nga / Përktheu / Përkthyesi` -> `translator` (NEVER `author`). "
    "- `Drejtues i kolanës / Redaktor` -> `editor` (NEVER `author`). "
    "- `Lektor / Korrektor` -> `proofreader_lektor` (NEVER `author`). "
    "- `Botues / Shtëpia botuese / Dita 2000 / ISP` -> `publisher` (NEVER `title`). "
    "Also provide a grounded 2-3 sentence `description` summarizing the book in the book's own language based strictly on the provided opening pages/TOC. "
    "Return ONLY valid JSON."
)


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", normalize_text(text)).strip()


def _is_dirty_title(val: str) -> bool:
    cleaned = _collapse_ws(val)
    if not cleaned or len(cleaned) < 2:
        return True
    if _DIRTY_TITLE_RE.match(cleaned):
        return True
    if _ISBN_LINE_RE.match(cleaned):
        return True
    return False


def _is_dirty_person(val: str) -> bool:
    cleaned = _collapse_ws(val)
    if not cleaned or len(cleaned) < 2:
        return True
    if _DIRTY_PERSON_RE.match(cleaned):
        return True
    return False


def verify_verbatim_evidence(
    value: str,
    quote: str,
    page: int | None,
    page_texts: dict[int, str],
) -> bool:
    """Programmatically verify that ``quote`` AND ``value`` appear verbatim in ``page_texts[page]``.

    Strict anti-hallucination guardrail: rejects any claim whose quote cannot be found
    verbatim (after UTF-8 NFC & whitespace normalization) on the cited page, or whose
    extracted value does not appear within that verbatim quote.
    """
    if not value or not quote or page is None:
        return False
    try:
        page_int = int(page)
    except (TypeError, ValueError):
        return False
    raw_page = page_texts.get(page_int)
    if not raw_page:
        return False

    norm_val = _collapse_ws(value)
    norm_quote = _collapse_ws(quote)
    norm_page = _collapse_ws(raw_page)
    if not norm_val or not norm_quote or not norm_page:
        return False
    if len(norm_quote) < len(norm_val):
        return False

    # Check quote appears verbatim in cited page (exact or case-folded NFC, preserving diacritics).
    quote_in_page = (norm_quote in norm_page) or (norm_quote.lower() in norm_page.lower())
    if not quote_in_page:
        return False

    # Check extracted value is actually backed by that verbatim quote.
    val_in_quote = (norm_val in norm_quote) or (norm_val.lower() in norm_quote.lower())
    if not val_in_quote:
        return False

    return True


def _collect_opening_pages(
    ir: DocumentIR,
    max_pages: int = MAX_OPENING_PAGES,
) -> tuple[dict[int, str], dict[int, list[TextBlock]]]:
    """Collect normalized text and block lists per page for opening pages `1..max_pages`."""
    page_blocks: dict[int, list[TextBlock]] = defaultdict(list)
    has_numeric_pages = any(b.page is not None for b in ir.blocks)

    for blk in ir.blocks:
        if blk.kind in {"hr", "figure_ref"}:
            continue
        p = blk.page if blk.page is not None else (1 if not has_numeric_pages else None)
        if p is None or p < 1 or p > max_pages:
            continue
        if blk.text and blk.text.strip():
            page_blocks[p].append(blk)

    page_texts: dict[int, str] = {}
    for p in sorted(page_blocks.keys()):
        joined = "\n".join(b.text.strip() for b in page_blocks[p] if b.text.strip())
        if joined:
            page_texts[p] = normalize_text(joined)

    return page_texts, dict(page_blocks)


_SMALL_TITLE_WORDS = frozenset(
    {"e", "i", "të", "së", "dhe", "në", "me", "për", "nga", "mbi", "nën", "of", "and", "the", "in", "on", "to"}
)


def _normalize_series_casing(raw: str) -> str:
    """Convert ALL-CAPS colophon series lines (e.g. `KOLANA E FILOZOFISË...`) to crisp Albanian title case."""
    cleaned = _collapse_ws(raw)
    if not cleaned:
        return ""
    letters = [ch for ch in cleaned if ch.isalpha()]
    if letters and all(ch.isupper() for ch in letters):
        words = cleaned.split(" ")
        out: list[str] = []
        for idx, w in enumerate(words):
            lw = w.lower()
            if idx > 0 and lw in _SMALL_TITLE_WORDS:
                out.append(lw)
            else:
                out.append(lw[:1].upper() + lw[1:])
        return " ".join(out)
    return cleaned


def _parse_filename_hints(source_filename: str) -> list[str]:
    """Extract clean title/author candidate fragments from a source filename (e.g. '77-Title - Author.pdf')."""
    if not source_filename:
        return []
    stem = re.sub(r"\.[a-zA-Z0-9]{2,5}$", "", source_filename.strip())
    # Strip leading catalog index like '77-' or '03_'
    stem = re.sub(r"^\d{1,4}\s*[-_.]\s*", "", stem)
    parts = [p.strip() for p in re.split(r"\s+[-–—]\s+|__", stem) if len(p.strip()) >= 3]
    return [_collapse_ws(p) for p in parts]


def _extract_deterministic_colophon(
    page_texts: dict[int, str],
    page_blocks: dict[int, list[TextBlock]],
    source_filename: str = "",
) -> tuple[dict[str, str], dict[str, dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Deterministic bilingual Albanian/English colophon, title-page, special-notes, and TOC extractor."""
    fields: dict[str, str] = {}
    evidence: dict[str, dict[str, Any]] = {}
    special_notes: list[dict[str, Any]] = []
    expected_toc: list[str] = []
    role_assigned_lines: set[str] = set()

    def _record(field_name: str, value: str, quote: str, page: int, *, overwrite: bool = False) -> None:
        val = _collapse_ws(value)
        qt = _collapse_ws(quote)
        if not val or not qt:
            return
        if field_name in fields and not overwrite:
            return
        if field_name == "title":
            if _is_dirty_title(val) or _SERIES_LINE_RE.match(val):
                return
            if _KNOWN_PUBLISHER_INLINE_RE.fullmatch(val):
                return
        if field_name in {"author", "translator", "editor", "proofreader_lektor"} and _is_dirty_person(val):
            return
        if not verify_verbatim_evidence(val, qt, page, page_texts):
            return
        fields[field_name] = val
        evidence[field_name] = {"quote": qt, "page": page}

    # 1. Explicit labeled colophon lines across opening pages (highest precision).
    # Splits unwrapped single-line colophons (`Autori: X Përkthyesi: Y ...`) at label boundaries.
    for page in sorted(page_texts.keys()):
        raw_lines = [ln.strip() for ln in page_texts[page].splitlines() if ln.strip()]
        segments: list[str] = []
        for raw_ln in raw_lines:
            for part in _COLOPHON_INLINE_SPLIT_RE.split(raw_ln):
                part_clean = part.strip()
                if part_clean:
                    segments.append(part_clean)

        idx = 0
        while idx < len(segments):
            line = segments[idx]
            if _ISBN_LINE_RE.match(line):
                idx += 1
                continue

            # 1a. Multi-line role prefix (`Përkthyer nga anglishtja` / `Drejtues i kolanës` followed by name on next line)
            matched_prefix = False
            for role_name, prefix_re in _ROLE_PREFIX_ONLY_RE:
                if prefix_re.match(line) and idx + 1 < len(segments):
                    nxt_line = segments[idx + 1].strip().rstrip(".,;")
                    if (
                        nxt_line
                        and not _ISBN_LINE_RE.match(nxt_line)
                        and not _ANY_COLOPHON_LABEL_RE.match(nxt_line)
                        and len(nxt_line) <= 100
                    ):
                        combined_quote = f"{line} {nxt_line}"
                        _record(role_name, nxt_line, combined_quote, page)
                        role_assigned_lines.add(nxt_line.lower())
                        matched_prefix = True
                        idx += 2
                        break
            if matched_prefix:
                continue

            # 1b. Single-line explicit colophon labels
            matched_label = False
            for field_name, pat in _COLOPHON_LABEL_PATTERNS:
                m = pat.match(line)
                if not m:
                    continue
                raw_val = next((g for g in m.groups() if g), "").strip().rstrip(".,;")
                if not raw_val:
                    continue
                if field_name == "year":
                    m_yr = _YEAR_4DIGIT_RE.search(raw_val)
                    if m_yr:
                        _record("year", m_yr.group(1), line, page)
                else:
                    _record(field_name, raw_val, line, page)
                    if field_name in {"translator", "editor", "proofreader_lektor"}:
                        role_assigned_lines.add(raw_val.lower())
                matched_label = True
                break

            # 1c. Inline known publisher detection (e.g. `Dita 2000 - ISP`, `Shtëpia Botuese ...`)
            if not matched_label and "publisher" not in fields:
                m_pub = _KNOWN_PUBLISHER_INLINE_RE.search(line)
                if m_pub:
                    pub_val = m_pub.group(0).strip().rstrip(".,;")
                    _record("publisher", pub_val, line, page)

            # 1d. Standalone / city-comma publication year (e.g. `Tiranë, 2000` or `2000`)
            if "year" not in fields and not _SERIES_LINE_RE.match(line):
                m_city_yr = re.match(
                    r"^(?:Tiran[ëe]|Prishtin[ëe]|Shkup|Shkod[ëe]r|Korç[ëe]|London|New\s+York|Boston|Paris)?\s*[,–-]?\s*(1[5-9]\d{2}|20[0-3]\d)\s*\.?$",
                    line,
                    re.IGNORECASE,
                )
                if m_city_yr:
                    _record("year", m_city_yr.group(1), line, page)

            idx += 1

    # Collect non-author roles so title-page fallback NEVER promotes them to Author.
    non_author_names = {
        fields.get("translator", "").lower(),
        fields.get("editor", "").lower(),
        fields.get("proofreader_lektor", "").lower(),
        fields.get("publisher", "").lower(),
        fields.get("series", "").lower(),
    } | role_assigned_lines
    non_author_names.discard("")

    filename_hints = _parse_filename_hints(source_filename)
    filename_hints_low = [h.lower() for h in filename_hints]

    # 2. Title page heuristic (Pages 1..3, skipping explicit colophon pages).
    if "title" not in fields or "subtitle" not in fields or "author" not in fields:
        for p in sorted(page_blocks.keys()):
            if p > 3:
                break
            blks = page_blocks[p]
            # Skip explicit colophon pages (pages that have multiple labeled colophon lines).
            page_lines = [ln.strip() for ln in page_texts.get(p, "").splitlines() if ln.strip()]
            colophon_line_hits = sum(
                1
                for ln in page_lines
                if _ANY_COLOPHON_LABEL_RE.match(ln)
                or any(r.match(ln) for _, r in _ROLE_PREFIX_ONLY_RE)
            )
            if colophon_line_hits >= 2:
                continue

            # Gather candidate lines with font size info, strictly excluding series/publisher/role lines.
            candidates: list[tuple[str, float]] = []
            for blk in blks:
                fs = float(blk.font_size or 11.0)
                for raw_ln in blk.text.splitlines():
                    ln = raw_ln.strip()
                    if not ln or _is_dirty_title(ln) or _ANY_COLOPHON_LABEL_RE.match(ln):
                        continue
                    if _SERIES_LINE_RE.match(ln):
                        continue
                    if any(r.match(ln) for _, r in _ROLE_PREFIX_ONLY_RE):
                        continue
                    if _KNOWN_PUBLISHER_INLINE_RE.fullmatch(ln):
                        continue
                    if re.fullmatch(r"\d{4}", ln):
                        continue
                    if _SPECIAL_NOTE_HEADING_RE.match(ln) or _SPECIAL_NOTE_INLINE_RE.match(ln):
                        continue
                    if _TOC_HEADING_RE.match(ln):
                        continue
                    # Skip 1-word short OCR garbage (e.g. `Camc`)
                    if len(ln.split()) == 1 and len(ln) <= 5:
                        continue
                    candidates.append((ln, fs))

            if not candidates:
                continue

            # Prefer filename-hinted title if printed verbatim on the title page.
            if "title" not in fields:
                best_idx: int | None = None
                if filename_hints_low:
                    for i, (cand_text, _) in enumerate(candidates):
                        clow = cand_text.lower()
                        if clow in non_author_names:
                            continue
                        if any(clow == h or (len(clow) >= 6 and clow in h) or (len(h) >= 6 and h in clow) for h in filename_hints_low):
                            if not _PROPER_NAME_RE.match(cand_text):
                                best_idx = i
                                break
                if best_idx is None:
                    non_person_indices = [
                        i
                        for i, (ct, _) in enumerate(candidates)
                        if ct.lower() not in non_author_names and not _PROPER_NAME_RE.match(ct)
                    ]
                    if non_person_indices:
                        best_idx = max(non_person_indices, key=lambda i: (candidates[i][1], -i))
                    else:
                        best_idx = max(range(len(candidates)), key=lambda i: (candidates[i][1], -i))

                title_text, title_fs = candidates[best_idx]
                if len(title_text) <= 180 and title_text.lower() not in non_author_names:
                    _record("title", title_text, title_text, p)

                # Subtitle: immediately following line on the same page if not the author name.
                if "title" in fields and "subtitle" not in fields and best_idx + 1 < len(candidates):
                    sub_text, sub_fs = candidates[best_idx + 1]
                    known_author = fields.get("author", "").lower()
                    if (
                        sub_text.lower() != fields["title"].lower()
                        and sub_text.lower() != known_author
                        and sub_text.lower() not in non_author_names
                        and not _PROPER_NAME_RE.match(sub_text)
                        and len(sub_text) <= 200
                        and sub_fs <= title_fs
                    ):
                        _record("subtitle", sub_text, sub_text, p)

            # Fallback Author from title page if not already explicitly labeled on colophon page.
            if "author" not in fields:
                known_title = fields.get("title", "").lower()
                known_sub = fields.get("subtitle", "").lower()
                # First pass: proper name matching filename hint (e.g. `Charles Taylor`)
                if filename_hints_low:
                    for cand_text, _ in candidates:
                        low = cand_text.lower()
                        if low in {known_title, known_sub} or low in non_author_names:
                            continue
                        if _PROPER_NAME_RE.match(cand_text) and not _is_dirty_person(cand_text):
                            if any(low == h or low in h or h in low for h in filename_hints_low):
                                _record("author", cand_text, cand_text, p)
                                break
                # Second pass: first clean proper name not belonging to translator/editor/lektor
                if "author" not in fields:
                    for cand_text, _ in candidates:
                        low = cand_text.lower()
                        if low in {known_title, known_sub} or low in non_author_names:
                            continue
                        if _PROPER_NAME_RE.match(cand_text) and not _is_dirty_person(cand_text):
                            _record("author", cand_text, cand_text, p)
                            break
            if "title" in fields:
                break

    # Safety guard: never allow translator, editor, or proofreader to be duplicated as author.
    if "author" in fields:
        auth_low = fields["author"].lower()
        auth_qt = evidence.get("author", {}).get("quote", "").lower()
        if (
            auth_low in {
                fields.get("translator", "").lower(),
                fields.get("editor", "").lower(),
                fields.get("proofreader_lektor", "").lower(),
            }
            or auth_qt.startswith(("përkth", "shqipër", "translat", "drejtues", "redakt", "lektor"))
        ):
            fields.pop("author", None)
            evidence.pop("author", None)

    # 3. Special front-matter notes (`Parathënie`, `Kushtim`, `Shënim i përkthyesit`, `Preface`, `Dedication`).
    seen_notes: set[tuple[str, int]] = set()
    for page in sorted(page_blocks.keys()):
        blks = page_blocks[page]
        for idx, blk in enumerate(blks):
            lines = [ln.strip() for ln in blk.text.splitlines() if ln.strip()]
            for ln_idx, line in enumerate(lines):
                m_inline = _SPECIAL_NOTE_INLINE_RE.match(line)
                if m_inline:
                    label = _collapse_ws(m_inline.group("label"))
                    body = _collapse_ws(m_inline.group("body"))
                    key = (label.lower(), page)
                    if key not in seen_notes and verify_verbatim_evidence(body, line, page, page_texts):
                        seen_notes.add(key)
                        special_notes.append(
                            {
                                "type": label,
                                "title": label,
                                "text": body,
                                "page": page,
                                "quote": line,
                            }
                        )
                    continue

                m_head = _SPECIAL_NOTE_HEADING_RE.match(line)
                if m_head:
                    label = _collapse_ws(m_head.group("label"))
                    key = (label.lower(), page)
                    if key in seen_notes:
                        continue
                    body_parts: list[str] = []
                    # Remaining lines in same block after heading.
                    if ln_idx + 1 < len(lines):
                        for rest_ln in lines[ln_idx + 1 :]:
                            if _SPECIAL_NOTE_INLINE_RE.match(rest_ln) or _SPECIAL_NOTE_HEADING_RE.match(rest_ln):
                                break
                            body_parts.append(rest_ln)
                    # Following non-heading, non-special-note blocks on same page.
                    for nxt in blks[idx + 1 :]:
                        nxt_txt = nxt.text.strip()
                        if not nxt_txt:
                            continue
                        first_nxt = nxt_txt.splitlines()[0].strip()
                        if (
                            nxt.kind == "heading"
                            or _SPECIAL_NOTE_INLINE_RE.match(first_nxt)
                            or _SPECIAL_NOTE_HEADING_RE.match(first_nxt)
                            or _TOC_HEADING_RE.match(first_nxt)
                        ):
                            break
                        body_parts.append(nxt_txt)
                        if len(" ".join(body_parts)) >= 400:
                            break
                    body = _collapse_ws(" ".join(body_parts))
                    if verify_verbatim_evidence(label, line, page, page_texts):
                        seen_notes.add(key)
                        special_notes.append(
                            {
                                "type": label,
                                "title": label,
                                "text": body,
                                "page": page,
                                "quote": line,
                            }
                        )

    # 4. Expected Table of Contents (`Përmbajtja` / `Contents`) if printed in opening pages.
    for page in sorted(page_texts.keys()):
        lines = [ln.strip() for ln in page_texts[page].splitlines() if ln.strip()]
        in_toc = False
        for line in lines:
            if _TOC_HEADING_RE.match(line):
                in_toc = True
                continue
            if not in_toc:
                continue
            if len(line) > 120:
                break
            entry = _TOC_TRAILING_PAGE_RE.sub("", line).strip()
            if entry and len(entry) >= 2 and entry not in expected_toc:
                expected_toc.append(entry)
        if expected_toc:
            break

    return fields, evidence, special_notes, expected_toc


def _query_ollama_colophon(
    page_texts: dict[int, str],
    ollama_client: OllamaClient,
    source_filename: str = "",
) -> dict[str, Any] | None:
    """Query local Ollama for evidence-quoted JSON metadata from opening pages."""
    if not page_texts:
        return None
    chunks: list[str] = []
    char_budget = 6500
    used = 0
    for p in sorted(page_texts.keys()):
        snippet = f"=== PAGE {p} ===\n{page_texts[p]}"
        if used + len(snippet) > char_budget and chunks:
            break
        chunks.append(snippet)
        used += len(snippet)

    filename_note = ""
    if source_filename:
        filename_note = (
            f"Original filename hint (use ONLY to disambiguate printed title/author; "
            f"quotes MUST still come verbatim from the pages below): {source_filename}\n\n"
        )

    prompt = (
        "Extract book metadata from the opening pages below. "
        "Return a JSON object with keys: title, subtitle, author, translator, editor, "
        "proofreader_lektor, publisher, year, series, genre, description, expected_toc. "
        "Each scalar bibliographic field (title..genre) MUST be an object: "
        "{\"value\": \"...\", \"quote\": \"exact verbatim quote from page\", \"page\": <int>}. "
        "`description` MUST be a grounded 2-3 sentence string in the book's language summarizing the book from the opening pages/TOC. "
        "Leave value and quote empty if not explicitly printed on any page.\n\n"
        + filename_note
        + "\n\n".join(chunks)
    )
    resp = ollama_client.chat_json(prompt, system=_OLLAMA_SYSTEM_PROMPT, timeout=25.0)
    return resp if isinstance(resp, dict) else None


def _apply_verified_ollama_fields(
    ollama_data: dict[str, Any],
    page_texts: dict[int, str],
    fields: dict[str, str],
    evidence: dict[str, dict[str, Any]],
    expected_toc: list[str],
) -> tuple[int, str]:
    """Merge Ollama JSON fields ONLY when each field passes strict verbatim evidence verification.

    Returns ``(verified_count, verified_description)``.
    """
    verified_count = 0
    for key in _EVIDENCED_SCALAR_FIELDS:
        entry = ollama_data.get(key)
        if not isinstance(entry, dict):
            continue
        raw_val = entry.get("value")
        raw_quote = entry.get("quote")
        raw_page = entry.get("page")
        if not isinstance(raw_val, str) or not isinstance(raw_quote, str):
            continue

        val = _collapse_ws(raw_val)
        quote = _collapse_ws(raw_quote)
        if not val or not quote:
            continue

        try:
            page_num = int(raw_page)
        except (TypeError, ValueError):
            continue

        # Normalize year to 4 digits if valid.
        if key == "year":
            m_yr = _YEAR_4DIGIT_RE.search(val)
            if not m_yr:
                continue
            val = m_yr.group(1)

        if key == "title":
            if _is_dirty_title(val) or _SERIES_LINE_RE.match(val) or _KNOWN_PUBLISHER_INLINE_RE.fullmatch(val):
                continue
        if key in {"author", "translator", "editor", "proofreader_lektor"} and _is_dirty_person(val):
            continue

        # STRICT EVIDENCE RULE: reject & ignore anything not verbatim on page_texts[page_num].
        if not verify_verbatim_evidence(val, quote, page_num, page_texts):
            continue

        # Guard: never overwrite Author with Translator/Editor/Lektor or confuse roles.
        if key == "author":
            if val.lower() in {
                fields.get("translator", "").lower(),
                fields.get("editor", "").lower(),
                fields.get("proofreader_lektor", "").lower(),
            }:
                continue
            if re.match(r"^(?:Përkth|Shqipër|Translat|Drejtues|Redakt|Lektor)", quote, re.IGNORECASE):
                continue
        if key == "translator":
            if "author" in fields and val.lower() == fields["author"].lower():
                continue
            if re.match(r"^(?:Autor|Shkroi|Author|Written)", quote, re.IGNORECASE):
                continue

        if key not in fields:
            fields[key] = val
            evidence[key] = {"quote": quote, "page": page_num}
            verified_count += 1

    # Verify optional expected_toc entries against opening pages as well.
    raw_toc = ollama_data.get("expected_toc")
    if isinstance(raw_toc, list) and not expected_toc:
        all_pages_low = "\n".join(page_texts.values()).lower()
        for item in raw_toc:
            if not isinstance(item, str):
                continue
            cleaned = _collapse_ws(item)
            if cleaned and cleaned.lower() in all_pages_low and cleaned not in expected_toc:
                expected_toc.append(cleaned)

    # Extract grounded description string if present and clean.
    description = ""
    raw_desc = ollama_data.get("description")
    if isinstance(raw_desc, str):
        desc_clean = _collapse_ws(raw_desc)
        if 25 <= len(desc_clean) <= 700 and not desc_clean.startswith("{"):
            description = desc_clean
            verified_count += 1

    return verified_count, description


def _build_fallback_description(
    fields: dict[str, str],
    page_texts: dict[int, str],
    expected_toc: list[str],
    lang: str,
) -> str:
    """Synthesize a crisp, grounded 2-sentence description from verified colophon & opening text."""
    title = fields.get("title", "")
    author = fields.get("author", "")
    translator = fields.get("translator", "")
    series = fields.get("series", "")
    publisher = fields.get("publisher", "")
    year = fields.get("year", "")

    if not title and not author and not page_texts:
        return ""

    is_sq = (lang or "sq").lower().startswith("sq")
    sentences: list[str] = []

    if is_sq:
        head = f"«{title}»" if title else "Ky botim"
        if author:
            head += f" nga {author}"
        if translator:
            head += f", përkthyer nga {translator}"
        if publisher and year:
            head += f" ({publisher}, {year})."
        elif publisher:
            head += f" ({publisher})."
        elif year:
            head += f" ({year})."
        else:
            head += "."
        sentences.append(head)
        if series:
            sentences.append(f"Botuar në kuadër të serisë «{series}».")
        elif expected_toc:
            sample = ", ".join(expected_toc[:3])
            sentences.append(f"Përfshin kapitujt: {sample}.")
    else:
        head = f"“{title}”" if title else "This volume"
        if author:
            head += f" by {author}"
        if translator:
            head += f", translated by {translator}"
        if publisher and year:
            head += f" ({publisher}, {year})."
        elif publisher:
            head += f" ({publisher})."
        elif year:
            head += f" ({year})."
        else:
            head += "."
        sentences.append(head)
        if series:
            sentences.append(f"Published in the series “{series}”.")
        elif expected_toc:
            sample = ", ".join(expected_toc[:3])
            sentences.append(f"Includes sections such as {sample}.")

    # Append first genuine prose sentence from opening pages if we only have 1 sentence so far.
    if len(sentences) < 2 and page_texts:
        for p in sorted(page_texts.keys()):
            for line in page_texts[p].splitlines():
                ln = _collapse_ws(line)
                if len(ln) >= 60 and not _ANY_COLOPHON_LABEL_RE.match(ln) and not _SERIES_LINE_RE.match(ln):
                    snippet = ln[:220].rstrip(" ,;:-")
                    if not snippet.endswith((".", "!", "?")):
                        snippet += "…"
                    sentences.append(snippet)
                    break
            if len(sentences) >= 2:
                break

    return _collapse_ws(" ".join(sentences[:3]))


def comprehend_book(
    ir: DocumentIR,
    ollama_client: OllamaClient | None = None,
    use_ollama: bool = True,
) -> BookIntelligence:
    """Layer 0: Extract evidence-quoted BookIntelligence & colophon from pages `1..10`.

    Combines deterministic bilingual Albanian/English colophon parsing with optional
    local Ollama JSON extraction. Every scalar field is verified verbatim against the
    opening page texts; hallucinated or unquoted fields are strictly rejected.
    Syncs verified results onto `ir.colophon`, `ir.metadata`, and `ir.ai_audit`.
    """
    page_texts, page_blocks = _collect_opening_pages(ir, max_pages=MAX_OPENING_PAGES)
    source_filename = ir.metadata.source_filename or ""

    fields, evidence, special_notes, expected_toc = _extract_deterministic_colophon(
        page_texts, page_blocks, source_filename=source_filename
    )

    comprehension_engine = "heuristics"
    ollama_description = ""

    if use_ollama and page_texts:
        client = ollama_client
        should_query = False
        if client is not None:
            should_query = True
        else:
            client = OllamaClient()
            should_query = client.is_available()

        if should_query and client is not None:
            ollama_data = _query_ollama_colophon(
                page_texts, client, source_filename=source_filename
            )
            if isinstance(ollama_data, dict):
                verified_cnt, ollama_description = _apply_verified_ollama_fields(
                    ollama_data, page_texts, fields, evidence, expected_toc
                )
                model_label = getattr(client, "model", "") or "ollama"
                if verified_cnt > 0 or ollama_data:
                    comprehension_engine = f"ollama:{model_label}"

    combined_sample = "\n".join(b.text for b in ir.blocks[:100] if b.text)
    detected_lang = detect_language(combined_sample) if combined_sample.strip() else (ir.metadata.language or "sq")

    final_description = ollama_description or _build_fallback_description(
        fields, page_texts, expected_toc, detected_lang
    )

    intel = BookIntelligence(
        title=fields.get("title", ""),
        subtitle=fields.get("subtitle", ""),
        author=fields.get("author", ""),
        translator=fields.get("translator", ""),
        editor=fields.get("editor", ""),
        proofreader_lektor=fields.get("proofreader_lektor", ""),
        publisher=fields.get("publisher", ""),
        year=fields.get("year", ""),
        series=_normalize_series_casing(fields.get("series", "")),
        language=detected_lang,
        genre=fields.get("genre", ""),
        description=final_description,
        special_notes=special_notes,
        expected_toc=expected_toc,
        evidence=evidence,
    )

    # Sync verified BookIntelligence onto IR colophon, metadata, and AI audit trail.
    ir.colophon = intel

    if intel.title:
        ir.metadata.title = intel.title
    elif _is_dirty_title(ir.metadata.title):
        ir.metadata.title = ""

    if intel.subtitle:
        ir.metadata.subtitle = intel.subtitle

    if intel.author:
        ir.metadata.author = intel.author
    elif _is_dirty_person(ir.metadata.author):
        ir.metadata.author = ""

    if intel.translator:
        ir.metadata.translator = intel.translator
    if intel.editor:
        ir.metadata.editor = intel.editor
    if intel.proofreader_lektor:
        ir.metadata.proofreader = intel.proofreader_lektor
    if intel.publisher:
        ir.metadata.publisher = intel.publisher
    if intel.year:
        ir.metadata.year = intel.year
    if intel.series:
        ir.metadata.series = intel.series
    if intel.description:
        ir.metadata.description = intel.description
    if intel.language:
        ir.metadata.language = intel.language

    ir.ai_audit.comprehension_engine = comprehension_engine
    ir.ai_audit.colophon_fields = {
        k: v
        for k, v in {
            "title": intel.title,
            "subtitle": intel.subtitle,
            "author": intel.author,
            "translator": intel.translator,
            "editor": intel.editor,
            "proofreader_lektor": intel.proofreader_lektor,
            "publisher": intel.publisher,
            "year": intel.year,
            "series": intel.series,
            "language": intel.language,
            "genre": intel.genre,
            "description": intel.description,
            "special_notes": intel.special_notes,
            "expected_toc": intel.expected_toc,
        }.items()
        if v
    }
    ir.ai_audit.colophon_evidence = dict(intel.evidence)

    return intel


__all__ = [
    "MAX_OPENING_PAGES",
    "comprehend_book",
    "verify_verbatim_evidence",
]
