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

# Explicit bilingual colophon label regexes (checked in strict order so Translator != Author).
_COLOPHON_LABEL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "translator",
        re.compile(
            r"^(?:Përkthyesi|Përkthyes|Përktheu|Përkthyer\s+nga|Shqipëroi|Shqipëruar\s+nga"
            r"|Translator|Translated\s+by)\s*[:—–-]\s*(.+)$",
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
        "editor",
        re.compile(
            r"^(?:Redaktori|Redaktor|Redaktoi|Redaktuar\s+nga|Botues\s+shkencor"
            r"|Editor|Edited\s+by)\s*[:—–-]\s*(.+)$",
            re.IGNORECASE,
        ),
    ),
    (
        "proofreader_lektor",
        re.compile(
            r"^(?:Lektori|Lektor|Lektoroi|Korrektori|Korrektor|Korrektura"
            r"|Proofreader|Copy-?editor)\s*[:—–-]\s*(.+)$",
            re.IGNORECASE,
        ),
    ),
    (
        "publisher",
        re.compile(
            r"^(?:Botuesi|Botues|Shtëpia\s+Botuese|Shtepia\s+Botuese|Botimet"
            r"|Publisher|Published\s+by)\s*[:—–-]\s*(.+)$",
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
    "genre",
)

_OLLAMA_SYSTEM_PROMPT = (
    "You are a strict archival librarian extracting bibliographic metadata from opening pages of a book. "
    "NEVER guess or use outside memory. Extract ONLY facts explicitly printed in the provided page texts. "
    "Every field MUST include an exact verbatim `quote` copied character-for-character from that page and its integer `page` number. "
    "If a field is not explicitly printed in the pages, return empty string for `value` and `quote`. "
    "Never confuse Përkthyesi (translator) with Autori (author). Never use 'Të dhënat e botimit' as title. "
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


def _extract_deterministic_colophon(
    page_texts: dict[int, str],
    page_blocks: dict[int, list[TextBlock]],
) -> tuple[dict[str, str], dict[str, dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Deterministic bilingual Albanian/English colophon, title-page, special-notes, and TOC extractor."""
    fields: dict[str, str] = {}
    evidence: dict[str, dict[str, Any]] = {}
    special_notes: list[dict[str, Any]] = []
    expected_toc: list[str] = []

    def _record(field_name: str, value: str, quote: str, page: int, *, overwrite: bool = False) -> None:
        val = _collapse_ws(value)
        qt = _collapse_ws(quote)
        if not val or not qt:
            return
        if field_name in fields and not overwrite:
            return
        if field_name == "title" and _is_dirty_title(val):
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

        for line in segments:
            if _ISBN_LINE_RE.match(line):
                continue
            for field_name, pat in _COLOPHON_LABEL_PATTERNS:
                m = pat.match(line)
                if not m:
                    continue
                raw_val = m.group(1).strip().rstrip(".,;")
                if field_name == "year":
                    m_yr = _YEAR_4DIGIT_RE.search(raw_val)
                    if m_yr:
                        _record("year", m_yr.group(1), line, page)
                else:
                    _record(field_name, raw_val, line, page)
                break

    # 2. Title page heuristic (Page 1, or earliest non-colophon opening page).
    if "title" not in fields or "subtitle" not in fields or "author" not in fields:
        for p in sorted(page_blocks.keys()):
            if p > 3:
                break
            blks = page_blocks[p]
            # Skip explicit colophon pages (pages that have multiple labeled colophon lines).
            page_lines = [ln.strip() for ln in page_texts.get(p, "").splitlines() if ln.strip()]
            colophon_line_hits = sum(1 for ln in page_lines if _ANY_COLOPHON_LABEL_RE.match(ln))
            if colophon_line_hits >= 2:
                continue

            # Gather candidate lines with font size info.
            candidates: list[tuple[str, float]] = []
            for blk in blks:
                fs = float(blk.font_size or 11.0)
                for raw_ln in blk.text.splitlines():
                    ln = raw_ln.strip()
                    if not ln or _is_dirty_title(ln) or _ANY_COLOPHON_LABEL_RE.match(ln):
                        continue
                    if _SPECIAL_NOTE_HEADING_RE.match(ln) or _SPECIAL_NOTE_INLINE_RE.match(ln):
                        continue
                    if _TOC_HEADING_RE.match(ln):
                        continue
                    candidates.append((ln, fs))

            if not candidates:
                continue

            # Largest font candidate on title page -> Title.
            if "title" not in fields:
                best_idx = max(range(len(candidates)), key=lambda i: (candidates[i][1], -i))
                title_text, title_fs = candidates[best_idx]
                if len(title_text) <= 180 and not _PROPER_NAME_RE.match(title_text):
                    _record("title", title_text, title_text, p)
                elif len(title_text) <= 180:
                    _record("title", title_text, title_text, p)

                # Subtitle: immediately following line on the same page if not the author name.
                if "title" in fields and "subtitle" not in fields and best_idx + 1 < len(candidates):
                    sub_text, sub_fs = candidates[best_idx + 1]
                    known_author = fields.get("author", "").lower()
                    if (
                        sub_text.lower() != fields["title"].lower()
                        and sub_text.lower() != known_author
                        and not _PROPER_NAME_RE.match(sub_text)
                        and len(sub_text) <= 200
                        and sub_fs <= title_fs
                    ):
                        _record("subtitle", sub_text, sub_text, p)

            # Fallback Author from title page if not already explicitly labeled on colophon page.
            if "author" not in fields:
                known_translator = fields.get("translator", "").lower()
                known_title = fields.get("title", "").lower()
                known_sub = fields.get("subtitle", "").lower()
                for cand_text, _ in candidates:
                    low = cand_text.lower()
                    if low in {known_title, known_sub, known_translator}:
                        continue
                    if _PROPER_NAME_RE.match(cand_text) and not _is_dirty_person(cand_text):
                        _record("author", cand_text, cand_text, p)
                        break
            if "title" in fields:
                break

    # Safety guard: never allow translator to be duplicated as author.
    if (
        "author" in fields
        and "translator" in fields
        and fields["author"].lower() == fields["translator"].lower()
        and evidence.get("author", {}).get("quote", "").lower().startswith(("përkth", "shqipër", "translat"))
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

    prompt = (
        "Extract book metadata from the opening pages below. "
        "Return a JSON object with keys: title, subtitle, author, translator, editor, "
        "proofreader_lektor, publisher, year, genre, expected_toc. "
        "Each scalar field MUST be an object: {\"value\": \"...\", \"quote\": \"exact verbatim quote from page\", \"page\": <int>}. "
        "Leave value and quote empty if not explicitly printed on any page.\n\n"
        + "\n\n".join(chunks)
    )
    resp = ollama_client.chat_json(prompt, system=_OLLAMA_SYSTEM_PROMPT, timeout=20.0)
    return resp if isinstance(resp, dict) else None


def _apply_verified_ollama_fields(
    ollama_data: dict[str, Any],
    page_texts: dict[int, str],
    fields: dict[str, str],
    evidence: dict[str, dict[str, Any]],
    expected_toc: list[str],
) -> None:
    """Merge Ollama JSON fields ONLY when each field passes strict verbatim evidence verification."""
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

        if key == "title" and _is_dirty_title(val):
            continue
        if key in {"author", "translator", "editor", "proofreader_lektor"} and _is_dirty_person(val):
            continue

        # STRICT EVIDENCE RULE: reject & ignore anything not verbatim on page_texts[page_num].
        if not verify_verbatim_evidence(val, quote, page_num, page_texts):
            continue

        # Guard: never overwrite Author with Translator or confuse them.
        if key == "author":
            if "translator" in fields and val.lower() == fields["translator"].lower():
                continue
            if re.match(r"^(?:Përkth|Shqipër|Translat)", quote, re.IGNORECASE):
                continue
        if key == "translator":
            if "author" in fields and val.lower() == fields["author"].lower():
                continue
            if re.match(r"^(?:Autor|Shkroi|Author|Written)", quote, re.IGNORECASE):
                continue

        if key not in fields:
            fields[key] = val
            evidence[key] = {"quote": quote, "page": page_num}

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

    fields, evidence, special_notes, expected_toc = _extract_deterministic_colophon(
        page_texts, page_blocks
    )

    if use_ollama and page_texts:
        client = ollama_client
        should_query = False
        if client is not None:
            should_query = True
        else:
            client = OllamaClient()
            should_query = client.is_available()

        if should_query and client is not None:
            ollama_data = _query_ollama_colophon(page_texts, client)
            if isinstance(ollama_data, dict):
                _apply_verified_ollama_fields(
                    ollama_data, page_texts, fields, evidence, expected_toc
                )

    combined_sample = "\n".join(b.text for b in ir.blocks[:100] if b.text)
    detected_lang = detect_language(combined_sample) if combined_sample.strip() else (ir.metadata.language or "sq")

    intel = BookIntelligence(
        title=fields.get("title", ""),
        subtitle=fields.get("subtitle", ""),
        author=fields.get("author", ""),
        translator=fields.get("translator", ""),
        editor=fields.get("editor", ""),
        proofreader_lektor=fields.get("proofreader_lektor", ""),
        publisher=fields.get("publisher", ""),
        year=fields.get("year", ""),
        language=detected_lang,
        genre=fields.get("genre", ""),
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
    if intel.language:
        ir.metadata.language = intel.language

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
            "language": intel.language,
            "genre": intel.genre,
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
