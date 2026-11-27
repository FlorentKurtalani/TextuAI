"""AI Smart Rename & Author/Title Metadata Extraction for TextuAI.

Three-tier extraction pipeline:
  - Tier 1 (Deterministic Metadata): clean `ir.metadata.author` & `ir.metadata.title`.
  - Tier 2 (Deterministic Content): scans the opening ~15 blocks for headings,
    bilingual Albanian/English author attributions, title-page layouts, and clean filenames.
  - Tier 3 (Optional MLX Fallback): invoked only when explicitly requested, the source
    filename stem is messy, author/title is still missing, and the local MLX model is
    downloaded. Strictly non-breaking and UTF-8 NFC / Albanian diacritic safe.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from backend.ir import DocumentIR, detect_language, normalize_text

logger = logging.getLogger(__name__)

# Matches messy scanner, camera, generic, pure-digit, and UUID filename stems.
MESSY_FILENAME_RE: re.Pattern[str] = re.compile(
    r"^(?:"
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|[0-9a-f]{32}"
    r"|\d+(?:[_\-\s.]+\d+)*"
    r"|(?:scan(?:ned)?|img|image|dscn?|pxl|dcim|document|doc|untitled|pa[_\-\s]?titull|"
    r"download(?:ed)?|book|ebook|libri|file|capture|photo|screenshot|screen[_\-\s]?shot|"
    r"camscanner|cam[_\-\s]?scan(?:ner)?|whatsapp[_\-\s]?image|pdf|output|export|"
    r"converted|temp|tmp|draft|new[_\-\s]?(?:doc(?:ument)?|file)|copy)"
    r"(?:[_\-\s.]*(?:doc(?:ument)?|file|page|pg|copy|final|of|v?\d+|\(\d+\)|\d+))*"
    r")$",
    re.IGNORECASE,
)

_KNOWN_DOC_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".epub",
        ".mobi",
        ".azw",
        ".azw3",
        ".rtf",
        ".txt",
        ".md",
        ".markdown",
        ".fdx",
        ".docx",
        ".doc",
        ".png",
        ".jpg",
        ".jpeg",
        ".heic",
        ".tiff",
        ".tif",
        ".webp",
    }
)

_GENERIC_META_VALUES: frozenset[str] = frozenset(
    {
        "unknown",
        "unknown author",
        "anonymous",
        "admin",
        "administrator",
        "user",
        "owner",
        "author",
        "title",
        "untitled",
        "untitled document",
        "document",
        "macintosh",
        "macbook",
        "pages",
        "word",
        "microsoft word",
        "adobe",
        "adobe indesign",
        "calibre",
        "latex",
        "i panjohur",
        "autor i panjohur",
        "pa titull",
        "pa autor",
        "none",
        "n/a",
        "na",
    }
)

_BOILERPLATE_HEADING_RE = re.compile(
    r"^(?:"
    r"table\s+of\s+contents|contents|përmbajtja|pasqyra\s+e\s+lëndës|"
    r"index|treguesi|copyright|all\s+rights\s+reserved|të\s+gjitha\s+të\s+drejtat|"
    r"acknowledgements?|acknowledgments?|falënderime|dedication|kushtim|"
    r"bibliography|bibliografia|references|referenca|notes|shënime|"
    r"isbn\b.*|issn\b.*"
    r")$",
    re.IGNORECASE,
)

_STRUCTURAL_SECTION_RE = re.compile(
    r"^(?:"
    r"(?:chapter|kapitulli|pjesa|part|section|seksioni|libri|book|akti|act|skena|scene)\s+"
    r"(?:[ivxlcdm]+|\d+|i\s+parë|e\s+parë|i\s+dytë|e\s+dytë|one|first|two|second)\b.*|"
    r"parathënie|preface|foreword|introduction|hyrje|prologu?|epilogu?|afterword|"
    r"botimi\s+.*|edition\s+.*|first\s+edition|second\s+edition"
    r")$",
    re.IGNORECASE,
)

_EXPLICIT_AUTHOR_LABEL_RE = re.compile(
    r"^(?:author|authors|autori|autorët|autor)\s*[:\-–—]\s*(.+)$",
    re.IGNORECASE,
)

_BYLINE_AUTHOR_RE = re.compile(
    r"^(?:written\s+by|authored\s+by|edited\s+by|translated\s+by|by|"
    r"shkruar\s+nga|përgatitur\s+nga|përkthyer\s+nga|nga)\s*[:\-–—]?\s+(.+)$",
    re.IGNORECASE,
)

_COPYRIGHT_AUTHOR_RE = re.compile(
    r"^(?:copyright\s*)?(?:©|\(c\))\s*(?:\d{4}(?:\s*[-–—]\s*\d{4})?\s+)?(?:by\s+|nga\s+)?(.+)$",
    re.IGNORECASE,
)

_APP_PREFIX_RE = re.compile(
    r"^(?:microsoft\s+word|libreoffice|google\s+docs|pages)\s*[-–—:]\s*",
    re.IGNORECASE,
)

_SEPARATOR_SPLIT_RE = re.compile(r"\s+(?:—|–|-)\s+")
_FS_HAZARD_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f\x7f]+')
_WS_RE = re.compile(r"\s+")

_NON_NAME_LEADING_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "then",
        "now",
        "when",
        "where",
        "while",
        "all",
        "every",
        "some",
        "many",
        "most",
        "his",
        "her",
        "their",
        "our",
        "your",
        "its",
        "në",
        "të",
        "një",
        "ky",
        "kjo",
        "këta",
        "këto",
        "ai",
        "ajo",
        "këtë",
        "atë",
        "çdo",
        "disa",
        "shumë",
        "për",
        "me",
        "pa",
        "nga",
        "dhe",
    }
)

_TITLE_INDICATOR_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "of",
        "and",
        "in",
        "to",
        "for",
        "with",
        "on",
        "from",
        "about",
        "guide",
        "manual",
        "handbook",
        "introduction",
        "history",
        "story",
        "chronicle",
        "essays",
        "poems",
        "novel",
        "book",
        "notes",
        "report",
        "study",
        "theory",
        "principles",
        "elements",
        "art",
        "design",
        "architecture",
        "systems",
        "system",
        "clean",
        "modern",
        "practical",
        "complete",
        "essential",
        "digital",
        "classic",
        "selected",
        "collected",
        "edition",
        "volume",
        "part",
        "chapter",
        "historia",
        "kronikë",
        "kështjella",
        "gjenerali",
        "roman",
        "poezi",
        "tregime",
        "ese",
        "studim",
        "udhëzues",
        "manuali",
        "hyrje",
        "arkitektura",
        "kujtime",
        "ditar",
        "letra",
        "dhe",
        "për",
        "në",
        "të",
        "së",
        "i",
        "e",
        "një",
    }
)

_NAME_PARTICLES: frozenset[str] = frozenset(
    {
        "de",
        "del",
        "della",
        "di",
        "da",
        "van",
        "von",
        "der",
        "den",
        "la",
        "le",
        "du",
        "des",
        "st.",
        "al",
        "el",
        "bin",
        "ibn",
    }
)

_NAME_SUFFIXES: frozenset[str] = frozenset(
    {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "v", "phd", "ph.d.", "md", "m.d."}
)

_INITIAL_RE = re.compile(r"^[A-ZÀ-ÖØ-ÞËÇ]\.$")
_NAME_TOKEN_RE = re.compile(r"^[A-ZÀ-ÖØ-ÞËÇ][a-zà-öø-ÿëç'’-]*\.?$")
_ALLCAPS_TOKEN_RE = re.compile(r"^[A-ZÀ-ÖØ-ÞËÇ][A-ZÀ-ÖØ-ÞËÇ'’-]*\.?$")


def is_messy_stem(stem: str) -> bool:
    """Return True if a filename stem looks generic, scanned, camera-generated, numeric, or UUID."""
    cleaned = normalize_text(stem).strip()
    if not cleaned:
        return True

    # Strip a trailing known extension if caller passed a full filename.
    lower = cleaned.lower()
    for ext in _KNOWN_DOC_EXTENSIONS:
        if lower.endswith(ext) and len(cleaned) > len(ext):
            cleaned = cleaned[: -len(ext)].strip()
            break

    if len(cleaned) < 2:
        return True
    if not any(ch.isalnum() for ch in cleaned):
        return True
    if cleaned.lower() in _GENERIC_META_VALUES:
        return True
    return bool(MESSY_FILENAME_RE.match(cleaned))


def sanitize_filename_part(text: str) -> str:
    """Strip filesystem hazards and collapse whitespace while preserving Unicode & Albanian ë/ç/Ë/Ç."""
    nfc = normalize_text(text)
    if not nfc:
        return ""
    cleaned = _FS_HAZARD_RE.sub(" ", nfc)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    # Avoid hidden-file leading dots and stray trailing spaces/dots.
    cleaned = cleaned.lstrip(".").strip()
    if len(cleaned) > 140:
        cut = cleaned[:140].rsplit(" ", 1)[0].strip()
        cleaned = cut if len(cut) >= 40 else cleaned[:140].strip()
    return normalize_text(cleaned)


def _clean_candidate(text: str) -> str:
    """Normalize and strip wrapping punctuation from a candidate title or author string."""
    nfc = normalize_text(text)
    if not nfc:
        return ""
    s = _WS_RE.sub(" ", nfc).strip()
    # Strip wrapping quotes/brackets/dashes repeatedly.
    while s and s[0] in "-–—:;,|/*_•·\"'«»“”`":
        s = s[1:].strip()
    while s and s[-1] in "-–—:;,|/*_•·\"'«»“”`":
        s = s[:-1].strip()
    # Strip trailing period unless it ends a single-letter initial (e.g. "J. K.") or "Jr.".
    if s.endswith(".") and not re.search(r"(?:\b[A-Za-zÀ-ÖØ-öø-ÿËëÇç]|\b(?:Jr|Sr|Dr|St))\.$", s):
        s = s[:-1].strip()
    return normalize_text(s)


def _normalize_allcaps_if_needed(text: str) -> str:
    """Convert pure ALL-CAPS author names to clean Title Case while preserving Albanian Ë/Ç."""
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) >= 4 and all(ch.isupper() for ch in letters):
        parts: list[str] = []
        for idx, tok in enumerate(text.split()):
            low = tok.lower()
            if idx > 0 and low in _NAME_PARTICLES:
                parts.append(low)
            elif _INITIAL_RE.match(tok):
                parts.append(tok)
            else:
                parts.append(tok.title())
        return normalize_text(" ".join(parts))
    return text


def _is_generic_value(text: str) -> bool:
    cleaned = _clean_candidate(text)
    if not cleaned:
        return True
    low = cleaned.casefold()
    if low in _GENERIC_META_VALUES:
        return True
    if _BOILERPLATE_HEADING_RE.match(cleaned):
        return True
    return is_messy_stem(cleaned)


def _looks_like_person_name(text: str) -> bool:
    """Heuristic check for whether a short string looks cleanly like an author name."""
    cleaned = _clean_candidate(text)
    if not cleaned or len(cleaned) < 3 or len(cleaned) > 64:
        return False
    if any(ch.isdigit() for ch in cleaned):
        return False
    if any(ch in cleaned for ch in ("?", "!", ";", ":", "/", "\\", "(", ")", "[", "]", "{", "}")):
        return False
    if _BOILERPLATE_HEADING_RE.match(cleaned) or _STRUCTURAL_SECTION_RE.match(cleaned):
        return False

    # Support "Author One & Author Two" or "Author One, Author Two" lightly by checking primary segment.
    primary = re.split(r"\s+(?:&|and|dhe)\s+", cleaned, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    tokens = primary.split()
    if not (2 <= len(tokens) <= 4):
        return False

    first_low = tokens[0].casefold()
    if first_low in _NON_NAME_LEADING_WORDS:
        return False

    # Reject if majority of tokens are clear book-title indicator words.
    title_hits = sum(1 for tok in tokens if tok.casefold().rstrip(".") in _TITLE_INDICATOR_WORDS)
    if title_hits >= 2 or (len(tokens) == 2 and title_hits >= 1):
        return False

    valid_tokens = 0
    for idx, tok in enumerate(tokens):
        low = tok.casefold()
        if idx > 0 and low in _NAME_PARTICLES:
            valid_tokens += 1
        elif idx == len(tokens) - 1 and low in _NAME_SUFFIXES:
            valid_tokens += 1
        elif _INITIAL_RE.match(tok) or _NAME_TOKEN_RE.match(tok) or _ALLCAPS_TOKEN_RE.match(tok):
            valid_tokens += 1
        else:
            return False

    return valid_tokens == len(tokens)


def _extract_byline_author(text: str) -> str:
    """Extract an author name from an explicit label or bilingual 'By / Nga' attribution line."""
    line = _WS_RE.sub(" ", normalize_text(text)).strip()
    if not line or len(line) > 100 or "\n" in text.strip():
        return ""

    # Explicit metadata labels ("Author: ...", "Autori: ...")
    m_label = _EXPLICIT_AUTHOR_LABEL_RE.match(line)
    if m_label:
        cand = _clean_candidate(m_label.group(1))
        if cand and len(cand.split()) <= 6 and not _is_generic_value(cand):
            return _normalize_allcaps_if_needed(cand)
        return ""

    # Narrative-safe bylines ("By ...", "Nga ...", "Shkruar nga ...", "Written by ...")
    m_by = _BYLINE_AUTHOR_RE.match(line)
    if m_by:
        cand = _clean_candidate(m_by.group(1))
        if not cand or _is_generic_value(cand):
            return ""
        words = cand.split()
        if not (1 <= len(words) <= 6):
            return ""
        # Guard against prose sentences starting with "By the time..." or "Nga dritarja..."
        if words[0].casefold() in _NON_NAME_LEADING_WORDS:
            return ""
        if line.rstrip().endswith(("!", "?")):
            return ""
        if line.rstrip().endswith(".") and not re.search(
            r"(?:\b[A-Za-zÀ-ÖØ-öø-ÿËëÇç]|\b(?:Jr|Sr|Dr|St))\.$", line.rstrip()
        ):
            return ""
        # For bare "By X" / "Nga X" require name-like casing on most tokens.
        is_bare = re.match(r"^(?:by|nga)\b", line, re.IGNORECASE) is not None
        if is_bare:
            if len(words) == 1:
                if not (_NAME_TOKEN_RE.match(words[0]) or _ALLCAPS_TOKEN_RE.match(words[0])):
                    return ""
            elif not _looks_like_person_name(cand):
                return ""
        return _normalize_allcaps_if_needed(cand)

    return ""


def _try_split_author_title(
    text: str,
    existing_author: str,
    existing_title: str,
) -> tuple[str, str]:
    """Attempt to split `Author — Title` or `Title — Author` when unambiguous."""
    cleaned = _clean_candidate(text)
    if not cleaned or len(cleaned) > 130:
        return existing_author, existing_title

    parts = _SEPARATOR_SPLIT_RE.split(cleaned, maxsplit=1)
    if len(parts) != 2:
        return existing_author, existing_title

    left = _clean_candidate(parts[0])
    right = _clean_candidate(parts[1])
    if not left or not right or _is_generic_value(left) or _is_generic_value(right):
        return existing_author, existing_title

    if existing_title and left.casefold() == existing_title.casefold() and not existing_author:
        if _looks_like_person_name(right):
            return _normalize_allcaps_if_needed(right), existing_title
    if existing_title and right.casefold() == existing_title.casefold() and not existing_author:
        if _looks_like_person_name(left):
            return _normalize_allcaps_if_needed(left), existing_title
    if existing_author and left.casefold() == existing_author.casefold() and not existing_title:
        return existing_author, right
    if existing_author and right.casefold() == existing_author.casefold() and not existing_title:
        return existing_author, left

    left_is_name = _looks_like_person_name(left)
    right_is_name = _looks_like_person_name(right)

    if left_is_name and not right_is_name:
        return (
            existing_author or _normalize_allcaps_if_needed(left),
            existing_title or right,
        )
    if right_is_name and not left_is_name:
        return (
            existing_author or _normalize_allcaps_if_needed(right),
            existing_title or left,
        )
    return existing_author, existing_title


def _clean_metadata_title(raw_title: str, source_stem: str) -> str:
    """Clean document metadata title, stripping office prefixes and rejecting messy stems."""
    s = _clean_candidate(raw_title)
    if not s:
        return ""
    s = _APP_PREFIX_RE.sub("", s).strip()
    # Strip trailing file extension if metadata copied the filename (e.g. "Kështjella.docx")
    low = s.lower()
    for ext in _KNOWN_DOC_EXTENSIONS:
        if low.endswith(ext) and len(s) > len(ext):
            s = s[: -len(ext)].strip()
            break
    s = _clean_candidate(s)
    if not s or _is_generic_value(s):
        return ""
    if source_stem and is_messy_stem(source_stem) and s.casefold() == source_stem.casefold():
        return ""
    return s


def _mlx_extract_fallback(
    ir: DocumentIR,
    existing_author: str,
    existing_title: str,
) -> tuple[str, str]:
    """Optional Tier 3 fallback gated on local MLX availability & downloaded model.

    Strictly non-breaking: never crashes if MLX is unavailable and never alters
    Albanian diacritics (ë, ç, Ë, Ç). Note that OCR-only VLMs (e.g. GLM-OCR,
    PaddleOCR-VL) do not support text-only chat extraction, so we perform a safe
    extended structural pass over opening & colophon blocks instead of invoking an
    incompatible prompt.
    """
    author = existing_author
    title = existing_title
    try:
        from backend.ocr.mlx_ocr import model_manager

        if not model_manager.is_mlx_available():
            return author, title
        if not model_manager.is_model_downloaded(model_manager.active_model_id):
            return author, title
    except Exception:
        logger.debug("Tier 3 MLX fallback skipped (MLX unavailable)", exc_info=True)
        return author, title

    try:
        # Extended scan over the first 30 non-empty blocks (copyright/colophon/title page).
        non_empty = [b for b in ir.blocks if b.text and b.text.strip()][:30]
        for blk in non_empty:
            raw = normalize_text(blk.text).strip()
            if not raw:
                continue
            first_line = raw.splitlines()[0].strip()

            if not author:
                m_copy = _COPYRIGHT_AUTHOR_RE.match(first_line)
                if m_copy:
                    cand = _clean_candidate(m_copy.group(1))
                    # Strip trailing rights boilerplate after punctuation.
                    cand = re.split(
                        r"\s*(?:\.|,|;|all\s+rights|të\s+gjitha)",
                        cand,
                        maxsplit=1,
                        flags=re.IGNORECASE,
                    )[0].strip()
                    if _looks_like_person_name(cand):
                        author = _normalize_allcaps_if_needed(cand)

            if not title and len(first_line) <= 110 and not _is_generic_value(first_line):
                if (
                    not _BOILERPLATE_HEADING_RE.match(first_line)
                    and not _STRUCTURAL_SECTION_RE.match(first_line)
                    and not _looks_like_person_name(first_line)
                    and not first_line.endswith((".", "!", "?"))
                ):
                    title = _clean_candidate(first_line)

            if author and title:
                break
    except Exception:
        logger.debug("Tier 3 MLX fallback encountered a non-fatal error", exc_info=True)

    return normalize_text(author), normalize_text(title)


def extract_author_title(
    ir: DocumentIR,
    source_filename: str = "",
    *,
    use_mlx_fallback: bool = False,
) -> tuple[str, str]:
    """Extract clean `(author, title)` from a `DocumentIR` using deterministic + optional MLX tiers."""
    effective_filename = normalize_text(source_filename or ir.metadata.source_filename or "").strip()
    source_stem = Path(effective_filename).stem if effective_filename else ""

    # --- Tier 1: Deterministic Metadata ---
    title = _clean_metadata_title(ir.metadata.title, source_stem)
    raw_author = _clean_candidate(ir.metadata.author)
    author = (
        _normalize_allcaps_if_needed(raw_author)
        if raw_author and not _is_generic_value(raw_author)
        else ""
    )

    if title and not author:
        split_author, split_title = _try_split_author_title(title, "", "")
        if split_author and split_title:
            author, title = split_author, split_title

    # --- Tier 2: Deterministic Content Scan (first ~15 non-empty blocks) ---
    opening_blocks = [b for b in ir.blocks if b.text and b.text.strip()][:15]

    if not author or not title:
        author_block_indices: set[int] = set()

        # Pass 2a: Explicit author lines & clear Author — Title splits.
        for idx, blk in enumerate(opening_blocks):
            raw_text = normalize_text(blk.text).strip()
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]

            if not author:
                for line in lines[:3]:
                    found_author = _extract_byline_author(line)
                    if found_author:
                        author = found_author
                        author_block_indices.add(idx)
                        break

            if (not author or not title) and idx < 6 and len(lines) == 1:
                new_author, new_title = _try_split_author_title(lines[0], author, title)
                if new_author != author or new_title != title:
                    author, title = new_author, new_title

        # Pass 2b: Heading-based title extraction (prefer H1, then H2).
        title_idx: int | None = None
        if not title:
            h1_candidate: tuple[int, str] | None = None
            h2_candidate: tuple[int, str] | None = None
            fallback_heading: tuple[int, str] | None = None

            for idx, blk in enumerate(opening_blocks):
                if idx in author_block_indices or blk.kind != "heading":
                    continue
                cand = _clean_candidate(blk.text)
                if not cand or len(cand) > 140 or _is_generic_value(cand):
                    continue
                if author and cand.casefold() == author.casefold():
                    continue
                if _BOILERPLATE_HEADING_RE.match(cand):
                    continue

                if _STRUCTURAL_SECTION_RE.match(cand):
                    if fallback_heading is None:
                        fallback_heading = (idx, cand)
                    continue

                lvl = blk.level or 1
                if lvl == 1 and h1_candidate is None:
                    h1_candidate = (idx, cand)
                    break
                if lvl == 2 and h2_candidate is None:
                    h2_candidate = (idx, cand)

            chosen = h1_candidate or h2_candidate or fallback_heading
            if chosen is not None:
                title_idx, title = chosen

        # Pass 2c: Short opening title line if no H1/H2 heading was present.
        if not title:
            best_score = -1.0
            best_pick: tuple[int, str] | None = None
            for idx, blk in enumerate(opening_blocks[:6]):
                if idx in author_block_indices:
                    continue
                raw_text = normalize_text(blk.text).strip()
                if "\n" in raw_text:
                    continue
                cand = _clean_candidate(raw_text)
                if not cand or len(cand) < 2 or len(cand) > 110:
                    continue
                if _is_generic_value(cand) or _BOILERPLATE_HEADING_RE.match(cand):
                    continue
                if author and cand.casefold() == author.casefold():
                    continue
                if _extract_byline_author(raw_text):
                    continue
                if raw_text.endswith((".", "!", "?")) and len(cand.split()) > 6:
                    continue

                score = 1.0
                if blk.font_size and blk.font_size >= 16:
                    score += 2.0
                if blk.is_bold:
                    score += 1.0
                if idx == 0:
                    score += 0.5
                if _looks_like_person_name(cand):
                    # Slightly lower priority than a non-name title line right next to it.
                    score -= 0.75
                if score > best_score:
                    best_score = score
                    best_pick = (idx, cand)

            if best_pick is not None:
                title_idx, title = best_pick

        # Pass 2d: Adjacent title-page author heuristic (name block right before/after title).
        if not author and title_idx is not None:
            for offset in (-1, 1, -2, 2):
                adj = title_idx + offset
                if 0 <= adj < len(opening_blocks) and adj != title_idx:
                    adj_text = normalize_text(opening_blocks[adj].text).strip()
                    if "\n" in adj_text:
                        continue
                    cand = _clean_candidate(adj_text)
                    if (
                        cand
                        and cand.casefold() != title.casefold()
                        and _looks_like_person_name(cand)
                    ):
                        author = _normalize_allcaps_if_needed(cand)
                        break

    # --- Tier 2e: Clean Source Filename Fallback ---
    if source_stem and not is_messy_stem(source_stem) and (not author or not title):
        readable_stem = source_stem
        if " " not in readable_stem and "_" in readable_stem:
            readable_stem = readable_stem.replace("_", " ")
        readable_stem = _clean_candidate(readable_stem)

        parts = _SEPARATOR_SPLIT_RE.split(readable_stem, maxsplit=1)
        if len(parts) == 2:
            left = _clean_candidate(parts[0])
            right = _clean_candidate(parts[1])
            if left and right and not _is_generic_value(left) and not _is_generic_value(right):
                if not author:
                    author = _normalize_allcaps_if_needed(left)
                if not title:
                    title = right
        elif not title and readable_stem and not _is_generic_value(readable_stem):
            title = readable_stem

    # --- Tier 3: Optional MLX Fallback ---
    if use_mlx_fallback and is_messy_stem(source_stem) and (not author or not title):
        author, title = _mlx_extract_fallback(ir, author, title)

    # Final cleanup & deduplication guard.
    clean_author = _clean_candidate(author)
    clean_title = _clean_candidate(title)
    if clean_author and clean_title and clean_author.casefold() == clean_title.casefold():
        clean_author = ""

    return normalize_text(clean_author), normalize_text(clean_title)


def _clean_template_output(rendered: str) -> str:
    """Collapse dangling separators and empty parentheses/brackets left by missing fields."""
    s = normalize_text(rendered)
    # Remove empty (), [], {} (possibly containing whitespace or lone separators).
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\(\s*[-–—:,|/_]*\s*\)", "", s)
        s = re.sub(r"\[\s*[-–—:,|/_]*\s*\]", "", s)
        s = re.sub(r"\{\s*[-–—:,|/_]*\s*\}", "", s)
        s = re.sub(r"\s*[-–—]\s*[-–—]\s*", " - ", s)
        s = _WS_RE.sub(" ", s).strip()
        s = re.sub(r"^[\s\-–—:,|/_]+", "", s)
        s = re.sub(r"[\s\-–—:,|/_]+$", "", s)
    return s.strip()


def format_smart_filename(
    author: str,
    title: str,
    *,
    mode: str = "kindle",
    template: str = "{Author} - {Title}",
    fallback_stem: str = "document",
) -> str:
    """Format a clean output filename stem (without extension) according to rename mode."""
    clean_fallback = sanitize_filename_part(fallback_stem) or "document"
    mode_norm = normalize_text(mode or "kindle").strip().lower()

    if mode_norm == "off":
        return clean_fallback

    clean_author = sanitize_filename_part(author)
    clean_title = sanitize_filename_part(title)

    if mode_norm == "custom":
        tpl = normalize_text(template or "{Author} - {Title}")
        rendered = re.sub(r"\{author_file_as\}", lambda _: make_file_as(clean_author), tpl, flags=re.IGNORECASE)
        rendered = re.sub(r"\{author\}", lambda _: clean_author, rendered, flags=re.IGNORECASE)
        rendered = re.sub(r"\{title\}", lambda _: clean_title, rendered, flags=re.IGNORECASE)
        cleaned = sanitize_filename_part(_clean_template_output(rendered))
        if cleaned:
            return cleaned
        return clean_title or clean_fallback

    # Default / "kindle" mode
    if clean_author and clean_title:
        return sanitize_filename_part(f"{clean_author} - {clean_title}")
    if clean_title:
        return clean_title
    return clean_fallback


def format_author_sort(author: str) -> str:
    """Convert an author name to library sort order (`'Ismail Kadare'` -> `'Kadare, Ismail'`).

    Leaves already-sorted names (`'Kadare, Ismail'`) as-is, handles multi-word names,
    noble particles, generational suffixes, and empty strings while preserving Albanian ë/ç/Ë/Ç.
    """
    cleaned = _WS_RE.sub(" ", normalize_text(author)).strip()
    if not cleaned:
        return ""
    if "," in cleaned:
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        return normalize_text(", ".join(parts))

    tokens = cleaned.split()
    if len(tokens) == 1:
        return cleaned

    # Keep generational suffixes attached to the surname (e.g. "Martin Luther King Jr.").
    suffix = ""
    if len(tokens) >= 3 and tokens[-1].casefold() in _NAME_SUFFIXES:
        suffix = tokens.pop()

    # Keep noble/compound surname particles attached (e.g. "Leonardo da Vinci").
    surname_tokens = [tokens.pop()]
    while len(tokens) >= 2 and tokens[-1].casefold() in _NAME_PARTICLES:
        surname_tokens.insert(0, tokens.pop())

    surname = " ".join(surname_tokens)
    if suffix:
        surname = f"{surname} {suffix}"
    given = " ".join(tokens)
    return normalize_text(f"{surname}, {given}")


def make_file_as(author: str) -> str:
    """Alias for `format_author_sort` (OPF `opf:file-as` compatibility)."""
    return format_author_sort(author)


# ---------------------------------------------------------------------------
# Full Dublin Core / EPUB3 Book Metadata Extraction & Stripping (v1.2.0)
# ---------------------------------------------------------------------------

_DIRTY_JUNK_RE = re.compile(
    r"(?:"
    r"microsoft\s+(?:word|office|excel|powerpoint)|"
    r"adobe\s+(?:indesign|acrobat|photoshop|illustrator|distiller|framemaker|pdf)|"
    r"\bcalibre\b|"
    r"\bcamscanner\b|"
    r"quartz\s+pdfcontext|"
    r"libreoffice|openoffice|google\s+docs|apple\s+pages|"
    r"abbyy\s+finereader|omnipage|tesseract|pymupdf|mupdf|reportlab|ghostscript|"
    r"princexml|\bpdftex\b|\bxetex\b|\bluatex\b|"
    r"^scanned\s+(?:by|with)\b|"
    r"^untitled(?:\s+\d+)?$"
    r")",
    re.IGNORECASE,
)

_URL_OR_PATH_ONLY_RE = re.compile(
    r"^(?:https?://\S+|www\.\S+|[A-Za-z]:\\.+|/Users/\S+)$",
    re.IGNORECASE,
)

_INLINE_SUBTITLE_SPLIT_RE = re.compile(r"^(.+?)(?:\s*:\s+|\s+[—–]\s+)(.+)$")

_EXPLICIT_PUBLISHER_RE = re.compile(
    r"^(?:publisher|published\s+by|imprint|botuesi|botuar\s+nga)\s*[:\-–—]?\s+(.+)$",
    re.IGNORECASE,
)

_PUBLISHER_KEYWORD_RE = re.compile(
    r"(?:"
    r"shtëpia\s+botuese|shtepia\s+botuese|"
    r"\bbotimet\b|\bbotime\b|"
    r"\bonufri\b|\btoena\b|\bdudaj\b|\bpegi\b|"
    r"university\s+press|\bpublishing\b|\bpublishers?\b|\bpublications?\b|"
    r"\b[eé]ditions?\b|\bpress\b|\binstituti\b|\bakademia\b"
    r")",
    re.IGNORECASE,
)

_PUBLISHER_NOISE_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:copyright\s*)?(?:©|\(c\))\s*(?:\d{4}(?:\s*[-–—]\s*\d{4})?\s*)?|"
    r"published\s+by\s+|"
    r"botuar\s+nga\s+|"
    r"publisher\s*[:\-–—]\s*|"
    r"botuesi\s*[:\-–—]\s*|"
    r"imprint\s*[:\-–—]\s*"
    r")+",
    re.IGNORECASE,
)

_PUBLISHER_NOISE_SUFFIX_RE = re.compile(
    r"(?:"
    r"\s*[,;—–\-|]*\s*\bIS[BS]N\b.*|"
    r"\s*[,;—–\-|]*\s*(?:https?://\S+|www\.\S+).*|"
    r"\s*[,;—–\-|]*\s*(?:all\s+rights\s+reserved|të\s+gjitha\s+të\s+drejtat).*|"
    r"\s*[,;—–\-]+\s*(?:tiran[ëe]|prishtin[ëe]|shkup|new\s+york|london|paris|berlin|boston|oxford|cambridge)"
    r"(?:\s*[,;—–\-]?\s*(?:1[89]\d{2}|20\d{2}))?\s*$|"
    r"(?:\s*[,;—–\-]?\s*(?:1[89]\d{2}|20\d{2}))+\s*$"
    r")",
    re.IGNORECASE,
)

_ISBN_STRIP_RE = re.compile(r"\bIS[BS]N\b[^\n;]*", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?<!\d)(1[89]\d{2}|20\d{2})(?!\d)")
_STANDALONE_YEAR_RE = re.compile(r"^\s*(1[89]\d{2}|20\d{2})\s*$")
_CITY_YEAR_RE = re.compile(
    r"^[A-ZÀ-ÖØ-ÞËÇ][A-Za-zÀ-ÖØ-öø-ÿËëÇç\s.-]{2,32},?\s+(1[89]\d{2}|20\d{2})\s*$"
)

_YEAR_CUE_RE = re.compile(
    r"(?:"
    r"©|\(c\)|\bcopyright\b|\bpublished\b|\bbotuar\b|\bbotimi\b|\bedition\b|"
    r"\bshtypur\b|\byear\b|\bviti\b|\bdate\b|\bdata\b|"
    r"shtëpia\s+botuese|shtepia\s+botuese|\bbotimet\b|\bbotime\b|"
    r"\bonufri\b|\btoena\b|\bdudaj\b|\bpegi\b|\bpress\b|\bpublishing\b|\bpublishers?\b|"
    r"\b[eé]ditions?\b|\binstituti\b|\bakademia\b|\btiran[ëe]\b|\bprishtin[ëe]\b|"
    r"\bnew\s+york\b|\blondon\b"
    r")",
    re.IGNORECASE,
)

_EXPLICIT_SERIES_RE = re.compile(
    r"^(?:seria|kolana|series|koleksioni|collection)\s*[:\-–—]\s*(.+)$",
    re.IGNORECASE,
)

_VOLUME_SERIES_RE = re.compile(
    r"(?:\bvëllimi\b|\bvellimi\b|\bvol\.?\s*(?:#\s*)?(?:\d+|[ivxlcdm]+)\b|"
    r"\bvolume\s*(?:#\s*)?(?:\d+|[ivxlcdm]+)\b|\bbook\s*#\s*\d+\b)",
    re.IGNORECASE,
)


def _is_dirty_metadata_junk(text: str) -> bool:
    """Return True if a metadata value looks like scanner/PDF/Calibre software junk or generic filler."""
    cleaned = _clean_candidate(text)
    if not cleaned:
        return True
    if _DIRTY_JUNK_RE.search(cleaned):
        return True
    if _URL_OR_PATH_ONLY_RE.match(cleaned):
        return True
    return _is_generic_value(cleaned)


def _clean_publisher_candidate(raw: str) -> str:
    """Strip noisy prefixes/suffixes from a detected publisher string."""
    s = _WS_RE.sub(" ", normalize_text(raw)).strip()
    if not s:
        return ""
    s = _PUBLISHER_NOISE_PREFIX_RE.sub("", s).strip()
    s = _PUBLISHER_NOISE_SUFFIX_RE.sub("", s).strip()
    s = _clean_candidate(s)
    if not s or len(s) < 2 or len(s) > 90:
        return ""
    if _is_dirty_metadata_junk(s):
        return ""
    # Reject bare 4-digit years or pure numbers.
    if _STANDALONE_YEAR_RE.match(s) or s.isdigit():
        return ""
    return normalize_text(s)


def _is_valid_subtitle_candidate(
    text: str,
    *,
    title: str,
    author: str,
) -> bool:
    """Check whether a short line is a clean book subtitle rather than author/publisher/prose."""
    cand = _clean_candidate(text)
    if not cand or len(cand) < 3 or len(cand) > 120:
        return False
    words = cand.split()
    if len(words) > 16:
        return False
    if _is_dirty_metadata_junk(cand):
        return False
    if title and cand.casefold() == title.casefold():
        return False
    if author and cand.casefold() == author.casefold():
        return False
    if _BOILERPLATE_HEADING_RE.match(cand) or _STRUCTURAL_SECTION_RE.match(cand):
        return False
    if _extract_byline_author(text) or _looks_like_person_name(cand):
        return False
    if _STANDALONE_YEAR_RE.match(cand) or _CITY_YEAR_RE.match(cand):
        return False
    if _EXPLICIT_PUBLISHER_RE.match(cand) or _PUBLISHER_KEYWORD_RE.search(cand):
        return False
    if _EXPLICIT_SERIES_RE.match(cand) or _VOLUME_SERIES_RE.search(cand):
        return False
    if re.search(r"(?:©|\(c\)|\bcopyright\b|\bIS[BS]N\b)", cand, re.IGNORECASE):
        return False
    # Avoid narrative sentences immediately following a heading.
    if text.strip().endswith((".", "!", "?")) and len(words) > 9:
        return False
    return True


def _extract_year_from_text(text: str) -> str:
    """Extract a clean 4-digit publication year (1800..2099), ignoring ISBNs."""
    stripped = _ISBN_STRIP_RE.sub(" ", normalize_text(text))
    match = _YEAR_RE.search(stripped)
    return match.group(1) if match else ""


def extract_full_book_metadata(
    ir: DocumentIR,
    source_filename: str = "",
    use_mlx_fallback: bool = False,
) -> dict[str, str]:
    """Extract clean Dublin Core / EPUB3 book metadata from opening pages 1–8 and `ir.metadata`.

    Returns a normalized UTF-8 NFC dict with keys:
    `title`, `subtitle`, `author`, `author_sort`, `language`, `publisher`, `year`, `series`, `description`.
    """
    effective_filename = normalize_text(source_filename or ir.metadata.source_filename or "").strip()

    # Opening pages 1–8, capped at first 60 non-empty blocks.
    opening_blocks = [
        b
        for b in ir.blocks
        if b.text and b.text.strip() and (b.page is None or b.page <= 8)
    ][:60]

    opening_lines: list[tuple[int, int | None, str]] = []
    for idx, blk in enumerate(opening_blocks):
        for raw_ln in normalize_text(blk.text).splitlines():
            ln = _WS_RE.sub(" ", raw_ln).strip()
            if ln:
                opening_lines.append((idx, blk.page, ln))

    # 1. Author & Title via rock-solid 3-tier pipeline
    author, title = extract_author_title(
        ir,
        source_filename=effective_filename,
        use_mlx_fallback=use_mlx_fallback,
    )
    if author and _is_dirty_metadata_junk(author):
        author = ""
    if title and _is_dirty_metadata_junk(title):
        title = ""

    # 2. Language
    lang = normalize_text(ir.metadata.language or "").strip().lower()
    if not lang or _is_dirty_metadata_junk(lang):
        sample = "\n".join(b.text for b in opening_blocks[:40] if b.text)
        lang = detect_language(sample) if sample.strip() else "en"

    # 3. Subtitle (existing clean metadata -> adjacent title-page line -> clean ':' / '—' split)
    subtitle = ""
    existing_sub = _clean_candidate(ir.metadata.subtitle)
    if existing_sub and not _is_dirty_metadata_junk(existing_sub):
        if (not title or existing_sub.casefold() != title.casefold()) and (
            not author or existing_sub.casefold() != author.casefold()
        ):
            subtitle = existing_sub

    if not subtitle and title:
        # Locate the title block in opening title-page blocks (pages 1–2, first 12 blocks).
        title_blk_idx: int | None = None
        title_cf = title.casefold()
        for idx, blk in enumerate(opening_blocks[:12]):
            if blk.page is not None and blk.page > 2:
                break
            cand_blk = _clean_candidate(blk.text)
            if cand_blk and (cand_blk.casefold() == title_cf or cand_blk.casefold().startswith(title_cf)):
                title_blk_idx = idx
                break

        if title_blk_idx is not None:
            title_page = opening_blocks[title_blk_idx].page
            for offset in (1, 2):
                nxt_idx = title_blk_idx + offset
                if nxt_idx >= len(opening_blocks):
                    break
                nxt = opening_blocks[nxt_idx]
                if nxt.kind == "hr":
                    continue
                if title_page is not None and nxt.page is not None and nxt.page > title_page + 1:
                    break
                nxt_raw = normalize_text(nxt.text).strip()
                if "\n" in nxt_raw and len(nxt_raw.splitlines()) > 2:
                    break
                nxt_joined = _WS_RE.sub(" ", nxt_raw).strip()
                if _is_valid_subtitle_candidate(nxt_joined, title=title, author=author):
                    # Prefer headings or short title-page lines directly below the title.
                    if nxt.kind == "heading" or offset == 1:
                        subtitle = _clean_candidate(nxt_joined)
                        break
                # If the immediate next block is already body prose, stop looking.
                if offset == 1 and len(nxt_joined.split()) > 18:
                    break

    if not subtitle and title:
        m_sub = _INLINE_SUBTITLE_SPLIT_RE.match(title)
        if m_sub:
            left = _clean_candidate(m_sub.group(1))
            right = _clean_candidate(m_sub.group(2))
            if (
                len(left) >= 3
                and not _STRUCTURAL_SECTION_RE.match(left)
                and _is_valid_subtitle_candidate(right, title=left, author=author)
            ):
                title = left
                subtitle = right

    # 4. Publisher
    publisher = _clean_publisher_candidate(ir.metadata.publisher)
    if not publisher:
        # Pass 4a: Explicit publisher labels
        for _, _, line in opening_lines:
            if len(line) > 160:
                continue
            m_pub = _EXPLICIT_PUBLISHER_RE.match(line)
            if m_pub:
                cand = _clean_publisher_candidate(m_pub.group(1))
                if cand:
                    publisher = cand
                    break

    if not publisher:
        # Pass 4b: Known Albanian/English publisher keywords on short/colophon lines
        for _, _, line in opening_lines:
            if len(line) > 140 or len(line.split()) > 16:
                continue
            if _PUBLISHER_KEYWORD_RE.search(line):
                # Avoid grabbing the book title itself if it happens to contain a keyword (e.g. "University Press" vs title).
                if title and _clean_candidate(line).casefold() == title.casefold():
                    continue
                cand = _clean_publisher_candidate(line)
                if cand and (not title or cand.casefold() != title.casefold()):
                    publisher = cand
                    break

    # 5. Publication Year (1800..2099)
    year = _extract_year_from_text(ir.metadata.year) if ir.metadata.year else ""
    if not year:
        # Pass 5a: Copyright / publisher / colophon cue lines
        for _, _, line in opening_lines:
            if len(line) > 220:
                continue
            if _YEAR_CUE_RE.search(line):
                found = _extract_year_from_text(line)
                if found:
                    year = found
                    break
    if not year:
        # Pass 5b: Standalone year or "City, YYYY" on opening title/copyright pages (1–4)
        for _, page, line in opening_lines:
            if page is not None and page > 4:
                continue
            m_standalone = _STANDALONE_YEAR_RE.match(line)
            if m_standalone:
                year = m_standalone.group(1)
                break
            m_city = _CITY_YEAR_RE.match(line)
            if m_city:
                year = m_city.group(1)
                break

    # 6. Series
    series = ""
    existing_series = _clean_candidate(ir.metadata.series)
    if existing_series and not _is_dirty_metadata_junk(existing_series):
        series = existing_series

    if not series:
        # Pass 6a: Explicit Seria / Kolana / Series labels
        for _, _, line in opening_lines:
            if len(line) > 120:
                continue
            m_ser = _EXPLICIT_SERIES_RE.match(line)
            if m_ser:
                cand = _clean_candidate(m_ser.group(1))
                if cand and len(cand) <= 90 and not _is_dirty_metadata_junk(cand):
                    series = cand
                    break

    if not series:
        # Pass 6b: Volume / Book # indicators on short metadata lines
        for _, _, line in opening_lines:
            if len(line) > 90 or len(line.split()) > 12:
                continue
            if _VOLUME_SERIES_RE.search(line):
                cand = _clean_candidate(line)
                if (
                    cand
                    and not _is_dirty_metadata_junk(cand)
                    and not _BOILERPLATE_HEADING_RE.match(cand)
                    and (not title or cand.casefold() != title.casefold())
                ):
                    series = cand
                    break

    # 7. Author Sort ("Ismail Kadare" -> "Kadare, Ismail")
    raw_sort = _WS_RE.sub(" ", normalize_text(ir.metadata.author_sort or "")).strip()
    if raw_sort and not _is_dirty_metadata_junk(raw_sort):
        if not author:
            author_sort = raw_sort
        else:
            # Keep existing author_sort only if it matches the detected author tokens.
            sort_tokens = {t.casefold().strip(",") for t in raw_sort.split() if t.strip(",")}
            auth_tokens = {t.casefold().strip(",") for t in author.split() if t.strip(",")}
            author_sort = raw_sort if sort_tokens == auth_tokens else format_author_sort(author)
    else:
        author_sort = format_author_sort(author)

    # 8. Description (keep clean existing description only; never invent spam)
    raw_desc = normalize_text(ir.metadata.description or "").strip()
    description = ""
    if raw_desc and not _is_dirty_metadata_junk(raw_desc):
        description = re.sub(r"[ \t]+", " ", raw_desc).strip()

    return {
        "title": normalize_text(title),
        "subtitle": normalize_text(subtitle),
        "author": normalize_text(author),
        "author_sort": normalize_text(author_sort),
        "language": normalize_text(lang or "en"),
        "publisher": normalize_text(publisher),
        "year": normalize_text(year),
        "series": normalize_text(series),
        "description": normalize_text(description),
    }


def strip_book_metadata(ir: DocumentIR) -> dict[str, str]:
    """Clear all editable Dublin Core fields on `ir.metadata`, preserving technical fields."""
    ir.metadata.title = ""
    ir.metadata.subtitle = ""
    ir.metadata.author = ""
    ir.metadata.author_sort = ""
    ir.metadata.publisher = ""
    ir.metadata.year = ""
    ir.metadata.series = ""
    ir.metadata.description = ""
    return {
        "title": "",
        "subtitle": "",
        "author": "",
        "author_sort": "",
        "language": normalize_text(ir.metadata.language or ""),
        "publisher": "",
        "year": "",
        "series": "",
        "description": "",
    }
