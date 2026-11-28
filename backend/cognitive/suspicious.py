"""Layer 1 Suspicious-Span Detector, Per-Book Protected Glossary, & Layer 2 Selective MLX Re-Read.

Layer 1 (deterministic, O(N) over `DocumentIR`):
- Identifies suspicious OCR tokens/lines (non-Albanian OCR characters, mid-sentence
  visual-confusion capitals like `Jloj`/`lIoj`/`1loj`, known visual confusions like
  `diatektikë`/`realifet`/`afëherë`, impossible consonant clusters, low OCR confidence).
- Strictly protects Albanian Geg / archaic dialect words, foreign loanwords, and IPA spans.
- Builds a per-book Protected Glossary of proper nouns, repeated clean words, Geg forms,
  loanwords, and IPA spans so Layer 3 (`EditVeto`) can never alter valid text.

Layer 2 (9% selective Apple MLX crop re-read):
- When a source PDF is available and an MLX VLM model is downloaded, crops ONLY flagged
  suspicious OCR lines from the PDF, re-reads them via `model_manager.ocr_image(...)`
  with a 25s per-crop timeout and `mx.clear_cache()` every 5 crops, and applies visual
  consensus voting between Apple Vision and Apple MLX. Safely returns `0` for digital
  PDFs or when MLX is unavailable.
"""

from __future__ import annotations

import gc
import logging
import re
import threading
from collections import Counter
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pymupdf

from backend.cleaner.albanian import PROTECTED_LOANWORDS
from backend.ir import ConversionCancelled, DocumentIR, normalize_text

logger = logging.getLogger(__name__)

# Non-Albanian accented/diacritic characters produced by OCR when misreading `ë` / `ç` / `l`.
NON_ALBANIAN_OCR_CHARS: str = "ěĕėèéêẽēęğćčĉşţłĚĔĖÈÉÊẼĒĘĞĆČĈŞŢŁ"
_NON_ALBANIAN_OCR_SET: frozenset[str] = frozenset(NON_ALBANIAN_OCR_CHARS)
_NON_ALBANIAN_OCR_RE = re.compile(f"[{re.escape(NON_ALBANIAN_OCR_CHARS)}]")

# Curated set of authentic Albanian Geg / archaic dialect forms strictly protected from edits.
GEG_DIALECT_WORDS: frozenset[str] = frozenset(
    normalize_text(w).lower()
    for w in (
        "asht",
        "s'asht",
        "s’asht",
        "qishtu",
        "shkue",
        "tue",
        "nji",
        "kênë",
        "kën",
        "mue",
        "bâ",
        "bâmë",
        "hŷ",
        "me",
        "ma",
        "njiherë",
        "njiqind",
        "shkrue",
        "punue",
        "këndue",
        "fillue",
        "thue",
        "gjithnji",
        "çka",
        "kushdo",
        "ndoj",
        "kurrkush",
        "sen",
        "send",
        "tash",
        "mandej",
    )
)

# High-frequency empirical Albanian OCR visual confusions (lowercase source -> canonical target).
KNOWN_OCR_CONFUSIONS: dict[str, str] = {
    "diatektikë": "dialektikë",
    "diatektika": "dialektika",
    "diatektikës": "dialektikës",
    "diatektikën": "dialektikën",
    "diatektike": "dialektike",
    "realifet": "realitet",
    "realifeti": "realiteti",
    "realifetin": "realitetin",
    "realifetit": "realitetit",
    "afëherë": "atëherë",
    "afëhere": "atëherë",
    "atherë": "atëherë",
    "jloj": "lloj",
    "jloji": "lloji",
    "jloje": "lloje",
    "jlojin": "llojin",
    "jlojit": "llojit",
    "jlojeve": "llojeve",
    "lioj": "lloj",
    "1loj": "lloj",
    "iloj": "lloj",
}

# Common Albanian `l`-initial stems used to confirm mid-sentence `[JI1]` OCR glitches without
# ever touching genuine proper nouns (`Itali`, `Iliria`, `Janinë`, `Ismail`).
_ALBANIAN_L_GLITCH_TARGETS: frozenset[str] = frozenset(
    {
        "lloj",
        "lloji",
        "lloje",
        "llojin",
        "llojit",
        "llojeve",
        "libër",
        "libri",
        "librin",
        "librat",
        "lindje",
        "lindja",
        "lindjes",
        "lartë",
        "lart",
        "lidhje",
        "lidhur",
        "lëvizje",
        "liri",
        "liria",
        "lënë",
        "lexues",
        "lexim",
        "letër",
        "larg",
        "luftë",
        "lumë",
        "lule",
    }
)

# Common sentence-opening words excluded from automatic proper-noun glossary promotion
# when they only appear at the beginning of a sentence.
_COMMON_SENTENCE_STARTERS: frozenset[str] = frozenset(
    normalize_text(w).lower()
    for w in (
        "një",
        "në",
        "për",
        "dhe",
        "por",
        "kur",
        "nëse",
        "sipas",
        "ndërsa",
        "edhe",
        "megjithatë",
        "kjo",
        "ky",
        "këto",
        "këta",
        "këtë",
        "kështu",
        "atëherë",
        "sepse",
        "përfundimi",
        "parimet",
        "hapat",
        "tabela",
        "kolona",
        "shtresa",
        "figura",
        "diagrama",
        "shënim",
        "parathënie",
        "kushtim",
        "autori",
        "përkthyesi",
        "redaktori",
        "lektori",
        "botuesi",
        "viti",
        "the",
        "this",
        "that",
        "these",
        "those",
        "when",
        "where",
        "with",
        "from",
        "into",
        "after",
        "before",
        "however",
        "therefore",
        "although",
        "because",
        "while",
        "since",
        "each",
        "every",
        "some",
        "many",
        "most",
        "table",
        "figure",
        "chapter",
        "section",
    )
)

_VERBATIM_KINDS: frozenset[str] = frozenset({"code", "hr", "figure_ref", "table"})
_IPA_PROTECTED_RE = re.compile(
    r"(\[[^\]\n]+\]|(?<![^\W_])/[^\s/\n](?:[^/\n]{0,60}[^\s/\n])?/(?![^\W_]))"
)
_OUTER_PUNCT_RE = re.compile(r"^([(\[«„“\"'—–\-]*)(.*?)([)\]»”\"'.,;:!?…⁰¹²³⁴⁵⁶⁷⁸⁹]*)$")

_VISUAL_GLITCH_PREFIX_RE = re.compile(
    r"^(?:Jl|lI|1[A-Za-zëçËÇ]|I[bcdfghjklmnpqrstvwxz]{2})[a-zëçA-ZËÇ]*$"
)
_MID_SENTENCE_J_CONSONANT_RE = re.compile(
    r"^J[bcdfghjklmnpqrstvwxzç][a-zëç]+$"
)
_MID_SENTENCE_JI1_RE = re.compile(r"^[JI1][a-zëç]{2,}$")
_INTERNAL_CASE_DIGIT_GLITCH_RE = re.compile(
    r"^(?:[a-zëç]+[I10J][a-zëç]+|[A-Za-zëçËÇ]+[01][a-zëç]+)$"
)
_PURE_ALPHA_RE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿËëÇç\u0100-\u024f\u1e00-\u1eff'’-]+$")
_IMPOSSIBLE_CLUSTER_RE = re.compile(r"[bcdfgjkpqtvwxz]{5,}", re.IGNORECASE)
_VALID_ALBANIAN_CLUSTER_FRAGMENTS: tuple[str, ...] = (
    "sh",
    "zh",
    "th",
    "dh",
    "xh",
    "gj",
    "nj",
    "ll",
    "rr",
    "ç",
)

LOW_CONFIDENCE_THRESHOLD = 0.78
MLX_CROP_TIMEOUT_SECONDS = 25.0
MLX_CROP_DPI = 220
MLX_CLEAR_CACHE_EVERY = 5


def strip_outer_punctuation(token: str) -> tuple[str, str, str]:
    """Split a whitespace-delimited token into `(leading_punct, core_word, trailing_punct)`."""
    if not token:
        return "", "", ""
    m = _OUTER_PUNCT_RE.match(token)
    if not m:
        return "", token, ""
    return m.group(1), m.group(2), m.group(3)


def is_ipa_token(token: str) -> bool:
    """Return True if ``token`` is an IPA/phonetic bracketed span (`[...]` or `/.../`)."""
    t = token.strip()
    if len(t) >= 3 and ((t.startswith("[") and t.endswith("]")) or (t.startswith("/") and t.endswith("/"))):
        return True
    return False


_STRAY_NON_LATIN_RE = re.compile(
    r"[\u0400-\u052F\u0590-\u05FF\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF"
    r"\u0900-\u0DFF\u0E00-\u109F\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF"
    r"\uAC00-\uD7AF\uF900-\uFAFF\uFB50-\uFDFF\uFE70-\uFEFF]"
)


def has_stray_non_latin_char(word: str) -> bool:
    """Return True if ``word`` contains stray non-Latin OCR logo/ornament characters."""
    return bool(_STRAY_NON_LATIN_RE.search(word))


def has_non_albanian_ocr_char(word: str) -> bool:
    """Return True if ``word`` contains any character from `NON_ALBANIAN_OCR_CHARS`."""
    return any(ch in _NON_ALBANIAN_OCR_SET for ch in word)


def is_visual_capital_glitch(word: str, *, after_lowercase_or_comma: bool = False) -> bool:
    """Detect OCR `J`/`I`/`1` <-> `l` visual-confusion tokens like `Jloj`, `lIoj`, `1loj`."""
    if not word or len(word) < 3:
        return False
    if _VISUAL_GLITCH_PREFIX_RE.match(word):
        return True
    if _INTERNAL_CASE_DIGIT_GLITCH_RE.match(word):
        return True
    if _MID_SENTENCE_J_CONSONANT_RE.match(word):
        return True
    if after_lowercase_or_comma and _MID_SENTENCE_JI1_RE.match(word):
        if word[0] == "1":
            return True
        if ("l" + word[1:]).lower() in _ALBANIAN_L_GLITCH_TARGETS:
            return True
        if word[0] == "I" and ("l" + word[1:]).lower() in _ALBANIAN_L_GLITCH_TARGETS:
            return True
    return False


def _has_impossible_consonant_cluster(word: str) -> bool:
    """Conservative check for 5+ raw consonants not explained by Albanian digraphs."""
    if len(word) < 5 or not _PURE_ALPHA_RE.match(word):
        return False
    reduced = word.lower()
    for dg in _VALID_ALBANIAN_CLUSTER_FRAGMENTS:
        reduced = reduced.replace(dg, "c")
    return bool(_IMPOSSIBLE_CLUSTER_RE.search(reduced))


def _is_protected_word(core: str) -> bool:
    low = normalize_text(core).lower()
    return low in GEG_DIALECT_WORDS or low in PROTECTED_LOANWORDS


def detect_suspicious_spans(ir: DocumentIR) -> dict[int, list[dict[str, Any]]]:
    """Layer 1: Scan `ir.blocks` and flag suspicious OCR tokens/lines per block index.

    Returns ``{block_index: [{"token": ..., "reason": ..., "page": ..., "line_index": ..., "line": ...}, ...]}``.
    Never flags Geg dialect words, protected foreign loanwords, or IPA spans.
    """
    suspicious: dict[int, list[dict[str, Any]]] = {}

    for block_idx, blk in enumerate(ir.blocks):
        if blk.kind in _VERBATIM_KINDS or not blk.text.strip():
            continue

        findings: list[dict[str, Any]] = []
        low_conf = blk.confidence is not None and blk.confidence < LOW_CONFIDENCE_THRESHOLD

        lines = blk.text.splitlines()
        for line_idx, line in enumerate(lines):
            if not line.strip():
                continue

            # Split out IPA spans (`[...]` and `/.../`) so they are NEVER inspected or flagged.
            segments = _IPA_PROTECTED_RE.split(line)
            prev_word_raw = ""

            for seg_idx, seg in enumerate(segments):
                if not seg or seg_idx % 2 == 1:
                    prev_word_raw = ""
                    continue

                raw_tokens = seg.split()
                for tok in raw_tokens:
                    if is_ipa_token(tok):
                        prev_word_raw = tok
                        continue

                    _, core, _ = strip_outer_punctuation(tok)
                    if not core:
                        prev_word_raw = tok
                        continue

                    # Strictly protect authentic Geg dialect words and foreign loanwords.
                    if _is_protected_word(core):
                        prev_word_raw = tok
                        continue

                    prev_stripped = prev_word_raw.rstrip()
                    after_lower_or_comma = bool(
                        prev_stripped
                        and (
                            prev_stripped.endswith(",")
                            or (
                                prev_stripped[-1].islower()
                                and not prev_stripped.endswith((".", "!", "?", ":", "»", "”", '"'))
                            )
                        )
                    )

                    reason: str | None = None
                    if has_stray_non_latin_char(core):
                        reason = "stray_non_latin_ornament"
                    elif has_non_albanian_ocr_char(core):
                        reason = "non_albanian_ocr_char"
                    elif is_visual_capital_glitch(core, after_lowercase_or_comma=after_lower_or_comma):
                        reason = "mid_sentence_capital_glitch"
                    elif core.lower() in KNOWN_OCR_CONFUSIONS:
                        reason = "known_ocr_confusion"
                    elif _has_impossible_consonant_cluster(core):
                        reason = "impossible_consonant_cluster"

                    if reason is not None:
                        findings.append(
                            {
                                "token": core,
                                "raw_token": tok,
                                "reason": reason,
                                "page": blk.page,
                                "line_index": line_idx,
                                "line": line.strip(),
                                "confidence": blk.confidence,
                            }
                        )
                    prev_word_raw = tok

        if low_conf and not findings:
            findings.append(
                {
                    "token": "",
                    "raw_token": "",
                    "reason": "low_confidence",
                    "page": blk.page,
                    "line_index": 0,
                    "line": lines[0].strip() if lines else blk.text.strip()[:120],
                    "confidence": blk.confidence,
                }
            )
        elif low_conf and findings:
            # Tag existing findings with low confidence metadata too.
            for item in findings:
                item["low_confidence_block"] = True

        if findings:
            suspicious[block_idx] = findings

    return suspicious


def build_protected_glossary(ir: DocumentIR) -> set[str]:
    """Build per-book Protected Glossary of clean terms that `EditVeto` must never alter.

    Includes:
    - Verified proper nouns from colophon & mid-sentence capitalized tokens (excluding
      `Jl`/`lI`/`1l` glitches, non-Albanian OCR chars, and common sentence starters).
    - Clean words repeated `>= 2` times across the book (excluding tokens with
      non-Albanian OCR chars, known OCR confusions, or low-confidence blocks).
    - All Geg dialect words present in the book.
    - All protected foreign loanwords present in the book.
    - All IPA bracketed spans present in the book.
    """
    glossary: set[str] = set()
    clean_word_counts: Counter[str] = Counter()

    # 1. Seed proper names from verified BookIntelligence / colophon metadata.
    col = ir.colophon
    if col is not None:
        for name_field in (col.author, col.translator, col.editor, col.proofreader_lektor, col.publisher):
            if not name_field:
                continue
            for tok in name_field.split():
                _, core, _ = strip_outer_punctuation(tok)
                if core and len(core) >= 2 and not has_non_albanian_ocr_char(core):
                    glossary.add(normalize_text(core).lower())

    # 2. Scan blocks & footnotes.
    texts_to_scan: list[tuple[str, float | None]] = [
        (b.text, b.confidence) for b in ir.blocks if b.kind not in _VERBATIM_KINDS and b.text
    ] + [(fn.text, None) for fn in ir.footnotes if fn.text]

    for text, conf in texts_to_scan:
        low_conf = conf is not None and conf < LOW_CONFIDENCE_THRESHOLD

        # Collect IPA bracketed tokens directly.
        segments = _IPA_PROTECTED_RE.split(text)
        for seg_idx, seg in enumerate(segments):
            if not seg:
                continue
            if seg_idx % 2 == 1:
                glossary.add(normalize_text(seg.strip()).lower())
                continue

            raw_tokens = seg.split()
            for idx, tok in enumerate(raw_tokens):
                _, core, _ = strip_outer_punctuation(tok)
                if not core:
                    continue
                low = normalize_text(core).lower()

                # Authentic Geg dialect words & foreign loanwords present in book.
                if low in GEG_DIALECT_WORDS or low in PROTECTED_LOANWORDS:
                    glossary.add(low)
                    continue

                # Never add OCR-corrupted or visually glitched tokens to the glossary!
                if has_stray_non_latin_char(core) or has_non_albanian_ocr_char(core):
                    continue
                if low in KNOWN_OCR_CONFUSIONS:
                    continue
                if is_visual_capital_glitch(core, after_lowercase_or_comma=True):
                    continue
                if _has_impossible_consonant_cluster(core):
                    continue

                # Proper noun detection: capitalized mid-sentence token (not after terminal punct).
                prev_tok = raw_tokens[idx - 1] if idx > 0 else ""
                is_sentence_start = idx == 0 or prev_tok.rstrip().endswith((".", "!", "?", ":", "—", "–", "\n"))
                if (
                    len(core) >= 2
                    and core[0].isupper()
                    and not core.isupper()
                    and _PURE_ALPHA_RE.match(core)
                ):
                    if not is_sentence_start or low not in _COMMON_SENTENCE_STARTERS:
                        if not is_sentence_start:
                            glossary.add(low)

                # Frequency counter for clean repeated words (>= 2 occurrences).
                if not low_conf and len(core) >= 3 and _PURE_ALPHA_RE.match(core):
                    clean_word_counts[low] += 1

    for word, count in clean_word_counts.items():
        if count >= 2:
            glossary.add(word)

    return glossary


def _score_ocr_candidate(text: str) -> tuple[int, int, int]:
    """Quality score for Vision vs MLX visual consensus voting (higher is cleaner)."""
    nfc = normalize_text(text)
    bad_chars = sum(1 for ch in nfc if ch in _NON_ALBANIAN_OCR_SET) + nfc.count("\ufffd")
    glitches = 0
    for tok in nfc.split():
        _, core, _ = strip_outer_punctuation(tok)
        if not core:
            continue
        if core.lower() in KNOWN_OCR_CONFUSIONS or is_visual_capital_glitch(core, after_lowercase_or_comma=True):
            glitches += 1
    good_sq = sum(nfc.count(ch) for ch in ("ë", "ç", "Ë", "Ç"))
    return (-(bad_chars * 4 + glitches * 3), good_sq, -abs(len(nfc)))


def _clear_mlx_metal_cache() -> None:
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass
    gc.collect()


def selective_mlx_reread_crops(
    ir: DocumentIR,
    suspicious_map: dict[int, list[dict[str, Any]]],
    pdf_path: Path | None = None,
    enable_mlx: bool = True,
    cancel_event: threading.Event | None = None,
) -> int:
    """Layer 2 (9%): Selectively crop and re-read ONLY flagged OCR lines with Apple MLX.

    Safely returns `0` if the document is digital, `pdf_path` is missing, `enable_mlx`
    is False, or no MLX VLM model is downloaded. Updates `ir.ai_audit.crops_mlx_reread`
    and `ir.ai_audit.pages_mlx_reread`.
    """
    if not enable_mlx or not suspicious_map or pdf_path is None:
        return 0

    pdf_file = Path(pdf_path)
    if not pdf_file.is_file():
        return 0

    # Collect ONLY OCR or low-confidence blocks that carry spatial bbox + page coordinates.
    candidate_indices: list[int] = []
    for block_idx in sorted(suspicious_map.keys()):
        if block_idx < 0 or block_idx >= len(ir.blocks):
            continue
        blk = ir.blocks[block_idx]
        if blk.page is None or blk.bbox is None:
            continue
        is_low_conf = blk.confidence is not None and blk.confidence < LOW_CONFIDENCE_THRESHOLD
        if not (blk.is_ocr or is_low_conf):
            continue
        candidate_indices.append(block_idx)

    if not candidate_indices:
        return 0

    # Lazy-import MLX model manager so digital/offline runs never pay MLX import overhead.
    try:
        from backend.ocr.mlx_ocr import model_manager
    except Exception:
        return 0

    if not model_manager.is_mlx_available() or not model_manager.is_model_downloaded(
        model_manager.active_model_id
    ):
        return 0

    crops_done = 0
    pages_touched: set[int] = set()
    zoom = MLX_CROP_DPI / 72.0
    mat = pymupdf.Matrix(zoom, zoom)

    doc: pymupdf.Document | None = None
    try:
        doc = pymupdf.open(str(pdf_file))
        for block_idx in candidate_indices:
            if cancel_event is not None and cancel_event.is_set():
                raise ConversionCancelled("Conversion cancelled by user.")

            blk = ir.blocks[block_idx]
            assert blk.page is not None and blk.bbox is not None
            page_idx = blk.page - 1
            if page_idx < 0 or page_idx >= len(doc):
                continue

            page = doc[page_idx]
            x0, y0, x1, y1 = blk.bbox
            pad_x = 12.0
            pad_y = 6.0
            clip = pymupdf.Rect(
                max(page.rect.x0, x0 - pad_x),
                max(page.rect.y0, y0 - pad_y),
                min(page.rect.x1, x1 + pad_x),
                min(page.rect.y1, y1 + pad_y),
            )
            if clip.width < 8.0 or clip.height < 6.0:
                continue

            pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
            png_bytes = pix.tobytes("png")

            try:
                mlx_text = model_manager.ocr_image(
                    png_bytes,
                    timeout_seconds=MLX_CROP_TIMEOUT_SECONDS,
                    cancel_event=cancel_event,
                )
            except ConversionCancelled:
                raise
            except Exception as exc:
                logger.warning(
                    "Layer 2 MLX crop re-read skipped on page %s block %s: %s",
                    blk.page,
                    block_idx,
                    exc,
                )
                continue

            crops_done += 1
            pages_touched.add(blk.page)

            cleaned_mlx = normalize_text(mlx_text).strip()
            orig_text = normalize_text(blk.text).strip()

            # Visual consensus voting between Vision (orig_text) and MLX (cleaned_mlx).
            if cleaned_mlx and orig_text:
                sim = SequenceMatcher(None, orig_text.lower(), cleaned_mlx.lower()).ratio()
                orig_wc = len(orig_text.split())
                mlx_wc = len(cleaned_mlx.split())
                wc_ok = abs(mlx_wc - orig_wc) <= max(2, int(orig_wc * 0.20))
                if sim >= 0.70 and wc_ok and _score_ocr_candidate(cleaned_mlx) > _score_ocr_candidate(orig_text):
                    ir.blocks[block_idx] = replace(blk, text=cleaned_mlx, confidence=max(blk.confidence or 0.0, 0.90))

            if crops_done % MLX_CLEAR_CACHE_EVERY == 0:
                _clear_mlx_metal_cache()
    finally:
        if doc is not None:
            doc.close()

    ir.ai_audit.crops_mlx_reread += crops_done
    ir.ai_audit.pages_mlx_reread += len(pages_touched)
    return crops_done


__all__ = [
    "GEG_DIALECT_WORDS",
    "KNOWN_OCR_CONFUSIONS",
    "LOW_CONFIDENCE_THRESHOLD",
    "NON_ALBANIAN_OCR_CHARS",
    "build_protected_glossary",
    "detect_suspicious_spans",
    "has_non_albanian_ocr_char",
    "is_ipa_token",
    "is_visual_capital_glitch",
    "selective_mlx_reread_crops",
    "strip_outer_punctuation",
]
