"""Layer 3: Constrained Local LLM Repair & Mandatory `EditVeto` Deterministic Gate.

Every single candidate edit — whether proposed by local Ollama or by the deterministic
empirical OCR candidate generator — MUST pass `apply_edit_veto(...)` before modifying
a single character in `DocumentIR`.

Anti-hallucination guarantees:
1. Word-Count & Alignment Lock (`|Δwords| <= 2`, `SequenceMatcher.ratio() >= 0.92`).
2. Zero whole-word insertions, deletions, or multi-word rewrites (protects Geg constructions
   like `për me shkue` from ever becoming `për të shkuar`).
3. Per-Word 4-Gate Check:
   - Word is NOT in `protected_glossary`, `GEG_DIALECT_WORDS`, `PROTECTED_LOANWORDS`, or IPA.
   - Word WAS flagged suspicious (or contains a non-Albanian OCR char / visual capital glitch).
   - Levenshtein edit distance `<= 2` (or `<= 3` for words `>= 10` chars).
   - Every character substitution belongs to the Empirical OCR Visual Confusion Matrix.
"""

from __future__ import annotations

import re
from dataclasses import replace
from difflib import SequenceMatcher
from typing import Any

from backend.cleaner.albanian import PROTECTED_LOANWORDS
from backend.cognitive.ollama_client import OllamaClient
from backend.cognitive.suspicious import (
    GEG_DIALECT_WORDS,
    KNOWN_OCR_CONFUSIONS,
    has_non_albanian_ocr_char,
    is_ipa_token,
    is_visual_capital_glitch,
    strip_outer_punctuation,
)
from backend.ir import DocumentIR, normalize_text

# Directed single-character OCR diacritic fixes (source -> canonical target).
_DIRECTED_CHAR_CONFUSIONS: frozenset[tuple[str, str]] = frozenset(
    [(ch, "ë") for ch in "ěĕėèéêẽēę"]
    + [(ch, "Ë") for ch in "ĚĔĖÈÉÊẼĒĘ"]
    + [(ch, "ç") for ch in "ğćĉč"]
    + [(ch, "Ç") for ch in "ĞĆĈČ"]
    + [("ş", "s"), ("Ş", "S"), ("ţ", "t"), ("Ţ", "T"), ("ł", "l"), ("Ł", "L")]
)

# Bidirectional single-character empirical OCR visual confusion pairs.
_BIDIRECTIONAL_CHAR_CONFUSIONS: tuple[tuple[str, str], ...] = (
    # Albanian diacritic OCR drops
    ("e", "ë"),
    ("E", "Ë"),
    ("c", "ç"),
    ("C", "Ç"),
    # Vertical stroke & serif confusions (`J/I/1/t/f/i <-> l`, `f <-> t`)
    ("J", "l"),
    ("I", "l"),
    ("1", "l"),
    ("t", "l"),
    ("f", "l"),
    ("i", "l"),
    ("|", "l"),
    ("f", "t"),
    ("1", "i"),
    ("I", "i"),
    ("I", "1"),
    # Curved & geometric glyph confusions
    ("c", "e"),
    ("o", "a"),
    ("n", "u"),
    ("n", "h"),
    ("u", "v"),
    ("0", "o"),
    ("0", "O"),
    ("s", "5"),
    ("S", "5"),
    ("B", "8"),
)

# Bidirectional multi-character OCR ligature / split-glyph pairs.
_BIDIRECTIONAL_MULTI_CONFUSIONS: tuple[tuple[str, str], ...] = (
    ("rn", "m"),
    ("cl", "d"),
    ("vv", "w"),
    ("ii", "u"),
    ("ri", "n"),
    ("nn", "m"),
    ("li", "h"),
    ("fl", "fi"),
    ("ft", "tt"),
)

# Combined public empirical confusion table (directed `(src, dst)` pairs).
OCR_CONFUSION_PAIRS: frozenset[tuple[str, str]] = frozenset(
    list(_DIRECTED_CHAR_CONFUSIONS)
    + [pair for a, b in _BIDIRECTIONAL_CHAR_CONFUSIONS for pair in ((a, b), (b, a))]
    + [pair for a, b in _BIDIRECTIONAL_MULTI_CONFUSIONS for pair in ((a, b), (b, a))]
)

_SINGLE_CHAR_PAIR_SET: frozenset[tuple[str, str]] = frozenset(
    (a, b) for a, b in OCR_CONFUSION_PAIRS if len(a) == 1 and len(b) == 1
)
_MULTI_CHAR_PAIR_SET: frozenset[tuple[str, str]] = frozenset(
    (a, b) for a, b in OCR_CONFUSION_PAIRS if len(a) > 1 or len(b) > 1
)

# Translation table for pure non-Albanian OCR chars -> canonical `ë`/`Ë`/`ç`/`Ç`/`l`/`s`/`t`.
_DET_OCR_CHAR_MAP = str.maketrans(
    "ěĕėèéêẽēęĚĔĖÈÉÊẼĒĘğćĉčĞĆĈČşŞţŢłŁ",
    "ëëëëëëëëëËËËËËËËËËççççÇÇÇÇsStTlL",
)

_TOKEN_WS_RE = re.compile(r"(\S+|\s+)")
_IPA_SPLIT_RE = re.compile(
    r"(\[[^\]\n]+\]|(?<![^\W_])/[^\s/\n](?:[^/\n]{0,60}[^\s/\n])?/(?![^\W_]))"
)

_OLLAMA_REPAIR_SYSTEM = (
    "You are an ultra-conservative OCR character repair engine for Albanian and English books. "
    "Fix ONLY obvious OCR character misreads in the specifically flagged suspicious words. "
    "NEVER rephrase, NEVER modernize dialect (keep Geg words like asht, shkue, qishtu, tue, nji verbatim), "
    "NEVER add or delete words, NEVER change punctuation. "
    "Return ONLY the corrected text verbatim with no explanations or quotes."
)


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact Wagner-Fischer Levenshtein edit distance between ``a`` and ``b``."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _is_empirical_ocr_substitution(a: str, b: str) -> bool:
    """Return True if replacing substring ``a`` with ``b`` is in the Empirical OCR Confusion Matrix."""
    if a == b:
        return True
    if not a or not b:
        return False
    if (a, b) in OCR_CONFUSION_PAIRS:
        return True
    if len(a) > 1 or len(b) > 1:
        if (a.lower(), b.lower()) in _MULTI_CHAR_PAIR_SET:
            return True
    if len(a) == len(b):
        return all((ca, cb) in _SINGLE_CHAR_PAIR_SET for ca, cb in zip(a, b))
    return False


def _coalesce_opcodes(
    opcodes: list[tuple[str, int, int, int, int]],
) -> list[tuple[str, int, int, int, int]]:
    """Coalesce adjacent non-equal opcodes so multi-char ligatures (`rn` <-> `m`) stay intact."""
    merged: list[tuple[str, int, int, int, int]] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag != "equal" and merged and merged[-1][0] != "equal":
            _, pi1, _, pj1, _ = merged[-1]
            merged[-1] = ("replace", pi1, i2, pj1, j2)
        else:
            merged.append((tag, i1, i2, j1, j2))
    return merged


def _is_empirical_ocr_edit(src: str, dst: str) -> bool:
    """Return True if EVERY character edit transforming ``src`` into ``dst`` is an empirical OCR fix."""
    s = normalize_text(src)
    d = normalize_text(dst)
    if not s or not d or s == d:
        return False

    opcodes = _coalesce_opcodes(SequenceMatcher(None, s, d).get_opcodes())
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        a = s[i1:i2]
        b = d[j1:j2]
        if _is_empirical_ocr_substitution(a, b):
            continue
        # Handle classic Albanian dropped-ë OCR omission (`atherë` -> `atëherë`) strictly.
        if tag == "insert" and b == "ë" and s.lower() in {"atherë", "athere"}:
            continue
        # Try decomposing a coalesced chunk (e.g. length 2..3) into valid single + multi OCR ops.
        if len(a) <= 4 and len(b) <= 4 and _can_decompose_ocr_chunk(a, b):
            continue
        return False
    return True


def _can_decompose_ocr_chunk(a: str, b: str) -> bool:
    """Recursively verify if short chunk ``a -> b`` decomposes into empirical OCR substitutions."""
    if not a and not b:
        return True
    if not a or not b:
        return False
    if _is_empirical_ocr_substitution(a, b):
        return True
    for la in (1, 2):
        if la > len(a):
            continue
        for lb in (1, 2):
            if lb > len(b):
                continue
            if _is_empirical_ocr_substitution(a[:la], b[:lb]):
                if _can_decompose_ocr_chunk(a[la:], b[lb:]):
                    return True
    return False


def _match_case(source: str, target: str) -> str:
    if not source or not target:
        return target
    if source.isupper():
        return target.upper()
    if source[0].isupper() and (len(source) == 1 or source[1:].islower()):
        return target[0].upper() + target[1:]
    return target


def apply_edit_veto(
    ocr_text: str,
    llm_text: str,
    suspicious_tokens: set[str] | list[str],
    protected_glossary: set[str] | frozenset[str],
    *,
    page: int | None = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Mandatory deterministic anti-hallucination gate for all Layer 3 candidate edits.

    Returns ``(final_text, accepted_edits, vetoed_edits)``.
    """
    orig = normalize_text(ocr_text)
    cand = normalize_text(llm_text)

    if not orig or not cand.strip() or orig == cand:
        return orig, [], []

    # Split original text preserving exact whitespace/newlines while aligning words.
    orig_parts = _TOKEN_WS_RE.findall(orig)
    ocr_word_positions: list[int] = [
        idx for idx, part in enumerate(orig_parts) if not part.isspace()
    ]
    ocr_words: list[str] = [orig_parts[i] for i in ocr_word_positions]
    llm_words: list[str] = cand.split()

    # 1. Word-Count Lock.
    if abs(len(llm_words) - len(ocr_words)) > 2:
        return (
            orig,
            [],
            [
                {
                    "original": orig,
                    "proposed": cand,
                    "reason": "word_count_lock",
                    "page": page,
                }
            ],
        )

    # 2. Global Alignment Ratio Lock (>= 0.92).
    raw_ratio = SequenceMatcher(None, orig, cand).ratio()
    if raw_ratio < 0.92:
        # In heavily scanned Albanian prose (`ë` is ~11% of all letters), fixing pure
        # non-Albanian OCR diacritics (`ě`/`ĕ`/`ğ` -> `ë`/`ç`) can drop raw ratio to ~0.88.
        # Permit entry to the strict per-word 4-gate check ONLY if word count is locked AND
        # the diacritic-normalized ratio is >= 0.92.
        diacritic_norm_ratio = SequenceMatcher(
            None, orig.translate(_DET_OCR_CHAR_MAP), cand
        ).ratio()
        if not (len(ocr_words) == len(llm_words) and diacritic_norm_ratio >= 0.92):
            return (
                orig,
                [],
                [
                    {
                        "original": orig,
                        "proposed": cand,
                        "reason": "alignment_ratio_lock",
                        "ratio": round(raw_ratio, 4),
                        "page": page,
                    }
                ],
            )

    protected_lower = {normalize_text(w).lower() for w in protected_glossary}
    susp_exact = {normalize_text(t) for t in suspicious_tokens if t}
    susp_lower = {t.lower() for t in susp_exact}

    accepted_edits: list[dict[str, Any]] = []
    vetoed_edits: list[dict[str, Any]] = []
    out_parts = list(orig_parts)

    opcodes = SequenceMatcher(None, ocr_words, llm_words).get_opcodes()
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue

        if tag == "insert":
            # Never allow whole-word insertions by LLM.
            vetoed_edits.append(
                {
                    "original": "",
                    "proposed": " ".join(llm_words[j1:j2]),
                    "reason": "word_insertion_vetoed",
                    "page": page,
                }
            )
            continue

        if tag == "delete":
            # Never allow whole-word deletions by LLM.
            vetoed_edits.append(
                {
                    "original": " ".join(ocr_words[i1:i2]),
                    "proposed": "",
                    "reason": "word_deletion_vetoed",
                    "page": page,
                }
            )
            continue

        # tag == "replace"
        if (i2 - i1) != (j2 - j1):
            # Veto multi-word rewrites (e.g. `për me shkue` -> `për të shkuar`).
            vetoed_edits.append(
                {
                    "original": " ".join(ocr_words[i1:i2]),
                    "proposed": " ".join(llm_words[j1:j2]),
                    "reason": "multi_word_rewrite_vetoed",
                    "page": page,
                }
            )
            continue

        for offset in range(i2 - i1):
            w_idx = i1 + offset
            w_ocr = ocr_words[w_idx]
            w_llm = llm_words[j1 + offset]
            if w_ocr == w_llm:
                continue

            lead_p, c_ocr, trail_p = strip_outer_punctuation(w_ocr)
            _, c_llm, _ = strip_outer_punctuation(w_llm)

            if not c_ocr or not c_llm or c_ocr == c_llm:
                vetoed_edits.append(
                    {
                        "original": w_ocr,
                        "proposed": w_llm,
                        "reason": "punctuation_change_vetoed",
                        "page": page,
                    }
                )
                continue

            low_ocr = c_ocr.lower()

            # Gate 1: Protected glossary / Geg dialect / Foreign loanword / IPA span.
            if (
                low_ocr in protected_lower
                or low_ocr in GEG_DIALECT_WORDS
                or low_ocr in PROTECTED_LOANWORDS
                or is_ipa_token(w_ocr)
            ):
                vetoed_edits.append(
                    {
                        "original": c_ocr,
                        "proposed": c_llm,
                        "reason": "protected_glossary",
                        "page": page,
                    }
                )
                continue

            # Gate 2: Word must be flagged suspicious (or carry an OCR char / visual capital glitch).
            prev_word = ocr_words[w_idx - 1] if w_idx > 0 else ""
            after_lower_or_comma = bool(
                prev_word
                and (
                    prev_word.endswith(",")
                    or (
                        prev_word[-1].islower()
                        and not prev_word.endswith((".", "!", "?", ":", "»", "”", '"'))
                    )
                )
            )
            is_susp = (
                c_ocr in susp_exact
                or low_ocr in susp_lower
                or has_non_albanian_ocr_char(c_ocr)
                or is_visual_capital_glitch(c_ocr, after_lowercase_or_comma=after_lower_or_comma)
            )
            if not is_susp:
                vetoed_edits.append(
                    {
                        "original": c_ocr,
                        "proposed": c_llm,
                        "reason": "not_flagged_suspicious",
                        "page": page,
                    }
                )
                continue

            # Gate 3: Strict Levenshtein edit-distance bound.
            max_dist = 3 if len(c_ocr) >= 10 else 2
            dist = levenshtein_distance(c_ocr, c_llm)
            if dist > max_dist:
                vetoed_edits.append(
                    {
                        "original": c_ocr,
                        "proposed": c_llm,
                        "reason": "edit_distance_exceeded",
                        "distance": dist,
                        "page": page,
                    }
                )
                continue

            # Gate 4: Every character change must belong to the Empirical OCR Visual Confusion Matrix.
            if not _is_empirical_ocr_edit(c_ocr, c_llm):
                vetoed_edits.append(
                    {
                        "original": c_ocr,
                        "proposed": c_llm,
                        "reason": "non_ocr_substitution",
                        "page": page,
                    }
                )
                continue

            # All 4 gates passed -> ACCEPT edit (preserving original outer punctuation).
            out_parts[ocr_word_positions[w_idx]] = f"{lead_p}{c_llm}{trail_p}"
            accepted_edits.append(
                {
                    "original": c_ocr,
                    "corrected": c_llm,
                    "distance": dist,
                    "page": page,
                }
            )

    return normalize_text("".join(out_parts)), accepted_edits, vetoed_edits


def _generate_deterministic_ocr_candidate(
    text: str,
    suspicious_tokens: set[str],
) -> str:
    """Deterministic empirical OCR candidate generator for offline/fallback Layer 3 repair."""
    nfc = normalize_text(text)
    if not nfc:
        return nfc

    susp_exact = {normalize_text(t) for t in suspicious_tokens if t}
    susp_lower = {t.lower() for t in susp_exact}

    segments = _IPA_SPLIT_RE.split(nfc)
    out_segments: list[str] = []

    for seg_idx, seg in enumerate(segments):
        if not seg:
            continue
        if seg_idx % 2 == 1:
            out_segments.append(seg)
            continue

        parts = _TOKEN_WS_RE.findall(seg)
        prev_word = ""
        for p_idx, part in enumerate(parts):
            if part.isspace():
                continue
            lead_p, core, trail_p = strip_outer_punctuation(part)
            if not core:
                prev_word = part
                continue

            low = core.lower()
            if low in GEG_DIALECT_WORDS or low in PROTECTED_LOANWORDS or is_ipa_token(part):
                prev_word = part
                continue

            after_lower_or_comma = bool(
                prev_word
                and (
                    prev_word.endswith(",")
                    or (
                        prev_word[-1].islower()
                        and not prev_word.endswith((".", "!", "?", ":", "»", "”", '"'))
                    )
                )
            )
            should_try = (
                core in susp_exact
                or low in susp_lower
                or has_non_albanian_ocr_char(core)
                or is_visual_capital_glitch(core, after_lowercase_or_comma=after_lower_or_comma)
                or low in KNOWN_OCR_CONFUSIONS
            )
            if not should_try:
                prev_word = part
                continue

            candidate_core = core
            # 1. Known OCR confusion dictionary (`diatektikë`, `realifet`, `afëherë`, `Jloj`, `lIoj`, `1loj`).
            if low in KNOWN_OCR_CONFUSIONS:
                target = KNOWN_OCR_CONFUSIONS[low]
                # For mid-sentence visual-capital `Jloj`/`lIoj`/`1loj`/`Iloj`, produce lowercase `lloj`.
                if low in {"jloj", "jloji", "jloje", "jlojin", "jlojit", "jlojeve", "lioj", "1loj", "iloj"} and after_lower_or_comma:
                    candidate_core = target
                else:
                    candidate_core = _match_case(core, target)
            else:
                # 2. Non-Albanian OCR diacritic characters (`kohě`, `tillě`, `pěr`, `idetě`, `veğantë`).
                if has_non_albanian_ocr_char(candidate_core):
                    candidate_core = candidate_core.translate(_DET_OCR_CHAR_MAP)
                # 3. Leading visual-capital glitch (`Jl...` / `lI...` / `1l...` -> `ll...`).
                if is_visual_capital_glitch(candidate_core, after_lowercase_or_comma=after_lower_or_comma):
                    if candidate_core.startswith("Jl"):
                        candidate_core = ("l" if after_lower_or_comma else "L") + candidate_core[1:]
                    elif candidate_core.startswith("lI"):
                        candidate_core = "ll" + candidate_core[2:]
                    elif candidate_core.startswith("1"):
                        candidate_core = ("l" if after_lower_or_comma else "L") + candidate_core[1:]
                    elif candidate_core.startswith("I") and after_lower_or_comma:
                        candidate_core = "l" + candidate_core[1:]

            parts[p_idx] = f"{lead_p}{candidate_core}{trail_p}"
            prev_word = part

        out_segments.append("".join(parts))

    return normalize_text("".join(out_segments))


def _query_ollama_sentence_repair(
    text: str,
    suspicious_tokens: set[str],
    ollama_client: OllamaClient,
) -> str | None:
    """Ask local Ollama for a strictly constrained single-block OCR repair."""
    flagged = sorted(t for t in suspicious_tokens if t)
    if not flagged:
        return None
    prompt = (
        f"Flagged suspicious OCR tokens: {', '.join(flagged)}\n"
        f"Original text:\n{text}\n\n"
        "Return ONLY the repaired text fixing only OCR character errors in the flagged tokens:"
    )
    return ollama_client.generate_text(prompt, system=_OLLAMA_REPAIR_SYSTEM, timeout=20.0)


def repair_suspicious_sentences(
    ir: DocumentIR,
    suspicious_map: dict[int, list[dict[str, Any]]],
    protected_glossary: set[str] | frozenset[str],
    ollama_client: OllamaClient | None = None,
    use_ollama: bool = True,
) -> int:
    """Layer 3: Repair flagged suspicious blocks strictly through the `EditVeto` gate.

    Uses local Ollama when available plus the deterministic empirical OCR candidate
    generator, routing EVERY candidate through `apply_edit_veto(...)`. Records all
    accepted and vetoed edits on `ir.ai_audit`. Returns total accepted word edits.
    """
    if not suspicious_map:
        return 0

    client: OllamaClient | None = None
    ollama_ready = False
    if use_ollama:
        if ollama_client is not None:
            client = ollama_client
            ollama_ready = True
        else:
            probe = OllamaClient()
            if probe.is_available():
                client = probe
                ollama_ready = True

    total_accepted = 0

    for block_idx in sorted(suspicious_map.keys()):
        if block_idx < 0 or block_idx >= len(ir.blocks):
            continue
        blk = ir.blocks[block_idx]
        spans = suspicious_map[block_idx]
        suspicious_tokens = {
            normalize_text(str(item.get("token", ""))).strip()
            for item in spans
            if item.get("token")
        }
        if not suspicious_tokens:
            continue

        current_text = blk.text
        block_accepted: list[dict[str, Any]] = []
        block_vetoed: list[dict[str, Any]] = []

        # Step A: If Ollama is online, ask Ollama first and ALWAYS pass through EditVeto.
        if ollama_ready and client is not None:
            llm_candidate = _query_ollama_sentence_repair(current_text, suspicious_tokens, client)
            if llm_candidate and llm_candidate != current_text:
                vetted_text, acc, vet = apply_edit_veto(
                    current_text,
                    llm_candidate,
                    suspicious_tokens,
                    protected_glossary,
                    page=blk.page,
                )
                current_text = vetted_text
                block_accepted.extend(acc)
                block_vetoed.extend(vet)

        # Step B: Deterministic empirical OCR candidate repair (still strictly gated by EditVeto!).
        det_candidate = _generate_deterministic_ocr_candidate(current_text, suspicious_tokens)
        if det_candidate and det_candidate != current_text:
            vetted_text, acc, vet = apply_edit_veto(
                current_text,
                det_candidate,
                suspicious_tokens,
                protected_glossary,
                page=blk.page,
            )
            current_text = vetted_text
            block_accepted.extend(acc)
            block_vetoed.extend(vet)

        if current_text != blk.text:
            ir.blocks[block_idx] = replace(blk, text=current_text)

        if block_accepted:
            ir.ai_audit.accepted_edits.extend(block_accepted)
            ir.ai_audit.sentences_llm_repaired += 1
            total_accepted += len(block_accepted)
        if block_vetoed:
            ir.ai_audit.vetoed_edits.extend(block_vetoed)

    return total_accepted


__all__ = [
    "OCR_CONFUSION_PAIRS",
    "apply_edit_veto",
    "levenshtein_distance",
    "repair_suspicious_sentences",
]
