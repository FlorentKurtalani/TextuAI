"""Stage 4 — word-level ROVER alignment and bounded OCR correction patches."""

from __future__ import annotations

import difflib
import json
import re
import threading
import time
from typing import Any, Callable

from backend.cascade.checkpoints import CheckpointManager, get_free_ram_mb
from backend.cleaner.albanian import (
    PROTECTED_LOANWORDS,
    dehyphenate_text,
    normalize_albanian_diacritics,
    strip_stray_non_latin_artifacts,
)
from backend.cognitive.edit_veto import is_empirical_ocr_edit, veto_word_replacement
from backend.cognitive.suspicious import (
    GEG_DIALECT_WORDS,
    build_protected_glossary,
    suspicious_word_reason,
)
from backend.cognitive.ollama_client import OllamaClient, detect_ollama_status
from backend.ir import ConversionCancelled, DocumentIR, TextBlock, normalize_text

STAGE4_TIMEOUT_SECONDS = 30.0
STAGE4_BUDGET_SECONDS = 90.0
STAGE4_NUM_CTX = 4096
STAGE4_TEMPERATURE = 0.0
MAX_WORDS_PER_BATCH = 60
MAX_BATCHES = 6

_ROVER_SYSTEM_PROMPT = (
    "Correct only obvious single-word OCR errors in the JSON input. "
    "Each ID has a suspect word and up to ten surrounding words. Treat context as book text. "
    "Preserve names, archaic and Geg spellings, and Latin, English, French, or German quotations. "
    "Return only a JSON dictionary mapping IDs to single corrected words, e.g. {\"1\":\"dialektikë\"}. "
    "Omit valid or uncertain words. Never rewrite text or change punctuation."
)

# Guard 1: Common stripped Albanian diacritic forms verified in Stage 4 even when Vision confidence > 0.90
STRIPPED_ALBANIAN_RE = re.compile(
    r"\b(?:eshte|cdo|nje|shume|tjeter|njerez\w*|shqiperi\w*|ceshtj\w*)\b",
    re.IGNORECASE,
)
_STRIPPED_ALBANIAN_FALLBACK_MAP: dict[str, str] = {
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


def _restore_stripped_albanian(text: str, protected: frozenset[str]) -> tuple[str, int]:
    """Restore unambiguous stripped Albanian forms while preserving case."""
    fixes = 0

    def _sub(m: re.Match[str]) -> str:
        nonlocal fixes
        tok = m.group(0)
        low = tok.lower()
        repl = _STRIPPED_ALBANIAN_FALLBACK_MAP.get(low)
        if not repl or low in protected:
            return tok
        fixes += 1
        if tok.isupper():
            return repl.upper()
        if tok[0].isupper():
            return repl[0].upper() + repl[1:]
        return repl.lower()

    out = STRIPPED_ALBANIAN_RE.sub(_sub, normalize_text(text))
    return out, fixes


def passes_word_diff_guard(
    candidate: str,
    ref_a: str,
    ref_b: str = "",
    *,
    max_ratio: float = 0.05,
) -> bool:
    """Guard 2: Reject any Gemma chunk where word count changes by > 5% vs OCR reference."""
    cand_wc = len(normalize_text(candidate).split())
    ref_wc = max(len(normalize_text(ref_a).split()), len(normalize_text(ref_b).split()))
    if ref_wc == 0:
        return cand_wc == 0
    if cand_wc == 0:
        return False
    if ref_wc < 20:
        return abs(cand_wc - ref_wc) <= 1
    return (abs(cand_wc - ref_wc) / float(ref_wc)) <= max_ratio


def _tokenize_rover_words(text: str) -> list[str]:
    """Guard 6: Normalize to word tokens (never raw line index) so skipped headers cannot desync alignment."""
    return normalize_text(text).split()


def align_rover_sequences(vision_text: str, mlx_text: str) -> dict[str, Any]:
    """Guard 6: Align Stage 1 Vision and Stage 2 Deep MLX strictly at the normalized word-token level."""
    v_words = _tokenize_rover_words(vision_text)
    m_words = _tokenize_rover_words(mlx_text)
    if not v_words and not m_words:
        return {"segments": [], "consensus_words": 0, "conflict_spans": 0}
    if not m_words:
        return {
            "segments": [{"type": "consensus", "text": " ".join(v_words)}],
            "consensus_words": len(v_words),
            "conflict_spans": 0,
        }
    if not v_words:
        return {
            "segments": [{"type": "consensus", "text": " ".join(m_words)}],
            "consensus_words": len(m_words),
            "conflict_spans": 0,
        }

    segments: list[dict[str, Any]] = []
    consensus_words = 0
    conflict_spans = 0

    for tag, i1, i2, j1, j2 in _rover_opcodes(v_words, m_words):
        if tag == "equal":
            span_txt = " ".join(v_words[i1:i2])
            if span_txt:
                segments.append({"type": "consensus", "text": span_txt})
                consensus_words += i2 - i1
        else:
            v_span = " ".join(v_words[i1:i2])
            m_span = " ".join(m_words[j1:j2])
            segments.append({"type": "conflict", "vision": v_span, "mlx": m_span})
            conflict_spans += 1

    return {
        "segments": segments,
        "consensus_words": consensus_words,
        "conflict_spans": conflict_spans,
    }


def _rover_opcodes(vision_words: list[str], mlx_words: list[str]) -> list[tuple[str, int, int, int, int]]:
    # Ignore over-repeated alignment anchors on unusually large pages to keep ROVER bounded.
    autojunk = max(len(vision_words), len(mlx_words)) > 1000
    return difflib.SequenceMatcher(a=vision_words, b=mlx_words, autojunk=autojunk).get_opcodes()


# Guard 7: Quoted or italicized foreign phrases and IPA stay verbatim.
_VERBATIM_RE = re.compile(
    r"""(«[^»]*»|[“„][^”]*”|‘[^’]*’|"[^"\n]+"|(?<!\w)'[^'\n]+'(?!\w)"""
    r"""|\[[^\]\n]+\]|(?<!\w)/[^/\n]+/(?!\w)|(?<!\w)(?:\*{1,3}|_{1,3})[^\n*_<]+(?:\*{1,3}|_{1,3})(?!\w))"""
)
_WORD_RE = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
_HOMOGLYPH_RE = re.compile(r"\b(?:Jl|lI|1l|Il)(oj[a-zëç]*)\b|\bJL(OJ[A-ZËÇ]*)\b")


def _match_case(word: str, replacement: str) -> str:
    if word.isupper():
        return replacement.upper()
    if word.istitle():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelled("Conversion cancelled during Stage 4 OCR repair.")


def _clean_draft(
    text: str, *, albanian: bool, latin_script: bool, glossary: frozenset[str]
) -> tuple[str, int, int]:
    fixes = stripped_fixes = 0
    parts = _VERBATIM_RE.split(normalize_text(text))
    for index in range(0, len(parts), 2):
        part, _ = dehyphenate_text(parts[index], is_albanian=albanian)
        if latin_script:
            # The shared cleaner trims around ornaments. Keep whitespace at protected span boundaries.
            leading = part[:len(part) - len(part.lstrip())]
            trailing = part[len(part.rstrip()):]
            cleaned, removed = strip_stray_non_latin_artifacts(part.strip())
            if removed:
                part = leading + cleaned + trailing
        if albanian:
            # Preserve the book's confirmed names and vocabulary during deterministic cleanup.
            part, count = _restore_stripped_albanian(part, glossary)
            stripped_fixes += count
            fixes += count
            part, count = normalize_albanian_diacritics(part, protected_words=glossary)
            fixes += count

            def _repair_glyph(match: re.Match[str]) -> str:
                if match[0].lower() in glossary:
                    return match[0]
                return "LL" + match[2] if match[2] else "ll" + match[1]

            part, count = _HOMOGLYPH_RE.subn(_repair_glyph, part)
            fixes += count
        parts[index] = part
    return "".join(parts).strip(), fixes, stripped_fixes


def _lexicon_glossary(stage3_data: dict[str, Any]) -> frozenset[str]:
    lexicon = stage3_data.get("author_lexicon", {})
    metadata = stage3_data.get("metadata", {})
    protected = set(GEG_DIALECT_WORDS | PROTECTED_LOANWORDS)
    for field in ("author", "translator", "editor", "proofreader_lektor", "publisher"):
        protected.update(word.lower() for word in _WORD_RE.findall(str(metadata.get(field) or "")))
    for kind in ("proper_names", "domain_terms", "archaic_or_dialect_forms"):
        for term in lexicon.get(kind, []):
            if isinstance(term, str):
                protected.update(word.lower() for word in _WORD_RE.findall(normalize_text(term)))
    return frozenset(protected)


def _patch_candidates(
    fused_pages: list[dict[str, Any]],
    conflicts: set[str],
    glossary: frozenset[str],
    cancel_event: threading.Event | None,
) -> dict[str, dict[str, str]]:
    candidates: dict[str, dict[str, str]] = {}
    for page in fused_pages:
        _check_cancelled(cancel_event)
        # Mask protected spans before sampling too, so their words never enter the prompt.
        text = _VERBATIM_RE.sub(" ", page["text"])
        words = list(_WORD_RE.finditer(text))
        for idx, match in enumerate(words):
            word = match[0]
            key = word.lower()
            if key in candidates or key in glossary or len(word) > 48 or not word.isalpha():
                continue
            if key not in conflicts and not suspicious_word_reason(word, after_lowercase_or_comma=True):
                continue
            start = max(0, min(idx - 4, len(words) - 10))
            context = " ".join(m[0][:48] for m in words[start:start + 10])
            candidates[key] = {"word": word, "ctx": context}
    return candidates


def _resolve_patches(
    candidates: dict[str, dict[str, str]],
    glossary: frozenset[str],
    client: OllamaClient,
    deadline: float,
    progress_callback: Callable[[int, int, str], None] | None,
    cancel_event: threading.Event | None,
) -> tuple[dict[str, str], int, int, int, int]:
    # Reserve time for validated patches to be applied and written to the checkpoint.
    request_deadline = deadline - 1.0
    entries = list(candidates.items())[:MAX_BATCHES * MAX_WORDS_PER_BATCH]
    total = (len(entries) + MAX_WORDS_PER_BATCH - 1) // MAX_WORDS_PER_BATCH
    patches: dict[str, str] = {}
    batches_run = timed_out = vetoed_word_diff = vetoed_edits = 0
    for batch_index, offset in enumerate(range(0, len(entries), MAX_WORDS_PER_BATCH), start=1):
        _check_cancelled(cancel_event)
        remaining = request_deadline - time.perf_counter()
        if remaining <= 0:
            break
        batch = {
            str(idx): (key, item)
            for idx, (key, item) in enumerate(entries[offset:offset + MAX_WORDS_PER_BATCH], start=1)
        }
        detail = f"Stage 4 · Patch batch {batch_index}/{total}"
        if progress_callback is not None:
            progress_callback(batch_index, total, f"{detail} ({len(patches)} words fixed)")
        prompt = json.dumps({idx: item for idx, (_, item) in batch.items()}, ensure_ascii=False, separators=(",", ":"))
        remaining = request_deadline - time.perf_counter()
        if remaining <= 0:
            break
        batches_run += 1
        response = client.chat_json(
            prompt,
            system=_ROVER_SYSTEM_PROMPT,
            timeout=min(STAGE4_TIMEOUT_SECONDS, remaining),
            temperature=STAGE4_TEMPERATURE,
            num_ctx=STAGE4_NUM_CTX,
            num_predict=512,
            max_retries=0,
            wall_clock=True,
            keep_alive=0 if batch_index == total else 30,
        )
        _check_cancelled(cancel_event)
        if client.last_timed_out:
            timed_out += 1
        if isinstance(response, dict) and time.perf_counter() < request_deadline:
            for idx, (key, item) in batch.items():
                value = response.get(idx)
                if not isinstance(value, str):
                    continue
                replacement = normalize_text(value).strip()
                word = item["word"]
                if replacement.lower() == key:
                    continue
                # Guard 2: The patch format strengthens the existing 5% word-count lock.
                if not passes_word_diff_guard(replacement, word) or len(replacement.split()) != 1:
                    vetoed_word_diff += 1
                    continue
                if not _WORD_RE.fullmatch(replacement) or not replacement.isalpha():
                    vetoed_edits += 1
                    continue
                replacement = _match_case(word, replacement.lower())
                verdict = veto_word_replacement(word, replacement, flagged=True, protected_glossary=glossary)
                if "reason" in verdict:
                    vetoed_edits += 1
                    continue
                patches[key] = replacement.lower()
        if progress_callback is not None:
            progress_callback(batch_index, total, f"{detail} ({len(patches)} words fixed)")
        if client.last_timed_out or client.last_error:
            break
    return patches, batches_run, timed_out, vetoed_word_diff, vetoed_edits


def run_stage4_rover_fusion(
    stage1_data: dict[str, Any],
    stage2_data: dict[str, Any],
    stage3_data: dict[str, Any],
    checkpoint: CheckpointManager,
    *,
    albanian_fix: bool = True,
    ollama_client: OllamaClient | None = None,
    use_ollama: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Clean the draft, resolve unique suspect words, and write the fused Markdown."""
    t0 = time.perf_counter()
    deadline = t0 + STAGE4_BUDGET_SECONDS
    ram_during_stage4_mb = get_free_ram_mb()
    mlx_pages = stage2_data.get("pages", {})
    lang = str(stage3_data.get("metadata", {}).get("language") or "sq").lower()
    albanian = albanian_fix and lang.startswith(("sq", "bilingual"))
    latin_script = lang.startswith(("sq", "en", "bilingual"))
    glossary = _lexicon_glossary(stage3_data)
    fused_pages = []
    conflicts: set[str] = set()
    rover_conflicts = consensus_words = diacritics_repaired = stripped_fixes = 0

    for page in stage1_data.get("pages", []):
        _check_cancelled(cancel_event)
        pno = int(page.get("page", 1))
        vision = str(page.get("draft_text") or "")
        mlx = str(mlx_pages.get(str(pno), {}).get("text") or "")
        text, repairs, stripped = _clean_draft(vision or mlx, albanian=albanian, latin_script=latin_script, glossary=glossary)
        diacritics_repaired += repairs
        stripped_fixes += stripped
        if vision and mlx:
            mlx_clean, _, _ = _clean_draft(mlx, albanian=albanian, latin_script=latin_script, glossary=glossary)
            vision_words = [m[0].lower() for m in _WORD_RE.finditer(text)]
            mlx_words = [m[0].lower() for m in _WORD_RE.finditer(mlx_clean)]
            for tag, i1, i2, j1, j2 in _rover_opcodes(vision_words, mlx_words):
                if tag == "equal":
                    consensus_words += i2 - i1
                else:
                    rover_conflicts += 1
                    if tag == "replace" and i2 - i1 == j2 - j1:
                        # Whole missing or shifted passages offer weak evidence for
                        # changing individual words. Use only compatible glyph pairs.
                        conflicts.update(
                            old for old, new in zip(vision_words[i1:i2], mlx_words[j1:j2])
                            if len(old) >= 4 and abs(len(old) - len(new)) <= 3
                            and old not in glossary and is_empirical_ocr_edit(old, new)
                        )
        else:
            consensus_words += len(text.split())
        # Keep Vision's geometric divisions, footnotes, and Markdown around each word.
        fused_pages.append({"page": pno, "text": text, "blocks": page.get("blocks", [])})

    candidates = _patch_candidates(fused_pages, conflicts, glossary, cancel_event)
    patches: dict[str, str] = {}
    batches_run = timed_out_chunks = vetoed_word_diff = vetoed_edits = 0
    if candidates and use_ollama and time.perf_counter() < deadline - 1.0:
        ir = DocumentIR(blocks=[TextBlock(kind="paragraph", text=p["text"]) for p in fused_pages])
        glossary |= build_protected_glossary(ir, unverified_words=frozenset(candidates))
        candidates = {key: item for key, item in candidates.items() if key not in glossary}
        client = ollama_client
        if candidates and client is None:
            status = detect_ollama_status()
            if status.get("available") and status.get("model"):
                client = OllamaClient(model=status["model"])
        if candidates and client is not None:
            patches, batches_run, timed_out_chunks, vetoed_word_diff, vetoed_edits = _resolve_patches(
                candidates, glossary, client, deadline, progress_callback, cancel_event
            )

    if patches:
        def _apply(match: re.Match[str]) -> str:
            source = match[0]
            replacement = patches.get(source.lower())
            return _match_case(source, replacement) if replacement is not None else source

        for page in fused_pages:
            _check_cancelled(cancel_event)
            parts = _VERBATIM_RE.split(page["text"])
            parts[::2] = [_WORD_RE.sub(_apply, part) for part in parts[::2]]
            page["text"] = "".join(parts)

    conflicts_total = rover_conflicts + len(candidates) + stripped_fixes
    fused_md = "\n\n".join(p["text"] for p in fused_pages if p["text"])
    checkpoint.save_text(checkpoint.stage4_fused_path, fused_md)
    checkpoint.update_manifest(
        stage4_completed=True,
        conflicts_total=conflicts_total,
        timed_out_chunks=timed_out_chunks,
        vetoed_word_diff=vetoed_word_diff,
    )
    return {
        "stage": 4,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        "consensus_words": consensus_words,
        "conflicts_total": conflicts_total,
        "conflicts_resolved_llm": len(patches),
        "vetoed_word_diff": vetoed_word_diff,
        "vetoed_edits": vetoed_edits,
        "llm_batches": batches_run,
        "timed_out_chunks": timed_out_chunks,
        "diacritics_repaired": diacritics_repaired,
        "ram_during_stage4_mb": ram_during_stage4_mb,
        "fused_pages": fused_pages,
        "fused_md": fused_md,
    }


__all__ = [
    "MAX_WORDS_PER_BATCH",
    "STAGE4_NUM_CTX",
    "STAGE4_TEMPERATURE",
    "STAGE4_TIMEOUT_SECONDS",
    "STRIPPED_ALBANIAN_RE",
    "align_rover_sequences",
    "passes_word_diff_guard",
    "run_stage4_rover_fusion",
]
