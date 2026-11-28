"""Stage 3 — Book DNA & Noisy-Channel Author Lexicon Extraction (Ollama `gemma4:31b`, `think: false`).

Reads ONLY lightweight excerpts from `stage1_draft.txt` + `stage1_vision.json` (first 10 pages +
TOC + evenly-sampled body excerpts + geometric H1/H2 candidates) and extracts structured JSON
(`stage3_book_dna.json`):
  - Metadata (`title`, `author`, `author_sort`, `language`, `publisher`, `year`, `description`, ...)
  - Structural outline (`H1` / `H2` / `H3` hierarchy)
  - `author_lexicon` (proper names, recurring domain terms, archaic/regional Albanian forms, hyphenation)
"""

from __future__ import annotations

import re
import threading
import time
from collections import Counter
from typing import Any, Callable

from backend.cascade.checkpoints import CheckpointManager, get_free_ram_mb
from backend.cascade.stage2_deep import STRIPPED_ALBANIAN_RE
from backend.cognitive.comprehension import comprehend_book
from backend.cognitive.ollama_client import OllamaClient, detect_ollama_status
from backend.cognitive.suspicious import suspicious_word_reason
from backend.ir import ConversionCancelled, DocumentIR, DocumentMetadata, TextBlock, detect_language, normalize_text
from backend.metadata.rename import format_author_sort

STAGE3_TIMEOUT_SECONDS = 35.0
STAGE3_NUM_CTX = 4096
STAGE3_TEMPERATURE = 0.15

_DNA_SYSTEM_PROMPT = (
    "You are an archival book editor and lexicographer analyzing excerpts of a scanned book. "
    "NEVER hallucinate facts outside the provided text. "
    "STRICT ROLE SEPARATION: `Kolana / Seri` -> `series` (never title); "
    "`Përkthyer nga / Përktheu` -> `translator` (never author); "
    "`Drejtues / Redaktor` -> `editor` (never author); "
    "`Botues / Shtëpia Botuese` -> `publisher` (never title). "
    "Return ONLY valid JSON with keys: metadata, outline, author_lexicon."
)

_PROPER_NOUN_RE = re.compile(r"\b[A-ZËÇÀ-ÖØ-Þ][a-zëçà-öø-ÿ]{2,}(?:\s+[A-ZËÇÀ-ÖØ-Þ][a-zëçà-öø-ÿ]{2,})?\b")


def _build_lightweight_book_sample(stage1_data: dict[str, Any], max_chars: int = 2800) -> tuple[str, list[dict[str, Any]]]:
    """Select first 10 pages + TOC + up to 4 evenly-spaced body samples + H1/H2 candidates."""
    pages = stage1_data.get("pages", [])
    heading_candidates: list[dict[str, Any]] = []
    for p in pages:
        pno = int(p.get("page", 1))
        for blk in p.get("blocks", []):
            if blk.get("tag") in ("H1", "H2"):
                heading_candidates.append({"page": pno, "level": blk["tag"], "text": blk["text"]})

    selected_indices: list[int] = []
    n = len(pages)
    # First 10 pages (front matter, colophon, TOC, opening chapter)
    for i in range(min(10, n)):
        selected_indices.append(i)
    # Evenly-spaced body samples if book is longer than 10 pages
    if n > 10:
        for frac in (0.25, 0.50, 0.75, 0.92):
            idx = min(n - 1, max(10, int(n * frac)))
            if idx not in selected_indices:
                selected_indices.append(idx)

    chunks: list[str] = []
    excerpt_chars = (max_chars - 800) // max(1, len(selected_indices))
    for idx in selected_indices:
        p = pages[idx]
        pno = int(p.get("page", idx + 1))
        txt = str(p.get("draft_text") or "").strip()
        if not txt:
            continue
        chunks.append(f"=== PAGE {pno} ===\n{txt[:excerpt_chars]}")

    if heading_candidates:
        h_lines = "\n".join(f"- [{h['level']} p.{h['page']}] {h['text']}" for h in heading_candidates[:40])
        chunks.append(f"=== GEOMETRIC HEADING CANDIDATES ===\n{h_lines[:480]}")

    return "\n\n".join(chunks)[:max_chars], heading_candidates


def _is_lexicon_term(term: str) -> bool:
    return all(
        not (suspicious_word_reason(word, after_lowercase_or_comma=True) or STRIPPED_ALBANIAN_RE.fullmatch(word))
        for word in re.findall(r"[^\W\d_]+", term)
    )


def _deterministic_dna_fallback(
    stage1_data: dict[str, Any],
    source_filename: str,
    heading_candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build deterministic Book DNA + Author Lexicon using Layer 0 comprehension & lexical frequencies."""
    pages = stage1_data.get("pages", [])
    blocks: list[TextBlock] = []
    all_text_parts: list[str] = []

    for p in pages[:15]:
        pno = int(p.get("page", 1))
        raw_lines = p.get("lines") or []
        if raw_lines:
            # Preserve exact per-line breaks on opening pages so multi-line colophons
            # (`Përkthyer nga anglishtja\nVirgjil Muçi`, `Drejtues i kolanës\nArben Imami`) parse cleanly.
            for ln in raw_lines:
                txt = str(ln.get("text") or "").strip()
                if not txt:
                    continue
                tag = ln.get("tag", "BODY")
                kind = "heading" if tag in ("H1", "H2") else ("footnote" if tag == "FOOTNOTE" else "paragraph")
                level = 1 if tag == "H1" else (2 if tag == "H2" else 0)
                bbox = ln.get("bbox")
                fs = float(bbox[3]) * 600.0 if isinstance(bbox, (list, tuple)) and len(bbox) == 4 else 11.0
                blocks.append(
                    TextBlock(kind=kind, level=level, text=txt, page=pno, is_ocr=bool(p.get("is_ocr")), font_size=fs)
                )
                all_text_parts.append(txt)
        else:
            for blk in p.get("blocks", []):
                txt = str(blk.get("text") or "").strip()
                if not txt:
                    continue
                tag = blk.get("tag", "BODY")
                kind = "heading" if tag in ("H1", "H2") else ("footnote" if tag == "FOOTNOTE" else "paragraph")
                level = 1 if tag == "H1" else (2 if tag == "H2" else 0)
                blocks.append(TextBlock(kind=kind, level=level, text=txt, page=pno, is_ocr=bool(p.get("is_ocr"))))
                all_text_parts.append(txt)

    ir = DocumentIR(
        metadata=DocumentMetadata(
            source_format="pdf",
            source_filename=source_filename,
            page_count=len(pages),
        ),
        blocks=blocks,
    )
    intel = comprehend_book(ir, use_ollama=False)
    sample_text = "\n".join(all_text_parts)
    lang = intel.language or (detect_language(sample_text) if sample_text else "sq")

    # Mine recurring proper names & domain terms deterministically across Stage 1 draft
    full_draft = "\n".join(str(p.get("draft_text") or "") for p in pages)
    proper_counts = Counter(_PROPER_NOUN_RE.findall(full_draft))
    proper_names = [w for w, c in proper_counts.most_common(40) if c >= 2 and len(w) >= 3 and _is_lexicon_term(w)][:25]

    word_counts = Counter(re.findall(r"\b[a-zëç]{6,}\b", full_draft.lower()))
    domain_terms = [w for w, c in word_counts.most_common(40) if c >= 3 and _is_lexicon_term(w)][:25]

    metadata = {
        "title": intel.title,
        "subtitle": intel.subtitle,
        "author": intel.author,
        "author_sort": format_author_sort(intel.author) if intel.author else "",
        "translator": intel.translator,
        "editor": intel.editor,
        "proofreader_lektor": intel.proofreader_lektor,
        "publisher": intel.publisher,
        "year": intel.year,
        "series": intel.series,
        "language": lang,
        "description": intel.description,
    }
    outline = [
        {"level": h["level"], "title": h["text"], "page": h["page"]}
        for h in heading_candidates[:50]
    ]
    return {
        "metadata": metadata,
        "outline": outline,
        "author_lexicon": {
            "proper_names": proper_names,
            "domain_terms": domain_terms,
            "archaic_or_dialect_forms": [],
            "hyphenation_rules": [],
        },
        "evidence": dict(intel.evidence),
    }


def run_stage3_book_dna(
    stage1_data: dict[str, Any],
    checkpoint: CheckpointManager,
    *,
    source_filename: str = "",
    ollama_client: OllamaClient | None = None,
    use_ollama: bool = True,
    on_metadata_ready: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Execute Stage 3 (Book DNA & Author Lexicon) and persist `stage3_book_dna.json`."""
    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelled("Conversion cancelled before Stage 3.")

    t0 = time.perf_counter()
    deadline = t0 + STAGE3_TIMEOUT_SECONDS
    ram_during_stage3_mb = get_free_ram_mb()

    sample_text, heading_candidates = _build_lightweight_book_sample(stage1_data)
    base_dna = _deterministic_dna_fallback(stage1_data, source_filename, heading_candidates)

    engine_used = "heuristics"
    timed_out = False

    if use_ollama and sample_text.strip():
        client = ollama_client
        if client is None:
            st = detect_ollama_status()
            if st.get("available") and st.get("model"):
                client = OllamaClient(model=st["model"])

        if client is not None:
            target_model = client.resolve_model()
            remaining = deadline - time.perf_counter()
            if target_model and remaining > 0:
                verified = ", ".join(
                    f"{key}={value}" for key, value in base_dna["metadata"].items()
                    if value and key not in ("title", "description")
                )
                prompt = (
                    f"Original filename hint: {source_filename}\n\n"
                    f"Metadata found by the local parser (omit verified fields): {verified or 'none'}\n"
                    "Return only missing, evidence-backed book DNA. In metadata include title, and "
                    "a description of at most 18 words in the book's language. Add missing author, "
                    "subtitle, translator, editor, publisher, year, series, or language (sq/en) only if explicit. "
                    "In outline include at most two key entries (level, title, page). In author_lexicon include "
                    "up to two important unfamiliar spellings total (proper_names, domain_terms, "
                    "archaic_or_dialect_forms). Omit empty fields. Write compact JSON.\n\n"
                    + sample_text
                )
                resp = client.chat_json(
                    prompt,
                    system=_DNA_SYSTEM_PROMPT,
                    timeout=remaining,
                    temperature=STAGE3_TEMPERATURE,
                    num_ctx=STAGE3_NUM_CTX,
                    max_retries=0,
                    num_predict=512,
                    wall_clock=True,
                    keep_alive=30,
                )
                if cancel_event is not None and cancel_event.is_set():
                    raise ConversionCancelled("Conversion cancelled during Stage 3.")
                timed_out = bool(client.last_timed_out)
                if isinstance(resp, dict):
                    engine_used = f"ollama:{target_model}"
                    raw_meta = resp.get("metadata")
                    if isinstance(raw_meta, dict):
                        for key in (
                            "title",
                            "subtitle",
                            "author",
                            "author_sort",
                            "translator",
                            "editor",
                            "publisher",
                            "year",
                            "series",
                            "language",
                            "description",
                        ):
                            val = raw_meta.get(key)
                            if isinstance(val, str) and val.strip():
                                # Keep strict deterministic role separation if deterministic already caught translator/editor
                                cleaned = normalize_text(val).strip()
                                if key == "author" and cleaned.lower() in {
                                    base_dna["metadata"].get("translator", "").lower(),
                                    base_dna["metadata"].get("editor", "").lower(),
                                }:
                                    continue
                                if not base_dna["metadata"].get(key) or key in ("description", "title", "author", "language"):
                                    base_dna["metadata"][key] = cleaned
                        if base_dna["metadata"].get("author") and not base_dna["metadata"].get("author_sort"):
                            base_dna["metadata"]["author_sort"] = format_author_sort(base_dna["metadata"]["author"])

                    raw_outline = resp.get("outline")
                    if isinstance(raw_outline, list) and raw_outline:
                        clean_outline: list[dict[str, Any]] = []
                        for item in raw_outline[:80]:
                            if isinstance(item, dict) and str(item.get("title") or "").strip():
                                lvl = str(item.get("level") or "H2").upper()
                                if lvl not in ("H1", "H2", "H3"):
                                    lvl = "H2"
                                clean_outline.append(
                                    {
                                        "level": lvl,
                                        "title": normalize_text(str(item["title"])).strip(),
                                        "page": item["page"] if isinstance(item.get("page"), int) else 1,
                                    }
                                )
                        if clean_outline:
                            base_dna["outline"] = clean_outline

                    raw_lex = resp.get("author_lexicon")
                    if isinstance(raw_lex, dict):
                        for lx_key in ("proper_names", "domain_terms", "archaic_or_dialect_forms", "hyphenation_rules"):
                            vals = raw_lex.get(lx_key)
                            if isinstance(vals, list):
                                merged = list(dict.fromkeys(
                                    base_dna["author_lexicon"].get(lx_key, [])
                                    + [normalize_text(v).strip() for v in vals
                                       if isinstance(v, str) and v.strip() and _is_lexicon_term(v)]
                                ))
                                base_dna["author_lexicon"][lx_key] = merged[:40]

    payload: dict[str, Any] = {
        "stage": 3,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        "engine": engine_used,
        "timed_out": timed_out,
        "ram_during_stage3_mb": ram_during_stage3_mb,
        "metadata": base_dna["metadata"],
        "outline": base_dna["outline"],
        "author_lexicon": base_dna["author_lexicon"],
        "evidence": base_dna.get("evidence", {}),
    }
    checkpoint.save_json(checkpoint.stage3_dna_path, payload)
    checkpoint.update_manifest(stage3_completed=True, dna_engine=engine_used)

    if on_metadata_ready is not None:
        on_metadata_ready(dict(payload["metadata"]))

    return payload


__all__ = [
    "STAGE3_NUM_CTX",
    "STAGE3_TEMPERATURE",
    "STAGE3_TIMEOUT_SECONDS",
    "run_stage3_book_dna",
]
