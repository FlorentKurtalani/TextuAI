"""Stage 4 — ROVER Sequence Alignment + Noisy-Channel Bayesian Conflict Resolution.

For every page having both Stage 1 (Apple Vision) and Stage 2 (Deep MLX), aligns word sequences
via dynamic programming (`difflib.SequenceMatcher`):
  - Consensus Fast-Path: matching spans pass through directly with 0 LLM tokens.
  - Conflict & Diacritic Tie-Breaker: sends ONLY disagreement spans + low-confidence Albanian
    `ë/ç` candidates in bounded batches (<= 800 words/batch) to Ollama `gemma4:31b`
    (`think: false`, `num_ctx: 8192`, `temperature: 0.15`, 45s timeout, max 1 retry)
    conditioned on `stage3_book_dna.json`'s `author_lexicon`.
  - Graceful Timeout Fallback: if any batch times out, falls back immediately to the best OCR
    consensus text and records `timed_out_chunks` (never freezes).
"""

from __future__ import annotations

import difflib
import re
import threading
import time
from typing import Any, Callable

from backend.cascade.checkpoints import CheckpointManager, get_free_ram_mb
from backend.cleaner.albanian import normalize_albanian_diacritics
from backend.cognitive.ollama_client import OllamaClient, detect_ollama_status
from backend.ir import ConversionCancelled, normalize_text

STAGE4_TIMEOUT_SECONDS = 45.0
STAGE4_NUM_CTX = 8192
STAGE4_TEMPERATURE = 0.15
MAX_WORDS_PER_BATCH = 800

_ROVER_SYSTEM_PROMPT = (
    "You are a precision OCR conflict resolver using a Noisy-Channel Bayesian prior from the book's author lexicon. "
    "You are given short OCR conflict items where Vision OCR (A) and Deep MLX OCR (B) disagree, or where an Albanian "
    "diacritic (ë/ç) is uncertain. Pick or minimally repair ONLY the OCR error while preserving the author's exact "
    "wording, dialect, and proper names from the lexicon. NEVER paraphrase or summarize. "
    "Return ONLY valid JSON: {\"resolutions\": {\"<id>\": \"<clean_text>\"}}."
)

_UNCERTAIN_DIACRITIC_RE = re.compile(r"[ěĕėèéêẽğćčşţł]|(?<=\s)[J1][a-zëç]{2,}")


def align_rover_sequences(vision_text: str, mlx_text: str) -> dict[str, Any]:
    """Align Stage 1 Vision and Stage 2 Deep MLX word sequences via DP (`SequenceMatcher`).

    Returns structured segments:
      - `{"type": "consensus", "text": "..."}` (0 LLM tokens needed)
      - `{"type": "conflict", "vision": "...", "mlx": "..."}` (routed to tie-breaker)
    """
    v_words = normalize_text(vision_text).split()
    m_words = normalize_text(mlx_text).split()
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

    matcher = difflib.SequenceMatcher(a=v_words, b=m_words, autojunk=False)
    segments: list[dict[str, Any]] = []
    consensus_words = 0
    conflict_spans = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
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


def _choose_best_ocr_fallback(vision_span: str, mlx_span: str) -> str:
    """Deterministic tie-breaker when LLM is unavailable or a batch times out."""
    v = normalize_text(vision_span).strip()
    m = normalize_text(mlx_span).strip()
    if not v:
        return m
    if not m:
        return v
    # Prefer the candidate with fewer OCR noise artifacts and valid Albanian diacritics
    v_noise = len(_UNCERTAIN_DIACRITIC_RE.findall(v))
    m_noise = len(_UNCERTAIN_DIACRITIC_RE.findall(m))
    if m_noise < v_noise:
        return m
    if v_noise < m_noise:
        return v
    # Deep MLX generally wins on degraded scanned pages when lengths are comparable
    if 0.6 <= (len(m) / max(1, len(v))) <= 1.5:
        return m
    return v


def _resolve_conflict_batches(
    conflicts: list[dict[str, Any]],
    author_lexicon: dict[str, Any],
    client: OllamaClient | None,
    *,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[dict[str, str], int, int, int]:
    """Resolve conflict spans in bounded <=800-word batches via Ollama with 45s timeout fallback.

    Returns ``(resolved_map, resolved_by_llm_count, batches_run, timed_out_chunks)``.
    """
    resolved: dict[str, str] = {}
    if not conflicts:
        return resolved, 0, 0, 0

    # Group conflicts into bounded batches <= MAX_WORDS_PER_BATCH words.
    batches: list[list[dict[str, Any]]] = []
    cur_batch: list[dict[str, Any]] = []
    cur_words = 0
    for item in conflicts:
        item_words = len(item["vision"].split()) + len(item["mlx"].split()) + len(item.get("context", "").split())
        if cur_batch and (cur_words + item_words > MAX_WORDS_PER_BATCH or len(cur_batch) >= 24):
            batches.append(cur_batch)
            cur_batch = []
            cur_words = 0
        cur_batch.append(item)
        cur_words += max(1, item_words)
    if cur_batch:
        batches.append(cur_batch)

    lex_terms = (
        list(author_lexicon.get("proper_names", [])[:20])
        + list(author_lexicon.get("domain_terms", [])[:20])
        + list(author_lexicon.get("archaic_or_dialect_forms", [])[:15])
    )
    lex_line = ", ".join(lex_terms) if lex_terms else "(none)"

    resolved_llm = 0
    timed_out_chunks = 0
    batches_run = 0

    for b_idx, batch in enumerate(batches, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise ConversionCancelled("Conversion cancelled during Stage 4 ROVER resolution.")
        if progress_callback is not None:
            progress_callback(b_idx, len(batches), "stage4_rover")

        if client is None:
            for item in batch:
                resolved[item["id"]] = _choose_best_ocr_fallback(item["vision"], item["mlx"])
            continue

        batches_run += 1
        items_payload = [
            {
                "id": it["id"],
                "vision": it["vision"],
                "mlx": it["mlx"],
                "context": it.get("context", ""),
            }
            for it in batch
        ]
        prompt = (
            f"Author lexicon (preserve exact spellings): {lex_line}\n\n"
            f"Resolve these OCR conflicts and return JSON {{\"resolutions\": {{\"<id>\": \"<clean>\"}}}}:\n"
            + "\n".join(
                f"- id={it['id']} | Vision=\"{it['vision']}\" | MLX=\"{it['mlx']}\" | Context=\"{it['context']}\""
                for it in items_payload
            )
        )
        resp = client.chat_json(
            prompt,
            system=_ROVER_SYSTEM_PROMPT,
            timeout=STAGE4_TIMEOUT_SECONDS,
            temperature=STAGE4_TEMPERATURE,
            num_ctx=STAGE4_NUM_CTX,
            max_retries=1,
        )
        if client.last_timed_out:
            timed_out_chunks += 1

        res_dict = resp.get("resolutions") if isinstance(resp, dict) else None
        if not isinstance(res_dict, dict):
            res_dict = resp if isinstance(resp, dict) else {}

        for item in batch:
            cand = res_dict.get(item["id"])
            fallback = _choose_best_ocr_fallback(item["vision"], item["mlx"])
            if isinstance(cand, str) and cand.strip():
                cand_clean = normalize_text(cand).strip()
                # Anti-hallucination length guard: never accept runaway expansion
                max_ref = max(len(item["vision"]), len(item["mlx"]), 12)
                if len(cand_clean) <= max_ref * 2 + 24:
                    resolved[item["id"]] = cand_clean
                    resolved_llm += 1
                    continue
            resolved[item["id"]] = fallback

    return resolved, resolved_llm, batches_run, timed_out_chunks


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
    """Execute Stage 4 (ROVER Alignment + Noisy-Channel Conflict Resolution) and write `stage4_fused.md`."""
    t0 = time.perf_counter()
    ram_during_stage4_mb = get_free_ram_mb()

    pages = stage1_data.get("pages", [])
    mlx_pages: dict[str, dict[str, Any]] = stage2_data.get("pages", {})
    author_lexicon: dict[str, Any] = stage3_data.get("author_lexicon", {})
    lang = str(stage3_data.get("metadata", {}).get("language") or "sq")
    is_albanian = lang.lower().startswith("sq")

    client: OllamaClient | None = None
    if use_ollama:
        if ollama_client is not None:
            client = ollama_client
        else:
            st = detect_ollama_status()
            if st.get("available") and st.get("model"):
                client = OllamaClient(model=st["model"])

    page_plans: list[dict[str, Any]] = []
    all_conflicts: list[dict[str, Any]] = []
    total_consensus_words = 0
    total_diacritics_repaired = 0
    conflict_seq = 0

    for p in pages:
        if cancel_event is not None and cancel_event.is_set():
            raise ConversionCancelled("Conversion cancelled during Stage 4 alignment.")
        pno = int(p.get("page", 1))
        vision_draft = str(p.get("draft_text") or "").strip()
        mlx_entry = mlx_pages.get(str(pno))
        mlx_text = str(mlx_entry.get("text") or "").strip() if isinstance(mlx_entry, dict) else ""

        if mlx_text and vision_draft:
            aligned = align_rover_sequences(vision_draft, mlx_text)
            total_consensus_words += aligned["consensus_words"]
            segs = aligned["segments"]
            for idx, seg in enumerate(segs):
                if seg["type"] == "conflict":
                    conflict_seq += 1
                    cid = f"p{pno}_c{conflict_seq}"
                    prev_ctx = segs[idx - 1]["text"][-40:] if idx > 0 and segs[idx - 1]["type"] == "consensus" else ""
                    next_ctx = segs[idx + 1]["text"][:40] if idx + 1 < len(segs) and segs[idx + 1]["type"] == "consensus" else ""
                    seg["id"] = cid
                    all_conflicts.append(
                        {
                            "id": cid,
                            "page": pno,
                            "vision": seg["vision"],
                            "mlx": seg["mlx"],
                            "context": f"{prev_ctx} [...] {next_ctx}".strip(),
                        }
                    )
            page_plans.append({"page": pno, "mode": "rover", "segments": segs, "blocks": p.get("blocks", [])})
        else:
            # High-confidence Stage 1 Vision page (0 MLX, 0 LLM tokens unless noisy diacritics remain)
            txt = vision_draft
            if albanian_fix and is_albanian and txt:
                txt, d_fixes = normalize_albanian_diacritics(txt)
                total_diacritics_repaired += d_fixes
            total_consensus_words += len(txt.split())
            page_plans.append({"page": pno, "mode": "vision_fastpath", "text": txt, "blocks": p.get("blocks", [])})

    resolved_map, resolved_llm, batches_run, timed_out_chunks = _resolve_conflict_batches(
        all_conflicts,
        author_lexicon,
        client,
        cancel_event=cancel_event,
        progress_callback=progress_callback,
    )

    fused_pages: list[dict[str, Any]] = []
    for plan in page_plans:
        pno = plan["page"]
        if plan["mode"] == "rover":
            pieces: list[str] = []
            for seg in plan["segments"]:
                if seg["type"] == "consensus":
                    pieces.append(seg["text"])
                else:
                    pieces.append(resolved_map.get(seg["id"], _choose_best_ocr_fallback(seg["vision"], seg["mlx"])))
            fused_txt = normalize_text(" ".join(x for x in pieces if x)).strip()
            if albanian_fix and is_albanian and fused_txt:
                fused_txt, d_fixes = normalize_albanian_diacritics(fused_txt)
                total_diacritics_repaired += d_fixes
        else:
            fused_txt = plan["text"]

        fused_pages.append({"page": pno, "text": fused_txt, "blocks": plan["blocks"]})

    fused_md = normalize_text("\n\n".join(fp["text"] for fp in fused_pages if fp["text"])).strip()
    checkpoint.save_text(checkpoint.stage4_fused_path, fused_md)
    checkpoint.update_manifest(
        stage4_completed=True,
        conflicts_total=len(all_conflicts),
        timed_out_chunks=timed_out_chunks,
    )

    return {
        "stage": 4,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        "consensus_words": total_consensus_words,
        "conflicts_total": len(all_conflicts),
        "conflicts_resolved_llm": resolved_llm,
        "llm_batches": batches_run,
        "timed_out_chunks": timed_out_chunks,
        "diacritics_repaired": total_diacritics_repaired,
        "ram_during_stage4_mb": ram_during_stage4_mb,
        "fused_pages": fused_pages,
        "fused_md": fused_md,
    }


__all__ = [
    "MAX_WORDS_PER_BATCH",
    "STAGE4_NUM_CTX",
    "STAGE4_TEMPERATURE",
    "STAGE4_TIMEOUT_SECONDS",
    "align_rover_sequences",
    "run_stage4_rover_fusion",
]
