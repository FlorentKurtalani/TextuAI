"""Shared minimal-edit OCR proofreading & 5% word-diff anti-hallucination helper for Phase 3 AI plugins.

Zero third-party dependencies (stdlib `urllib.request` + `json` only).
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Callable

from core.ir import DocumentIR, normalize_text

DEFAULT_TIMEOUT_SECONDS = 45.0
MAX_WORDS_PER_BATCH = 800

PROOFREAD_SYSTEM_PROMPT = (
    "You are a strict minimal-edit OCR proofreader for Albanian and English books. "
    "HARD RULES:\n"
    "1. Fix ONLY obvious OCR character typos, missing Albanian diacritics (`ë`/`ç`), and broken hyphens.\n"
    "2. NEVER paraphrase, NEVER rewrite prose, NEVER modernize archaic/dialectal Albanian.\n"
    "3. Keep the EXACT same word count (<= 5% deviation max).\n"
    "4. NEVER alter Latin, English, French, or German terms, proper names, or foreign quotes.\n"
    "Return ONLY valid JSON: {\"blocks\": {\"<id>\": \"<corrected_text>\"}}."
)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def passes_word_diff_guard(candidate: str, original: str, *, max_ratio: float = 0.05) -> bool:
    """Reject any AI output where word count deviates by > 5% from the OCR original."""
    c_wc = len(normalize_text(candidate).split())
    o_wc = len(normalize_text(original).split())
    if o_wc == 0:
        return c_wc == 0
    if c_wc == 0:
        return False
    if o_wc < 20:
        return abs(c_wc - o_wc) <= 1
    return (abs(c_wc - o_wc) / float(o_wc)) <= max_ratio


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = normalize_text(raw_text).strip()
    if not text:
        return None
    m = _JSON_FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def http_post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any] | None:
    req_headers = {"Content-Type": "application/json; charset=utf-8"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
        return None


def proofread_document_with_caller(
    doc: DocumentIR,
    *,
    plugin_id: str,
    model_name: str,
    call_json_fn: Callable[[str, str], dict[str, Any] | None],
) -> DocumentIR:
    """Batch eligible paragraph blocks (<= 800 words/batch) through an AI JSON caller with 5% veto."""
    eligible: list[tuple[int, str]] = [
        (idx, blk.text)
        for idx, blk in enumerate(doc.blocks)
        if blk.kind in ("paragraph", "footnote") and len(blk.text.strip()) >= 12
    ]
    if not eligible:
        doc.extensions[plugin_id] = {"model": model_name, "blocks_repaired": 0, "vetoed": 0, "batches": 0}
        return doc

    batches: list[list[tuple[int, str]]] = []
    cur: list[tuple[int, str]] = []
    cur_words = 0
    for idx, txt in eligible:
        wc = max(1, len(txt.split()))
        if cur and (cur_words + wc > MAX_WORDS_PER_BATCH or len(cur) >= 16):
            batches.append(cur)
            cur = []
            cur_words = 0
        cur.append((idx, txt))
        cur_words += wc
    if cur:
        batches.append(cur)

    repaired = 0
    vetoed = 0
    timed_out_batches = 0

    for batch in batches:
        payload_lines = "\n".join(f'"{idx}": {json.dumps(txt, ensure_ascii=False)}' for idx, txt in batch)
        user_prompt = (
            f"Language: {doc.metadata.language or 'sq'}\n"
            "Fix ONLY OCR typos, missing Albanian ë/ç, and broken hyphens in the JSON blocks below. "
            "Return JSON {\"blocks\": {\"<id>\": \"<corrected>\"}}:\n{\n"
            + payload_lines
            + "\n}"
        )
        resp = call_json_fn(PROOFREAD_SYSTEM_PROMPT, user_prompt)
        if not isinstance(resp, dict):
            timed_out_batches += 1
            continue
        blocks_map = resp.get("blocks") if isinstance(resp.get("blocks"), dict) else resp
        for idx, orig_txt in batch:
            cand = blocks_map.get(str(idx))
            if not isinstance(cand, str) or not cand.strip():
                continue
            cand_clean = normalize_text(cand).strip()
            if cand_clean == orig_txt.strip():
                continue
            if passes_word_diff_guard(cand_clean, orig_txt, max_ratio=0.05):
                doc.blocks[idx].text = cand_clean
                repaired += 1
            else:
                vetoed += 1

    doc.extensions[plugin_id] = {
        "model": model_name,
        "blocks_repaired": repaired,
        "vetoed": vetoed,
        "batches": len(batches),
        "fallback_batches": timed_out_batches,
    }
    return doc


__all__ = [
    "DEFAULT_TIMEOUT_SECONDS",
    "MAX_WORDS_PER_BATCH",
    "PROOFREAD_SYSTEM_PROMPT",
    "extract_json_object",
    "http_post_json",
    "passes_word_diff_guard",
    "proofread_document_with_caller",
]
