"""TextuAI v2.0.0 4-Layer `90/9/1` Cognitive Book Engine with anti-hallucination guardrails."""

from __future__ import annotations

from backend.cognitive.comprehension import comprehend_book, verify_verbatim_evidence
from backend.cognitive.edit_veto import (
    OCR_CONFUSION_PAIRS,
    apply_edit_veto,
    levenshtein_distance,
    repair_suspicious_sentences,
)
from backend.cognitive.ollama_client import (
    OllamaClient,
    detect_ollama_status,
    get_ollama_url,
)
from backend.cognitive.pipeline import run_cognitive_pipeline
from backend.cognitive.structure_audit import audit_heading_sequence
from backend.cognitive.suspicious import (
    GEG_DIALECT_WORDS,
    KNOWN_OCR_CONFUSIONS,
    NON_ALBANIAN_OCR_CHARS,
    build_protected_glossary,
    detect_suspicious_spans,
    selective_mlx_reread_crops,
)

__all__ = [
    "GEG_DIALECT_WORDS",
    "KNOWN_OCR_CONFUSIONS",
    "NON_ALBANIAN_OCR_CHARS",
    "OCR_CONFUSION_PAIRS",
    "OllamaClient",
    "apply_edit_veto",
    "audit_heading_sequence",
    "build_protected_glossary",
    "comprehend_book",
    "detect_ollama_status",
    "detect_suspicious_spans",
    "get_ollama_url",
    "levenshtein_distance",
    "repair_suspicious_sentences",
    "run_cognitive_pipeline",
    "selective_mlx_reread_crops",
    "verify_verbatim_evidence",
]
