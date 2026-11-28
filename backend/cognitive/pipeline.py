"""4-Layer `90/9/1` Cognitive Book Engine Orchestrator for TextuAI v2.0.0.

Executes in strict anti-hallucination order:
- Layer 0: Evidence-Quoted Book Comprehension & Unified Colophon (`comprehend_book`).
- Layer 1: Suspicious-Span Detector (`detect_suspicious_spans`) & Per-Book Protected Glossary (`build_protected_glossary`).
- Layer 2: 9% Selective Apple MLX Crop Re-Read (`selective_mlx_reread_crops`).
- Layer 3: 1% Constrained Local LLM / Empirical OCR Repair strictly gated by `EditVeto` (`repair_suspicious_sentences`).
- Sequence Auditor: 3-Filter Structural Heading Sequence Auditor (`audit_heading_sequence`).
"""

from __future__ import annotations

import threading
from pathlib import Path

from backend.cognitive.comprehension import comprehend_book
from backend.cognitive.edit_veto import repair_suspicious_sentences
from backend.cognitive.ollama_client import OllamaClient, detect_ollama_status
from backend.cognitive.structure_audit import audit_heading_sequence
from backend.cognitive.suspicious import (
    build_protected_glossary,
    detect_suspicious_spans,
    selective_mlx_reread_crops,
)
from backend.ir import ConversionCancelled, DocumentIR


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelled("Conversion cancelled by user.")


def run_cognitive_pipeline(
    ir: DocumentIR,
    *,
    pdf_path: Path | None = None,
    enable_mlx_reread: bool = True,
    use_ollama: bool = True,
    cancel_event: threading.Event | None = None,
) -> DocumentIR:
    """Run the full 4-Layer `90/9/1` Cognitive Book Engine on ``ir`` in-place."""
    _check_cancelled(cancel_event)

    ir.ai_audit.mode = "cognitive"

    ollama_client: OllamaClient | None = None
    if use_ollama:
        status = detect_ollama_status()
        if status.get("available") and status.get("model"):
            ollama_client = OllamaClient(model=status["model"])
            ir.ai_audit.llm_engine = str(status["model"])
        else:
            ir.ai_audit.llm_engine = "none"
    else:
        ir.ai_audit.llm_engine = "none"

    # Layer 0: Evidence-Quoted Book Comprehension & Unified Colophon
    _check_cancelled(cancel_event)
    comprehend_book(
        ir,
        ollama_client=ollama_client,
        use_ollama=bool(use_ollama and ollama_client is not None),
    )

    # Layer 1: Suspicious-Span Detector + Per-Book Protected Glossary
    _check_cancelled(cancel_event)
    if ir.ai_audit.pages_vision == 0:
        ocr_pages = {b.page for b in ir.blocks if b.is_ocr and b.page is not None}
        ir.ai_audit.pages_vision = len(ocr_pages)

    suspicious_map = detect_suspicious_spans(ir)
    suspicious_count = sum(len(v) for v in suspicious_map.values())
    protected_glossary = build_protected_glossary(ir)
    ir.ai_audit.protected_glossary_count = len(protected_glossary)

    # Layer 2 (9%): Selective Apple MLX Crop Re-Read on flagged OCR lines
    _check_cancelled(cancel_event)
    crops_reread = selective_mlx_reread_crops(
        ir,
        suspicious_map,
        pdf_path=pdf_path,
        enable_mlx=enable_mlx_reread,
        cancel_event=cancel_event,
    )
    if crops_reread > 0:
        suspicious_map = detect_suspicious_spans(ir)

    # Layer 3 (1%): Constrained Repair strictly gated by EditVeto
    _check_cancelled(cancel_event)
    accepted_count = repair_suspicious_sentences(
        ir,
        suspicious_map,
        protected_glossary,
        ollama_client=ollama_client,
        use_ollama=bool(use_ollama and ollama_client is not None),
    )

    # Structural Sequence Auditor (3-Filter Heading Recovery)
    _check_cancelled(cancel_event)
    audit_heading_sequence(
        ir,
        ollama_client=ollama_client,
        use_ollama=bool(use_ollama and ollama_client is not None),
    )

    # Record explicit 4-step pipeline execution checklist for AI Audit UI transparency
    comp_eng = ir.ai_audit.comprehension_engine or "heuristics"
    comp_fields_count = len(ir.ai_audit.colophon_fields)
    ir.ai_audit.pipeline_steps = [
        {
            "id": "layer0",
            "name": "Layer 0: Book Comprehension",
            "status": "done",
            "engine": comp_eng,
            "detail": f"{comp_eng} · {comp_fields_count} fields",
        },
        {
            "id": "layer1",
            "name": "Layer 1: Vision Base",
            "status": "done",
            "engine": "vision" if ir.ai_audit.pages_vision > 0 else "digital",
            "detail": f"{ir.ai_audit.pages_vision} Vision p · {suspicious_count} flagged · {len(protected_glossary)} glossary",
        },
        {
            "id": "layer2",
            "name": "Layer 2: Selective MLX Crops",
            "status": "done",
            "engine": "mlx" if crops_reread > 0 else "skipped",
            "detail": (
                f"{crops_reread} crops / {ir.ai_audit.pages_mlx_reread} p"
                if crops_reread > 0
                else "0 crops needed"
            ),
        },
        {
            "id": "layer3",
            "name": "Layer 3: EditVeto + Sequence Audit",
            "status": "done",
            "engine": ir.ai_audit.llm_engine if ir.ai_audit.llm_engine != "none" else "deterministic",
            "detail": f"{len(ir.ai_audit.accepted_edits)} accepted · {len(ir.ai_audit.vetoed_edits)} vetoed · {len(ir.ai_audit.recovered_headings)} recovered",
        },
    ]

    # Sync final stats onto DocumentIR
    ir.clean_stats.headings_detected = sum(1 for b in ir.blocks if b.kind == "heading")
    ir.clean_stats.ocr_proofread_fixes += accepted_count

    return ir


__all__ = [
    "run_cognitive_pipeline",
]
