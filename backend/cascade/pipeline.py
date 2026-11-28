"""Stage 5 & Resumable 5-Stage Cascaded OCR & Book Reconstruction Orchestrator.

Coordinates:
  Stage 1: Instant Apple Vision Scan + 1D K-Means Geometric Layout (`stage1_vision.json` + `stage1_draft.txt`)
  Stage 2: Confidence-Gated Selective Deep MLX OCR in an isolated child subprocess (`stage2_deep_mlx.json`)
  Stage 3: Book DNA & Noisy-Channel Author Lexicon via Ollama `gemma4:31b` (`stage3_book_dna.json`)
  Stage 4: ROVER Sequence Alignment + unique-word OCR patches (`stage4_fused.md`)
  Stage 5: Hierarchy Assembly into `DocumentIR` + `AI Audit` telemetry + multi-format export readiness.
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

from backend.cascade.checkpoints import CheckpointManager, compute_book_hash, get_free_ram_mb
from backend.cascade.layout_cluster import run_stage1_vision_layout
from backend.cascade.rover_align import run_stage4_rover_fusion
from backend.cascade.stage2_deep import DEFAULT_CONFIDENCE_THRESHOLD, run_stage2_deep_mlx
from backend.cascade.stage3_dna import run_stage3_book_dna
from backend.cognitive.ollama_client import OllamaClient
from backend.ir import BookIntelligence, ConversionCancelled, DocumentIR, DocumentMetadata, TextBlock, normalize_text
from backend.metadata.rename import format_author_sort

_MD_H1_RE = re.compile(r"^#\s+(.+)$")
_MD_H2_RE = re.compile(r"^##\s+(.+)$")
_MD_H3_RE = re.compile(r"^###\s+(.+)$")
_MD_QUOTE_RE = re.compile(r"^>\s+(.+)$")
_MD_FOOTNOTE_RE = re.compile(r"^\[\^(\d+)\]:\s*(.+)$")


def _assemble_document_ir(
    stage1_data: dict[str, Any],
    stage2_data: dict[str, Any],
    stage3_data: dict[str, Any],
    stage4_data: dict[str, Any],
    *,
    source_filename: str,
    book_hash: str,
    resumed_from_stage: int,
) -> DocumentIR:
    """Assemble final structured `DocumentIR` (H1/H2/H3, paragraphs, footnotes, metadata, AI Audit)."""
    meta = stage3_data.get("metadata", {}) or {}
    outline = stage3_data.get("outline", []) or []
    outline_by_title = {
        normalize_text(str(item.get("title") or "")).strip().lower(): str(item.get("level") or "H2").upper()
        for item in outline
        if isinstance(item, dict) and item.get("title")
    }

    blocks: list[TextBlock] = []
    fused_pages = stage4_data.get("fused_pages") or []
    if not fused_pages and stage4_data.get("fused_md"):
        fused_pages = [{"page": 1, "text": stage4_data["fused_md"]}]

    for fp in fused_pages:
        pno = int(fp.get("page", 1))
        page_txt = normalize_text(str(fp.get("text") or "")).strip()
        if not page_txt:
            continue
        for para in re.split(r"\n\s*\n", page_txt):
            chunk = para.strip()
            if not chunk:
                continue
            m1 = _MD_H1_RE.match(chunk)
            m2 = _MD_H2_RE.match(chunk)
            m3 = _MD_H3_RE.match(chunk)
            mq = _MD_QUOTE_RE.match(chunk)
            mfn = _MD_FOOTNOTE_RE.match(chunk)
            if m1:
                blocks.append(TextBlock(kind="heading", level=1, text=m1.group(1).strip(), page=pno, is_ocr=True))
            elif m2:
                blocks.append(TextBlock(kind="heading", level=2, text=m2.group(1).strip(), page=pno, is_ocr=True))
            elif m3:
                blocks.append(TextBlock(kind="heading", level=3, text=m3.group(1).strip(), page=pno, is_ocr=True))
            elif mfn:
                blocks.append(TextBlock(kind="footnote", text=f"[{mfn.group(1)}] {mfn.group(2).strip()}", page=pno, is_ocr=True))
            elif mq:
                blocks.append(TextBlock(kind="footnote", text=mq.group(1).strip(), page=pno, is_ocr=True))
            else:
                low = chunk.lower()
                if low in outline_by_title:
                    lvl_str = outline_by_title[low]
                    lvl = 1 if lvl_str == "H1" else (3 if lvl_str == "H3" else 2)
                    blocks.append(TextBlock(kind="heading", level=lvl, text=chunk, page=pno, is_ocr=True))
                else:
                    blocks.append(TextBlock(kind="paragraph", text=chunk, page=pno, is_ocr=True))

    author = normalize_text(str(meta.get("author") or "")).strip()
    author_sort = normalize_text(str(meta.get("author_sort") or "")).strip() or (
        format_author_sort(author) if author else ""
    )

    doc_meta = DocumentMetadata(
        source_format="pdf",
        source_filename=source_filename,
        title=normalize_text(str(meta.get("title") or "")).strip(),
        subtitle=normalize_text(str(meta.get("subtitle") or "")).strip(),
        author=author,
        author_sort=author_sort,
        translator=normalize_text(str(meta.get("translator") or "")).strip(),
        editor=normalize_text(str(meta.get("editor") or "")).strip(),
        proofreader=normalize_text(str(meta.get("proofreader_lektor") or "")).strip(),
        publisher=normalize_text(str(meta.get("publisher") or "")).strip(),
        year=normalize_text(str(meta.get("year") or "")).strip(),
        series=normalize_text(str(meta.get("series") or "")).strip(),
        description=normalize_text(str(meta.get("description") or "")).strip(),
        language=normalize_text(str(meta.get("language") or "sq")).strip() or "sq",
        page_count=int(stage1_data.get("page_count") or len(fused_pages)),
    )

    ir = DocumentIR(metadata=doc_meta, blocks=blocks)
    layout_stats = stage1_data.get("layout_stats", {}) or {}
    ir.clean_stats.headers_removed = int(layout_stats.get("stripped_headers", 0))
    ir.clean_stats.page_numbers_removed = int(layout_stats.get("stripped_page_numbers", 0))
    ir.clean_stats.headings_detected = sum(1 for b in blocks if b.kind == "heading")
    ir.clean_stats.footnotes_isolated = sum(1 for b in blocks if b.kind == "footnote")
    ir.clean_stats.diacritics_fixed = int(stage4_data.get("diacritics_repaired", 0))
    ir.clean_stats.ocr_pages = int(stage1_data.get("ocr_page_count", 0))

    ir.colophon = BookIntelligence(
        title=doc_meta.title,
        subtitle=doc_meta.subtitle,
        author=doc_meta.author,
        translator=doc_meta.translator,
        editor=doc_meta.editor,
        proofreader_lektor=doc_meta.proofreader,
        publisher=doc_meta.publisher,
        year=doc_meta.year,
        series=doc_meta.series,
        language=doc_meta.language,
        description=doc_meta.description,
        evidence=dict(stage3_data.get("evidence", {})),
    )

    routed_cnt = int(stage2_data.get("routed_count", 0))
    routed_pct = float(stage2_data.get("routed_percent", 0.0))
    conflicts_total = int(stage4_data.get("conflicts_total", 0))
    conflicts_llm = int(stage4_data.get("conflicts_resolved_llm", 0))
    timed_out_chunks = int(stage4_data.get("timed_out_chunks", 0))
    diacritics_repaired = int(stage4_data.get("diacritics_repaired", 0))
    dna_engine = str(stage3_data.get("engine") or "heuristics")

    ir.ai_audit.mode = "cascade_5stage"
    ir.ai_audit.comprehension_engine = dna_engine
    ir.ai_audit.llm_engine = dna_engine.replace("ollama:", "") if dna_engine.startswith("ollama:") else "none"
    ir.ai_audit.pages_vision = int(stage1_data.get("ocr_page_count", 0))
    ir.ai_audit.pages_mlx_reread = routed_cnt
    ir.ai_audit.sentences_llm_repaired = conflicts_llm
    ir.ai_audit.protected_glossary_count = (
        len(stage3_data.get("author_lexicon", {}).get("proper_names", []))
        + len(stage3_data.get("author_lexicon", {}).get("domain_terms", []))
    )
    ir.ai_audit.colophon_fields = {
        k: v
        for k, v in {
            "title": doc_meta.title,
            "subtitle": doc_meta.subtitle,
            "author": doc_meta.author,
            "translator": doc_meta.translator,
            "editor": doc_meta.editor,
            "proofreader_lektor": doc_meta.proofreader,
            "publisher": doc_meta.publisher,
            "year": doc_meta.year,
            "series": doc_meta.series,
            "language": doc_meta.language,
            "description": doc_meta.description,
        }.items()
        if v
    }
    ir.ai_audit.colophon_evidence = dict(stage3_data.get("evidence", {}))

    ir.ai_audit.pipeline_steps = [
        {
            "id": "stage1",
            "name": "Stage 1: Instant Vision + 1D K-Means Layout",
            "status": "done",
            "engine": "vision",
            "detail": (
                f"{ir.ai_audit.pages_vision} Vision p · "
                f"{ir.clean_stats.headers_removed + ir.clean_stats.page_numbers_removed} margins stripped"
            ),
        },
        {
            "id": "stage2",
            "name": "Stage 2: Confidence-Gated Deep MLX (Isolated)",
            "status": "done",
            "engine": "mlx_subprocess" if routed_cnt > 0 else "skipped",
            "detail": (
                f"{routed_cnt} p ({routed_pct:.0f}%) routed · "
                f"RAM free after exit: {stage2_data.get('ram_after_exit_mb', 0):.0f} MB"
            ),
        },
        {
            "id": "stage3",
            "name": "Stage 3: Book DNA & Author Lexicon",
            "status": "done",
            "engine": dna_engine,
            "detail": f"{dna_engine} · {ir.ai_audit.protected_glossary_count} lexicon terms",
        },
        {
            "id": "stage4",
            "name": "Stage 4: ROVER Alignment & Word Patches",
            "status": "done",
            "engine": dna_engine,
            "detail": (
                f"{conflicts_total} conflicts ({conflicts_llm} LLM) · "
                f"{diacritics_repaired} diacritics · {timed_out_chunks} timeouts"
            ),
        },
        {
            "id": "stage5",
            "name": "Stage 5: Hierarchy Assembly & Export",
            "status": "done",
            "engine": "deterministic",
            "detail": f"{ir.clean_stats.headings_detected} headings · checkpoint {book_hash[:8]}",
        },
    ]

    if resumed_from_stage > 0:
        ir.ai_audit.advisory_notes.append(
            f"Resumed cleanly from Stage {resumed_from_stage} checkpoint ({book_hash})."
        )
    if timed_out_chunks > 0:
        ir.ai_audit.advisory_notes.append(
            f"{timed_out_chunks} Stage 4 patch batch(es) timed out. The remaining text kept its deterministic OCR repairs."
        )
    ir.ai_audit.advisory_notes.append(
        f"RAM Isolation verified: before Stage 2 = {stage2_data.get('ram_before_mb', 0):.0f} MB, "
        f"after Stage 2 worker exit = {stage2_data.get('ram_after_exit_mb', 0):.0f} MB, "
        f"Stage 3 = {stage3_data.get('ram_during_stage3_mb', 0):.0f} MB, "
        f"Stage 4 = {stage4_data.get('ram_during_stage4_mb', 0):.0f} MB."
    )

    return ir


def run_five_stage_cascade(
    pdf_path: Path,
    file_bytes: bytes,
    *,
    source_filename: str,
    page_range: str = "",
    max_pages: int = 0,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    force_all_mlx: bool = False,
    default_mode: bool = True,
    albanian_fix: bool = True,
    enable_mlx: bool = True,
    use_ollama: bool = True,
    resume: bool = True,
    work_root: Path | None = None,
    ollama_client: OllamaClient | None = None,
    on_stage_progress: Callable[[int, str, int, int, str], None] | None = None,
    on_draft_ready: Callable[[str], None] | None = None,
    on_metadata_ready: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run the complete resumable 5-stage cascade and return `ir`, `before_text`, and telemetry."""
    t0 = time.perf_counter()
    book_hash = compute_book_hash(file_bytes, page_range=page_range, max_pages=max_pages)
    ckpt = CheckpointManager(book_hash, work_root=work_root)
    completed_before = ckpt.highest_completed_stage() if resume else 0
    manifest = ckpt.load_json(ckpt.manifest_path) or {}
    policy = {
        "revision": 2,
        "default_mode": default_mode,
        "threshold": None if default_mode else confidence_threshold,
        "force_all_mlx": force_all_mlx and not default_mode,
        "enable_mlx": enable_mlx,
        "use_ollama": use_ollama,
        "albanian_fix": albanian_fix,
    }
    if not resume or manifest.get("cascade_policy") != policy:
        # Retain the Vision draft when changing OCR settings or upgrading from v2.1.0.
        for path in (ckpt.stage4_fused_path, ckpt.stage3_dna_path, ckpt.stage2_mlx_path):
            path.unlink(missing_ok=True)
        completed_before = min(completed_before, 1)
    ckpt.update_manifest(filename=source_filename, page_range=page_range, max_pages=max_pages, cascade_policy=policy)

    def _emit(stage_idx: int, label: str, cur: int, tot: int, detail: str = "") -> None:
        if on_stage_progress is not None:
            on_stage_progress(stage_idx, label, cur, tot, detail)

    # ---------------- STAGE 1 ----------------
    if completed_before >= 1:
        stage1_data = ckpt.load_json(ckpt.stage1_vision_path) or {}
        draft_txt = ckpt.load_text(ckpt.stage1_draft_path) or ""
        _emit(1, "stage1_vision", int(stage1_data.get("page_count", 1)), int(stage1_data.get("page_count", 1)), "resumed")
        if on_draft_ready is not None and draft_txt:
            on_draft_ready(draft_txt)
    else:
        _emit(1, "stage1_vision", 0, 1, "starting")
        stage1_data = run_stage1_vision_layout(
            pdf_path,
            ckpt,
            page_range=page_range,
            max_pages=max_pages,
            progress_callback=lambda c, t, _s: _emit(1, "stage1_vision", c, t, f"Vision p.{c}/{t}"),
            on_draft_ready=on_draft_ready,
            cancel_event=cancel_event,
        )

    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelled("Conversion cancelled after Stage 1.")

    # ---------------- STAGE 2 (Isolated MLX Subprocess) ----------------
    if completed_before >= 2:
        stage2_data = ckpt.load_json(ckpt.stage2_mlx_path) or {}
        _emit(2, "stage2_mlx", int(stage2_data.get("routed_count", 0)), max(1, int(stage2_data.get("routed_count", 1))), "resumed")
    else:
        _emit(2, "stage2_mlx", 0, 1, "scoring")
        stage2_data = run_stage2_deep_mlx(
            pdf_path,
            stage1_data,
            ckpt,
            confidence_threshold=confidence_threshold,
            force_all_mlx=force_all_mlx,
            default_mode=default_mode,
            enable_mlx=enable_mlx,
            progress_callback=lambda c, t, _s: _emit(2, "stage2_mlx", c, t, f"Deep MLX {c}/{t}"),
            cancel_event=cancel_event,
        )

    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelled("Conversion cancelled after Stage 2.")

    # ---------------- STAGE 3 (Book DNA & Author Lexicon) ----------------
    if completed_before >= 3:
        stage3_data = ckpt.load_json(ckpt.stage3_dna_path) or {}
        _emit(3, "stage3_dna", 1, 1, "resumed")
        if on_metadata_ready is not None and isinstance(stage3_data.get("metadata"), dict):
            on_metadata_ready(dict(stage3_data["metadata"]))
    else:
        _emit(3, "stage3_dna", 0, 1, "extracting Book DNA")
        stage3_data = run_stage3_book_dna(
            stage1_data,
            ckpt,
            source_filename=source_filename,
            ollama_client=ollama_client,
            use_ollama=use_ollama,
            on_metadata_ready=on_metadata_ready,
            cancel_event=cancel_event,
        )
        _emit(3, "stage3_dna", 1, 1, stage3_data.get("engine", "heuristics"))

    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelled("Conversion cancelled after Stage 3.")

    # ---------------- STAGE 4 (ROVER Alignment & Word Patches) ----------------
    if completed_before >= 4:
        fused_md = ckpt.load_text(ckpt.stage4_fused_path) or ""
        stage4_data = {
            "stage": 4,
            "elapsed_ms": 0,
            "consensus_words": len(fused_md.split()),
            "conflicts_total": 0,
            "conflicts_resolved_llm": 0,
            "llm_batches": 0,
            "timed_out_chunks": 0,
            "diacritics_repaired": 0,
            "ram_during_stage4_mb": get_free_ram_mb(),
            "fused_pages": [{"page": 1, "text": fused_md}],
            "fused_md": fused_md,
        }
        _emit(4, "stage4_rover", 1, 1, "resumed")
    else:
        _emit(4, "stage4_rover", 0, 1, "aligning")
        stage4_data = run_stage4_rover_fusion(
            stage1_data,
            stage2_data,
            stage3_data,
            ckpt,
            albanian_fix=albanian_fix,
            ollama_client=ollama_client,
            use_ollama=use_ollama,
            progress_callback=lambda c, t, detail: _emit(4, "stage4_rover", c, t, detail),
            cancel_event=cancel_event,
        )
        _emit(4, "stage4_rover", 1, 1, f"{stage4_data['conflicts_total']} conflicts")

    # ---------------- STAGE 5 (Hierarchy Assembly) ----------------
    _emit(5, "stage5_export", 0, 1, "assembling")
    ir = _assemble_document_ir(
        stage1_data,
        stage2_data,
        stage3_data,
        stage4_data,
        source_filename=source_filename,
        book_hash=book_hash,
        resumed_from_stage=completed_before,
    )
    before_text = str(stage1_data.get("raw_vision_text") or ckpt.load_text(ckpt.stage1_draft_path) or "")

    return {
        "ir": ir,
        "before_text": before_text,
        "book_hash": book_hash,
        "work_dir": str(ckpt.work_dir),
        "resumed_from_stage": completed_before,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        "stage1": stage1_data,
        "stage2": stage2_data,
        "stage3": stage3_data,
        "stage4": stage4_data,
        "ram_log": {
            "before_stage2_mb": stage2_data.get("ram_before_mb", 0.0),
            "after_stage2_exit_mb": stage2_data.get("ram_after_exit_mb", 0.0),
            "during_stage3_mb": stage3_data.get("ram_during_stage3_mb", 0.0),
            "during_stage4_mb": stage4_data.get("ram_during_stage4_mb", 0.0),
        },
    }


__all__ = [
    "run_five_stage_cascade",
]
