"""Comprehensive tests for the 5-Stage Cascaded OCR & Book Reconstruction Pipeline (v2.1.0)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.api.main import app
from backend.cascade import (
    CheckpointManager,
    align_rover_sequences,
    analyze_geometric_layout,
    compute_book_hash,
    kmeans_1d,
    run_five_stage_cascade,
    run_stage4_rover_fusion,
    score_page_uncertainty,
)
from backend.cognitive.ollama_client import OllamaClient

FIXTURES = Path(__file__).parent / "fixtures"


def test_stage1_kmeans_1d_and_geometric_layout_stripping():
    centroids, labels = kmeans_1d([0.011, 0.012, 0.018, 0.018, 0.019, 0.032, 0.034], k=3)
    assert len(centroids) == 3
    assert centroids[0] < centroids[1] < centroids[2]
    assert labels[0] == 0 and labels[-1] == 2

    pages = [
        {
            "page": 1,
            "is_ocr": True,
            "lines": [
                {"page": 1, "text": "ETIKA E AUTENTICITETIT", "confidence": 0.95, "bbox": [0.2, 0.02, 0.6, 0.014]},
                {"page": 1, "text": "KAPITULLI I", "confidence": 0.96, "bbox": [0.2, 0.14, 0.5, 0.032]},
                {"page": 1, "text": "Kultura moderne e autenticitetit lind nga një ideal moral.", "confidence": 0.94, "bbox": [0.1, 0.22, 0.8, 0.018]},
                {"page": 1, "text": "¹) Shih Charles Taylor, 1991.", "confidence": 0.90, "bbox": [0.1, 0.80, 0.7, 0.012]},
                {"page": 1, "text": "11", "confidence": 0.98, "bbox": [0.48, 0.95, 0.04, 0.014]},
            ],
        },
        {
            "page": 2,
            "is_ocr": True,
            "lines": [
                {"page": 2, "text": "ETIKA E AUTENTICITETIT", "confidence": 0.95, "bbox": [0.2, 0.02, 0.6, 0.014]},
                {"page": 2, "text": "Individualizmi dhe përgjegjësia qytetare në shoqërinë bashkëkohore.", "confidence": 0.93, "bbox": [0.1, 0.16, 0.8, 0.018]},
                {"page": 2, "text": "12", "confidence": 0.98, "bbox": [0.48, 0.95, 0.04, 0.014]},
            ],
        },
    ]

    annotated, stats = analyze_geometric_layout(pages)
    assert stats["stripped_headers"] == 2
    assert stats["stripped_page_numbers"] == 2
    tags_p1 = [ln["tag"] for ln in annotated[0]["lines"]]
    assert "H1" in tags_p1
    assert "BODY" in tags_p1
    assert "FOOTNOTE" in tags_p1
    assert "# KAPITULLI I" in annotated[0]["draft_text"]


def test_stage2_confidence_gated_scoring():
    clean_page = {
        "page": 1,
        "is_ocr": True,
        "lines": [
            {"text": "Një paragraf krejt i pastër në gjuhën shqipe.", "confidence": 0.96, "tag": "BODY"},
            {"text": "Me të gjitha shkronjat ë dhe ç të sakta.", "confidence": 0.94, "tag": "BODY"},
        ],
    }
    noisy_page = {
        "page": 2,
        "is_ocr": True,
        "lines": [
            {"text": "Një kohě e tillě pěr idetě e reja.", "confidence": 0.79, "tag": "BODY"},
            {"text": "Këto Jloj fantazmash nuk kanë emër të veğantë.", "confidence": 0.81, "tag": "BODY"},
        ],
    }
    sc_clean = score_page_uncertainty(clean_page, confidence_threshold=0.88)
    sc_noisy = score_page_uncertainty(noisy_page, confidence_threshold=0.88)
    sc_forced = score_page_uncertainty(clean_page, confidence_threshold=0.88, force_all_mlx=True, default_mode=False)

    assert sc_clean["route_to_mlx"] is False
    assert sc_noisy["route_to_mlx"] is True
    assert sc_forced["route_to_mlx"] is True


def test_stage4_rover_alignment_and_zero_hang_timeout_fallback(tmp_path: Path):
    aligned = align_rover_sequences(
        "Kultura moderne e autenticitetit lind nga një ideal moral i veğantë",
        "Kultura moderne e autenticitetit lind nga një ideal moral i veçantë",
    )
    assert aligned["consensus_words"] >= 10
    assert aligned["conflict_spans"] == 1

    captured_payloads: list[dict[str, Any]] = []

    class _TimeoutMockOllama(OllamaClient):
        def resolve_model(self, model: str | None = None) -> str | None:
            return "gemma4:31b"

        def _post_json(
            self,
            endpoint: str,
            payload: dict[str, Any],
            *,
            timeout: float = 45.0,
            max_retries: int = 1,
            wall_clock: bool = False,
        ) -> dict[str, Any] | None:
            captured_payloads.append({"endpoint": endpoint, "payload": payload, "timeout": timeout, "max_retries": max_retries})
            self.last_timed_out = True
            self.last_error = "timeout:simulated"
            return None

    ckpt = CheckpointManager("timeouttest1234", work_root=tmp_path)
    stage1 = {
        "pages": [
            {
                "page": 1,
                "draft_text": "Kultura moderne e autenticitetit lind nga një ideal moral diatektikë i veğantë.",
                "blocks": [],
            }
        ]
    }
    stage2 = {
        "pages": {
            "1": {
                "page": 1,
                "text": "Kultura moderne e autenticitetit lind nga një ideal moral diatektikë i veçantë.",
            }
        }
    }
    stage3 = {
        "metadata": {"language": "sq"},
        "author_lexicon": {"proper_names": ["Charles Taylor"], "domain_terms": ["autenticiteti"]},
    }

    res = run_stage4_rover_fusion(
        stage1,
        stage2,
        stage3,
        ckpt,
        ollama_client=_TimeoutMockOllama(),
        use_ollama=True,
    )
    assert len(captured_payloads) >= 1
    req_meta = captured_payloads[0]
    assert req_meta["payload"]["think"] is False
    assert req_meta["payload"]["options"]["num_ctx"] == 4096
    assert req_meta["payload"]["options"]["temperature"] == 0.0
    assert req_meta["timeout"] == 30.0
    assert req_meta["max_retries"] == 0
    assert res["timed_out_chunks"] == 1
    assert "veçantë" in res["fused_md"]


def test_stop_and_resume_checkpoint_and_api_default_mode(tmp_path: Path):
    pdf_path = FIXTURES / "v200_cognitive_book.pdf"
    pdf_bytes = pdf_path.read_bytes()

    # 1. Run and stop immediately after Stage 1 completes
    cancel_ev = threading.Event()
    draft_captured: list[str] = []

    def _on_draft(txt: str) -> None:
        draft_captured.append(txt)
        cancel_ev.set()

    try:
        run_five_stage_cascade(
            pdf_path,
            pdf_bytes,
            source_filename=pdf_path.name,
            max_pages=3,
            enable_mlx=False,
            use_ollama=False,
            resume=True,
            work_root=tmp_path,
            on_draft_ready=_on_draft,
            cancel_event=cancel_ev,
        )
        assert False, "Expected ConversionCancelled after Stage 1"
    except Exception as exc:
        assert "cancelled" in str(exc).lower()

    assert len(draft_captured) == 1 and len(draft_captured[0]) > 40

    bhash = compute_book_hash(pdf_bytes, page_range="", max_pages=3)
    ckpt = CheckpointManager(bhash, work_root=tmp_path)
    assert ckpt.highest_completed_stage() == 1
    assert ckpt.stage1_vision_path.is_file()
    assert ckpt.stage1_draft_path.is_file()

    # 2. Resume cleanly from Stage 1 checkpoint and finish all 5 stages
    resumed = run_five_stage_cascade(
        pdf_path,
        pdf_bytes,
        source_filename=pdf_path.name,
        max_pages=3,
        enable_mlx=False,
        use_ollama=False,
        resume=True,
        work_root=tmp_path,
    )
    assert resumed["resumed_from_stage"] == 1
    assert len(resumed["ir"].ai_audit.pipeline_steps) == 5
    assert ckpt.highest_completed_stage() == 4
    assert ckpt.stage3_dna_path.is_file()
    assert ckpt.stage4_fused_path.is_file()

    # 3. Verify FastAPI Default mode endpoint + checkpoint status endpoint
    client = TestClient(app)
    resp = client.post(
        "/api/convert",
        files={"file": (pdf_path.name, pdf_bytes, "application/pdf")},
        data={
            "output_format": "md",
            "ui_mode": "default",
            "ocr_mode": "vision",
            "max_pages": "3",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ai_audit"]["mode"] == "cascade_5stage"
    assert len(body["ai_audit"]["pipeline_steps"]) == 5
    assert len(body["after_text"]) > 40

    ck_resp = client.post(
        "/api/checkpoint/status",
        files={"file": (pdf_path.name, pdf_bytes, "application/pdf")},
        data={"page_range": "", "max_pages": "3"},
    )
    assert ck_resp.status_code == 200
    assert ck_resp.json()["exists"] is True
