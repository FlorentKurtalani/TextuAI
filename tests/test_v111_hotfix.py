"""Regression tests for TextuAI v1.1.1 hotfix:
- Oversized archival PDF MediaBox bounded rendering (fixes 245MP DecompressionBombError)
- Blank scanned page skip guard
- MLX repetition-loop detection & 25s per-page timeout single-page fallback to Apple Vision
- Live per-page progress tracking (`/api/progress/{run_id}`) & instant Cancel (`/api/cancel/{run_id}`)
- Fast Preview Pages 1-3 (`max_pages=3`) & Before/After population on scanned PDFs
"""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.jobs import progress_store
from backend.formats.pdf_ingest import (
    SCANNED_MAX_EDGE,
    _render_page_for_ocr,
    parse_pdf,
)
from backend.ir import ConversionCancelled
from backend.ocr.engine import OCREngine, make_ocr_callback
from backend.ocr.mlx_ocr import MLXRepetitionLoopError, has_repetition_loop

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("TEXTUAI_OUTPUT_DIR", str(tmp_path / "outputs"))
    from backend.api.main import app

    return TestClient(app)


def test_oversized_archival_mediabox_bounded_to_1600px(tmp_path: Path) -> None:
    """A 4000x6000pt archival PDF page must render <= 1600px long edge (never 245MP)."""
    huge_pdf = tmp_path / "huge_archival.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=4000, height=6000)
    page.insert_image(pymupdf.Rect(200, 400, 3800, 3200), filename=str(FIXTURES / "scan_sample.png"))
    doc.save(huge_pdf)
    doc.close()

    opened = pymupdf.open(huge_pdf)
    try:
        png_bytes = _render_page_for_ocr(opened[0])
    finally:
        opened.close()

    assert png_bytes is not None
    img = Image.open(io.BytesIO(png_bytes))
    assert max(img.size) <= SCANNED_MAX_EDGE
    assert img.mode == "L"


def test_blank_scanned_page_skips_ocr(tmp_path: Path) -> None:
    """A blank white flyleaf page must be skipped without invoking OCR."""
    blank_pdf = tmp_path / "blank_flyleaf.pdf"
    blank_img = tmp_path / "white.png"
    Image.new("RGB", (600, 800), color=(255, 255, 255)).save(blank_img)

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(blank_img))
    doc.save(blank_pdf)
    doc.close()

    calls = 0

    def _mock_ocr(_: bytes) -> str:
        nonlocal calls
        calls += 1
        return "should not run"

    ir = parse_pdf(blank_pdf, ocr_callback=_mock_ocr, ocr_enabled=True)
    assert calls == 0
    assert ir.clean_stats.ocr_pages == 0


def test_repetition_loop_detector_and_single_page_vision_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Degenerate VLM loops and timeouts must trigger single-page Vision fallback."""
    assert has_repetition_loop("Normal Albanian prose me shkronja ë dhe ç.") is False
    assert has_repetition_loop("Shënim i përsëritur. " * 6) is True
    assert has_repetition_loop("Teksti fillon mirë.\n" + "rresht i njëjtë\n" * 6) is True

    class _FailingManager:
        active_model_id = "mlx-community/GLM-OCR-4bit"

        def is_mlx_available(self) -> bool:
            return True

        def is_model_downloaded(self, _: str) -> bool:
            return True

        def ocr_image(self, *args: object, **kwargs: object) -> str:
            raise TimeoutError("Simulated 25s MLX timeout")

    engine = OCREngine(manager=_FailingManager())  # type: ignore[arg-type]
    text, used = engine.ocr_image(FIXTURES / "scan_sample.png", mode="mlx")
    assert used == "vision_fallback"
    assert "Apple Silicon OCR" in text

    # Repetition loop error also falls back cleanly
    class _LoopManager(_FailingManager):
        def ocr_image(self, *args: object, **kwargs: object) -> str:
            raise MLXRepetitionLoopError("Loop detected")

    engine2 = OCREngine(manager=_LoopManager())  # type: ignore[arg-type]
    text2, used2 = engine2.ocr_image(FIXTURES / "scan_sample.png", mode="mlx")
    assert used2 == "vision_fallback"
    assert len(text2) > 40


def test_parse_pdf_emits_per_page_progress_and_honors_cancel() -> None:
    """parse_pdf must report every page via progress_callback and abort immediately on cancel."""
    events: list[tuple[int, int, str]] = []
    cancel_ev = threading.Event()

    def _on_prog(cur: int, tot: int, stage: str) -> None:
        events.append((cur, tot, stage))
        if cur == 2 and stage == "page_done":
            cancel_ev.set()

    with pytest.raises(ConversionCancelled):
        parse_pdf(
            FIXTURES / "book_bilingual.pdf",
            ocr_enabled=False,
            progress_callback=_on_prog,
            cancel_event=cancel_ev,
        )

    pages_seen = {p for p, _, _ in events}
    assert pages_seen == {1, 2}


def test_api_progress_cancel_and_preview_max_pages(client: TestClient) -> None:
    """Verify /api/progress, /api/cancel, max_pages=3 preview, and scanned Before/After."""
    # 1. Fast Preview Pages 1-3 on 5-page book_bilingual.pdf
    run_id = "test_preview_3"
    with (FIXTURES / "book_bilingual.pdf").open("rb") as fh:
        res = client.post(
            "/api/convert",
            files={"file": ("book_bilingual.pdf", fh, "application/pdf")},
            data={
                "output_format": "md",
                "clean_book_text": "true",
                "ocr_mode": "off",
                "run_id": run_id,
                "max_pages": "3",
            },
        )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["metadata"]["page_count"] == 3
    assert body["before_text"] and body["after_text"]

    prog = client.get(f"/api/progress/{run_id}").json()
    assert prog["status"] == "done"
    assert prog["total_pages"] == 3
    assert prog["percent"] == 100.0

    # 2. Pre-cancelled run_id immediately returns 499 without writing output
    cancel_id = "test_cancel_now"
    cres = client.post(f"/api/cancel/{cancel_id}")
    assert cres.status_code == 200
    with (FIXTURES / "book_bilingual.pdf").open("rb") as fh:
        res_c = client.post(
            "/api/convert",
            files={"file": ("book_bilingual.pdf", fh, "application/pdf")},
            data={"output_format": "txt", "ocr_mode": "off", "run_id": cancel_id},
        )
    assert res_c.status_code == 499
    assert progress_store.get(cancel_id)["status"] == "cancelled"

    # 3. Scanned PDF always populates non-empty before_text & after_text for Split Diff
    with (FIXTURES / "scanned_blurred.pdf").open("rb") as fh:
        sres = client.post(
            "/api/convert",
            files={"file": ("scanned_blurred.pdf", fh, "application/pdf")},
            data={
                "output_format": "md",
                "clean_book_text": "true",
                "ocr_mode": "vision",
            },
        )
    assert sres.status_code == 200, sres.text
    sbody = sres.json()
    assert len(sbody["before_text"].strip()) > 60
    assert len(sbody["after_text"].strip()) > 60
