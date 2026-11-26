"""Tests for TextuAI Local AI OCR Engine (Apple MLX VLM + Native Apple Vision)."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from backend.ocr import (
    MODEL_CATALOG,
    is_vision_available,
    make_ocr_callback,
    model_manager,
    ocr_image,
    ocr_with_vision,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SCAN_PNG = FIXTURES_DIR / "scan_sample.png"
SCAN_HEIC = FIXTURES_DIR / "scan_sample.heic"


def test_vision_available_and_png_ocr() -> None:
    assert is_vision_available() is True
    assert SCAN_PNG.is_file()

    text, engine = ocr_image(SCAN_PNG, mode="vision")
    assert engine == "vision"
    assert text == unicodedata.normalize("NFC", text)
    assert "Gjuhës Shqipe" in text
    assert "Apple Silicon OCR" in text
    assert "Albanian and English prose" in text


def test_vision_heic_and_bytes_ocr() -> None:
    assert SCAN_HEIC.is_file()

    text_heic, engine = ocr_image(SCAN_HEIC, mode="vision")
    assert engine == "vision"
    assert text_heic == unicodedata.normalize("NFC", text_heic)
    assert "Gjuhës Shqipe" in text_heic
    assert "Apple Silicon OCR" in text_heic

    raw_bytes = SCAN_PNG.read_bytes()
    text_bytes = ocr_with_vision(raw_bytes)
    assert "Apple Silicon OCR" in text_bytes
    assert text_bytes == unicodedata.normalize("NFC", text_bytes)


def test_model_catalog_and_downloaded_status() -> None:
    assert len(MODEL_CATALOG) == 3
    models = model_manager.list_models()
    assert len(models) == 3

    by_id = {m["id"]: m for m in models}
    assert "mlx-community/GLM-OCR-4bit" in by_id
    assert "mlx-community/GLM-OCR-8bit" in by_id
    assert "mlx-community/PaddleOCR-VL-1.5-8bit" in by_id

    glm4 = by_id["mlx-community/GLM-OCR-4bit"]
    expected_keys = {
        "id",
        "name",
        "size_mb",
        "license",
        "description",
        "downloaded",
        "downloading",
        "progress",
        "downloaded_mb",
        "status",
        "is_active",
        "error",
    }
    assert expected_keys.issubset(glm4.keys())
    assert glm4["downloaded"] is True
    assert glm4["status"] == "ready"
    assert glm4["progress"] == 1.0
    assert glm4["is_active"] is True

    # Already-downloaded model returns ready immediately without starting network download
    dl_status = model_manager.start_download("mlx-community/GLM-OCR-4bit")
    assert dl_status["status"] == "ready"
    assert dl_status["progress"] == 1.0
    assert dl_status["downloaded"] is True

    with pytest.raises(ValueError):
        model_manager.select_model("mlx-community/does-not-exist")


def test_mlx_live_ocr_albanian_diacritics_and_english() -> None:
    assert model_manager.is_mlx_available() is True
    assert model_manager.is_model_downloaded("mlx-community/GLM-OCR-4bit") is True

    text, engine = ocr_image(SCAN_PNG, mode="mlx")
    assert engine == "mlx"
    assert text == unicodedata.normalize("NFC", text)

    # Strictly verify Albanian diacritics and English prose recovery
    assert "Çështja" in text, f"Missing 'Çështja' in MLX OCR output:\n{text}"
    assert "Është" in text, f"Missing 'Është' in MLX OCR output:\n{text}"
    for ch in ("ë", "ç", "Ë", "Ç"):
        assert ch in text, f"Missing diacritic '{ch}' in MLX OCR output:\n{text}"
    assert "Apple Silicon OCR" in text, f"Missing 'Apple Silicon OCR' in MLX OCR output:\n{text}"


def test_auto_mode_and_ocr_callback_tracking() -> None:
    callback, engines_used = make_ocr_callback(mode="auto")
    out = callback(SCAN_PNG.read_bytes())

    assert "Çështja" in out
    assert "Apple Silicon OCR" in out
    assert engines_used == ["mlx"]

    # Also verify HEIC conversion path through MLX
    heic_text, heic_engine = ocr_image(SCAN_HEIC, mode="mlx")
    assert heic_engine == "mlx"
    assert "Çështja" in heic_text
    assert "Është" in heic_text


def test_mlx_graceful_fallback_to_vision_when_model_not_downloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_manager, "is_model_downloaded", lambda _mid: False)

    text, engine = ocr_image(SCAN_PNG, mode="mlx")
    assert engine == "vision"
    assert "Apple Silicon OCR" in text
