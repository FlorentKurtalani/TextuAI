"""End-to-end FastAPI tests for TextuAI backend."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("TEXTUAI_OUTPUT_DIR", str(tmp_path / "outputs"))
    from backend.api.main import app

    return TestClient(app)


def test_health_and_models(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["mlx_available"] is True
    assert data["vision_available"] is True
    assert data["model_downloaded"] is True

    mres = client.get("/api/models")
    assert mres.status_code == 200
    mdata = mres.json()
    assert len(mdata["models"]) >= 2
    assert any(m["id"] == "mlx-community/GLM-OCR-4bit" and m["downloaded"] for m in mdata["models"])


def test_convert_book_pdf_with_cleaning_and_download(client: TestClient) -> None:
    pdf_path = FIXTURES / "book_bilingual.pdf"
    with pdf_path.open("rb") as f:
        res = client.post(
            "/api/convert",
            files={"file": ("book_bilingual.pdf", f, "application/pdf")},
            data={
                "output_format": "md",
                "clean_book_text": "true",
                "ocr_mode": "off",
                "preserve_structure": "true",
                "mlx_polish": "false",
            },
        )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["output_format"] == "md"
    assert body["stats"]["headers_removed"] == 5
    assert body["stats"]["footers_removed"] == 5
    assert body["stats"]["page_numbers_removed"] == 5
    assert body["stats"]["hyphens_joined"] >= 8
    assert "KRONIKA E GURIT" in body["before_text"]
    assert "KRONIKA E GURIT" not in body["after_text"]
    assert "arkitekturën" in body["after_text"]
    assert "ë" in body["after_text"] and "ç" in body["after_text"]

    dl = client.get(f"/api/download/{body['job_id']}")
    assert dl.status_code == 200
    assert "arkitekturën" in dl.text


@pytest.mark.parametrize("fmt", ["txt", "md", "pdf", "epub", "rtf"])
def test_convert_all_five_output_formats(client: TestClient, fmt: str) -> None:
    fdx_path = FIXTURES / "sample.fdx"
    with fdx_path.open("rb") as f:
        res = client.post(
            "/api/convert",
            files={"file": ("sample.fdx", f, "application/xml")},
            data={
                "output_format": fmt,
                "clean_book_text": "true",
                "ocr_mode": "off",
                "preserve_structure": "true",
            },
        )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["output_format"] == fmt
    assert Path(body["output_path"]).exists()
    assert Path(body["output_path"]).stat().st_size > 50


def test_convert_hybrid_scanned_pdf_with_vision_ocr(client: TestClient) -> None:
    pdf_path = FIXTURES / "scanned_blurred.pdf"
    with pdf_path.open("rb") as f:
        res = client.post(
            "/api/convert",
            files={"file": ("scanned_blurred.pdf", f, "application/pdf")},
            data={
                "output_format": "txt",
                "clean_book_text": "false",
                "ocr_mode": "vision",
                "preserve_structure": "true",
            },
        )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["stats"]["ocr_pages"] >= 1
    assert body["stats"]["ocr_embedded_images"] >= 1
    assert "Apple Silicon OCR" in body["after_text"] or "Gjuh" in body["after_text"]
    assert "Embedded" in body["after_text"] or "Shënim" in body["after_text"]


def test_batch_conversion_and_reveal_guard(client: TestClient) -> None:
    files = [
        ("files", ("sample.txt", (FIXTURES / "sample.txt").read_bytes(), "text/plain")),
        ("files", ("sample.epub", (FIXTURES / "sample.epub").read_bytes(), "application/epub+zip")),
        ("files", ("sample.mobi", (FIXTURES / "sample.mobi").read_bytes(), "application/x-mobipocket-ebook")),
        ("files", ("sample.rtf", (FIXTURES / "sample.rtf").read_bytes(), "application/rtf")),
    ]
    res = client.post(
        "/api/batch",
        files=files,
        data={
            "output_format": "md",
            "clean_book_text": "true",
            "ocr_mode": "off",
            "preserve_structure": "true",
        },
    )
    assert res.status_code == 200, res.text
    results = res.json()["results"]
    assert len(results) == 4
    assert all(r["ok"] for r in results)
    for r in results:
        assert "ë" in r["after_text"] and "ç" in r["after_text"]

    # Security check: reveal must reject arbitrary system paths
    bad = client.post("/api/reveal", json={"path": "/etc/passwd"})
    assert bad.status_code == 403


def test_serves_frontend_spa(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "TextuAI" in res.text
