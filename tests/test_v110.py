"""Comprehensive v1.1.0 pytest suite covering:
1. AI/heuristic Smart Rename (`Rename for Kindle` & `Custom Rename`) + EPUB OPF metadata (`dc:creator`, `file-as`, `dc:title`).
2. Minimalist 1600x2560 Swiss/Braun Auto-Cover generation (Albanian ë/ç/Ë/Ç rendering + valid EPUB cover embedding & PDF cover page).
3. Unlimited Streaming Batch Queue (16 synthetic files) + Live Time & Hardware Estimator (`/api/estimate`).
4. Zero-Account `Check for Updates` (`latest.json` version comparison & SHA-256 verification against a local mock HTTP server).
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.estimator import estimate_batch, get_hardware_telemetry, recommended_workers
from backend.ir import DocumentIR, DocumentMetadata, TextBlock
from backend.metadata import (
    COVER_HEIGHT,
    COVER_WIDTH,
    extract_author_title,
    format_smart_filename,
    generate_cover_thumbnail_data_url,
    generate_minimal_cover,
    is_messy_stem,
    make_file_as,
)
from backend.updater import (
    check_for_updates,
    download_and_install_update,
    is_newer_version,
    parse_semver,
    verify_sha256,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("TEXTUAI_OUTPUT_DIR", str(tmp_path / "outputs"))
    from backend.api.main import app

    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Smart Rename (Kindle & Custom) + EPUB Metadata
# ---------------------------------------------------------------------------


def test_smart_rename_extracts_author_and_title_from_messy_filename() -> None:
    assert is_messy_stem("scan_042")
    assert is_messy_stem("IMG_9912")
    assert not is_messy_stem("Ismail Kadare - Kronikë në gur")

    ir = DocumentIR(
        metadata=DocumentMetadata(source_format="pdf", source_filename="scan_042.pdf"),
        blocks=[
            TextBlock(kind="heading", level=1, text="Kronikë në Gur dhe Çështja e Fjalës"),
            TextBlock(kind="paragraph", text="Nga Ismail Kadare"),
            TextBlock(kind="paragraph", text="Në qytetin e gurtë, çdo shtëpi kishte çatitë e veta."),
        ],
    )
    author, title = extract_author_title(ir, source_filename="scan_042.pdf")
    assert author == "Ismail Kadare"
    assert title == "Kronikë në Gur dhe Çështja e Fjalës"
    assert make_file_as(author) == "Kadare, Ismail"

    kindle_name = format_smart_filename(author, title, mode="kindle")
    assert kindle_name == "Ismail Kadare - Kronikë në Gur dhe Çështja e Fjalës"

    custom_name = format_smart_filename(author, title, mode="custom", template="{Title} ({Author})")
    assert custom_name == "Kronikë në Gur dhe Çështja e Fjalës (Ismail Kadare)"

    no_author_custom = format_smart_filename("", title, mode="custom", template="{Author} - {Title}")
    assert no_author_custom == "Kronikë në Gur dhe Çështja e Fjalës"


def test_api_convert_kindle_rename_and_auto_cover_epub(client: TestClient) -> None:
    pdf_bytes = (FIXTURES / "kindle_book_test.pdf").read_bytes()
    res = client.post(
        "/api/convert",
        files={"file": ("scan_042.pdf", pdf_bytes, "application/pdf")},
        data={
            "output_format": "epub",
            "clean_book_text": "true",
            "ocr_mode": "off",
            "preserve_structure": "true",
            "rename_mode": "kindle",
            "auto_cover": "missing",
            "cover_theme": "dark",
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()

    # Renamed cleanly using embedded metadata ("Autori i Testit - Historia e Shkrimit — History of Print")
    assert "Autori i Testit" in body["output_filename"]
    assert "Historia e Shkrimit" in body["output_filename"]
    assert body["output_filename"].endswith(".epub")
    assert body["cover_preview_data_url"].startswith("data:image/png;base64,")

    epub_path = Path(body["output_path"])
    assert epub_path.exists()
    with zipfile.ZipFile(epub_path, "r") as zf:
        names = set(zf.namelist())
        assert "EPUB/images/cover.png" in names
        opf = zf.read("EPUB/content.opf").decode("utf-8")
        assert "cover-image" in opf
        assert "Autori i Testit" in opf
        assert "Testit, Autori i" in opf
        assert "Historia e Shkrimit" in opf

        cover_img = Image.open(io.BytesIO(zf.read("EPUB/images/cover.png")))
        assert cover_img.size == (COVER_WIDTH, COVER_HEIGHT)


# ---------------------------------------------------------------------------
# 2. Minimalist 1600x2560 Swiss/Braun Cover Generator (Dark & Light + ë/ç)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_minimal_cover_generator_dimensions_and_albanian_diacritics(theme: str) -> None:
    png_bytes = generate_minimal_cover(
        title="Çështja e Gjuhës Shqipe: Ëndrrat e Qytetit",
        author="Ismail Kadare",
        theme=theme,
        accent_index=0,
        output_format="png",
    )
    img = Image.open(io.BytesIO(png_bytes))
    assert img.size == (1600, 2560)
    # Confirm non-uniform cover (has text + accent bar + frame)
    extrema = img.convert("RGB").getextrema()
    assert any(hi - lo > 100 for lo, hi in extrema)

    thumb_url = generate_cover_thumbnail_data_url(png_bytes, width=160)
    assert thumb_url.startswith("data:image/png;base64,")


def test_pdf_export_with_auto_cover_prepends_cover_page(client: TestClient) -> None:
    md_bytes = (FIXTURES / "sample.md").read_bytes()
    res = client.post(
        "/api/convert",
        files={"file": ("sample.md", md_bytes, "text/markdown")},
        data={
            "output_format": "pdf",
            "clean_book_text": "false",
            "ocr_mode": "off",
            "auto_cover": "always",
            "cover_theme": "light",
            "custom_filename": "Udhëzuesi_Shqip",
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["output_filename"] == "Udhëzuesi_Shqip.pdf"
    assert body["cover_preview_data_url"].startswith("data:image/png;base64,")

    doc = pymupdf.open(body["output_path"])
    assert len(doc) >= 2  # Page 0 is cover image + Page 1+ is content
    assert len(doc[0].get_images()) == 1
    doc.close()


# ---------------------------------------------------------------------------
# 3. Unlimited Streaming Batch Queue (16 files) + Live Estimator
# ---------------------------------------------------------------------------


def test_hardware_telemetry_and_estimate_endpoint(client: TestClient) -> None:
    hw = get_hardware_telemetry()
    assert hw["cores"] >= 1
    assert hw["total_ram_gb"] > 0
    assert hw["free_ram_gb"] >= 0
    assert recommended_workers("mlx") == 1
    assert recommended_workers("vision") >= 1

    res = client.post(
        "/api/estimate",
        files=[
            ("files", ("book_bilingual.pdf", (FIXTURES / "book_bilingual.pdf").read_bytes(), "application/pdf")),
            ("files", ("scanned_blurred.pdf", (FIXTURES / "scanned_blurred.pdf").read_bytes(), "application/pdf")),
        ],
    )
    assert res.status_code == 200, res.text
    est = res.json()
    assert est["file_count"] == 2
    assert est["digital_pages"] >= 5
    assert est["scanned_pages"] >= 2
    assert est["est_seconds_mlx"] > est["est_seconds_vision"]
    assert "hardware" in est and est["hardware"]["total_ram_gb"] > 0


def test_unlimited_streaming_batch_16_files(client: TestClient) -> None:
    """Verify arbitrarily large queues (16 files) stream cleanly without limits."""
    files = []
    for idx in range(1, 17):
        content = (
            f"# Dokumenti Numër {idx}\n\n"
            f"Nga Autori {idx}\n\n"
            f"Ky është skedari {idx} me shkronjat ë, ç, Ë dhe Ç.\n"
        ).encode("utf-8")
        files.append(("files", (f"scan_{idx:03d}.md", content, "text/markdown")))

    res = client.post(
        "/api/batch",
        files=files,
        data={
            "output_format": "txt",
            "clean_book_text": "true",
            "ocr_mode": "off",
            "rename_mode": "custom",
            "rename_template": "{Title} ({Author})",
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["count"] == 16
    assert len(body["results"]) == 16
    assert all(r["ok"] for r in body["results"])
    assert any("Dokumenti Numër 16" in r["output_filename"] for r in body["results"])


# ---------------------------------------------------------------------------
# 4. Zero-Account Check for Updates (`latest.json` + SHA-256 + Local Mock Server)
# ---------------------------------------------------------------------------


def test_semver_comparison_and_sha256_verification(tmp_path: Path) -> None:
    assert parse_semver("v1.1.0") == (1, 1, 0)
    assert is_newer_version("1.2.0", "1.1.0") is True
    assert is_newer_version("v1.1.1", "1.1.0") is True
    assert is_newer_version("1.1.0", "1.1.0") is False
    assert is_newer_version("1.0.9", "1.1.0") is False

    sample = tmp_path / "payload.bin"
    sample.write_bytes(b"TextuAI-v1.1.0-payload")
    good_hash = hashlib.sha256(b"TextuAI-v1.1.0-payload").hexdigest()
    assert verify_sha256(sample, good_hash) is True
    assert verify_sha256(sample, "0" * 64) is False


def test_updater_against_local_mock_http_server(tmp_path: Path) -> None:
    """Spin up a local HTTP server serving `latest.json` and a mock zip bundle to verify
    update detection, SHA-256 rejection on mismatch, and atomic bundle replacement.
    """
    # Build a tiny mock TextuAI.app inside a .zip archive
    mock_stage = tmp_path / "stage"
    mock_app = mock_stage / "TextuAI.app" / "Contents"
    mock_app.mkdir(parents=True)
    (mock_app / "Info.plist").write_text("<plist>v1.2.0</plist>", encoding="utf-8")

    zip_path = tmp_path / "TextuAI-1.2.0.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(mock_app / "Info.plist", "TextuAI.app/Contents/Info.plist")
    zip_bytes = zip_path.read_bytes()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()

    manifest_holder: dict[str, dict] = {}

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/latest.json":
                payload = json.dumps(manifest_holder["data"]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path == "/TextuAI-1.2.0.zip":
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(len(zip_bytes)))
                self.end_headers()
                self.wfile.write(zip_bytes)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    manifest_holder["data"] = {
        "version": "1.2.0",
        "download_url": f"http://127.0.0.1:{port}/TextuAI-1.2.0.zip",
        "sha256": zip_sha,
        "size_bytes": len(zip_bytes),
        "notes": "Përditësim i ri me ë dhe ç.",
    }
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        manifest_url = f"http://127.0.0.1:{port}/latest.json"

        # 1. Newer version detected cleanly
        chk = check_for_updates("1.1.0", manifest_url=manifest_url)
        assert chk["status"] == "update_available"
        assert chk["latest_version"] == "1.2.0"
        assert chk["sha256"] == zip_sha
        assert "ë" in chk["notes"]

        # 2. Same version -> up_to_date
        chk_same = check_for_updates("1.2.0", manifest_url=manifest_url)
        assert chk_same["status"] == "up_to_date"

        # 3. 404 -> graceful unconfigured status
        chk_404 = check_for_updates("1.1.0", manifest_url=f"http://127.0.0.1:{port}/missing.json")
        assert chk_404["status"] == "unconfigured"

        # 4. Tampered SHA-256 must be rejected without touching target_app
        target_app = tmp_path / "Installed" / "TextuAI.app"
        (target_app / "Contents").mkdir(parents=True)
        (target_app / "Contents" / "Info.plist").write_text("<plist>v1.1.0</plist>", encoding="utf-8")

        with pytest.raises(ValueError, match="SHA-256"):
            download_and_install_update(
                chk["download_url"],
                "f" * 64,
                target_app=target_app,
                relaunch=False,
            )
        assert "v1.1.0" in (target_app / "Contents" / "Info.plist").read_text(encoding="utf-8")

        # 5. Valid SHA-256 installs cleanly & replaces target_app atomically
        inst = download_and_install_update(
            chk["download_url"],
            zip_sha,
            target_app=target_app,
            relaunch=False,
        )
        assert inst["ok"] is True
        assert inst["sha256_verified"] is True
        assert "v1.2.0" in (target_app / "Contents" / "Info.plist").read_text(encoding="utf-8")
    finally:
        server.shutdown()
        server.server_close()
