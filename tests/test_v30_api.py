"""Tests for TextuAI v3.0 Core FastAPI Server (`core/api.py`) & minimalist `frontend_v3/` SPA."""

from __future__ import annotations

import ast
from pathlib import Path

from fastapi.testclient import TestClient

from core.api import app

FORBIDDEN_IMPORTS = frozenset({"backend", "mlx", "mlx_vlm", "torch", "transformers", "ollama"})


def test_core_api_has_zero_legacy_or_ai_imports():
    api_file = Path(__file__).resolve().parents[1] / "core" / "api.py"
    tree = ast.parse(api_file.read_text(encoding="utf-8"), filename=str(api_file))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in FORBIDDEN_IMPORTS
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in FORBIDDEN_IMPORTS


def test_core_api_health_modules_and_spa():
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["version"] == "3.0.0-core"
    assert body["supported_outputs"] == ["txt", "md", "pdf", "epub", "rtf"]
    assert len(body["modules"]) >= 5

    idx = client.get("/")
    assert idx.status_code == 200
    assert "TextuAI" in idx.text
    assert "Vibe coded" not in idx.text


def test_core_api_convert_and_download_albanian_md(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TEXTUAI_OUTPUT_DIR", str(tmp_path))
    client = TestClient(app)
    sample = "# Kapitulli I\n\nKjo eshte nje prove me shkronjat ë, ç dhe njerë- zit.\n".encode("utf-8")
    resp = client.post(
        "/api/convert",
        files={"file": ("prove.md", sample, "text/markdown")},
        data={"output_format": "md", "clean_book_text": "true", "albanian_fix": "true"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "është" in data["after_text"]
    assert "një" in data["after_text"]
    assert "njerëzit" in data["after_text"]

    dl = client.get(f"/api/download/{data['job_id']}")
    assert dl.status_code == 200
    assert "njerëzit".encode("utf-8") in dl.content
