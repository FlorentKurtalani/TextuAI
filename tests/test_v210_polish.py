"""Regression tests for TextuAI v2.1.0 surgical polish on top of the 5-stage cascade:
- Ollama auto-selection strictly excludes `gemma4-1564`, `screenplay`, `coder`, `embed`.
- Exact front-matter from "77-Etika e Autenticitetit - Charles Taylor.pdf" through Stage 1
  geometric layout + Stage 3 Book DNA:
    * title == "Etika e Autenticitetit"
    * author == "Charles Taylor"
    * translator == "Virgjil Muçi"
    * editor == "Arben Imami"
    * series == "Kolana e Filozofisë dhe e Shkencave Politike"
    * "Dita 2000" in publisher
    * year == "2000"
    * grounded non-empty description
    * `Camc` is NOT promoted to a heading (`H1`/`H2`/`##`).
- `/api/health` reports `version == "2.1.1"`.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.main import app
from backend.cascade import CheckpointManager, analyze_geometric_layout, run_stage3_book_dna
from backend.cognitive.ollama_client import _select_preferred_model, is_excluded_model


def test_v210_ollama_strict_model_filter_excludes_1564_and_domain_models():
    assert is_excluded_model("gemma4-1564:latest")
    assert is_excluded_model("screenplay-pro:latest")
    assert is_excluded_model("qwen2.5-coder:32b")
    assert is_excluded_model("nomic-embed-text:latest")

    selected = _select_preferred_model(
        [
            "gemma4-1564:latest",
            "qwen2.5-coder:14b",
            "nomic-embed-text:latest",
            "qwen3.8:27b",
            "gemma4:31b",
        ]
    )
    assert selected == "gemma4:31b"


def test_v210_stage1_and_stage3_charles_taylor_role_separation_and_no_camc_heading(tmp_path: Path):
    raw_pages = [
        {
            "page": 1,
            "is_ocr": True,
            "lines": [
                {"page": 1, "text": "KOLANA E FILOZOFISË DHE E SHKENCAVE POLITIKE", "confidence": 0.94, "bbox": [0.10, 0.12, 0.80, 0.018]},
                {"page": 1, "text": "Charles Taylor", "confidence": 0.96, "bbox": [0.25, 0.24, 0.50, 0.022]},
                {"page": 1, "text": "Etika e Autenticitetit", "confidence": 0.97, "bbox": [0.18, 0.34, 0.64, 0.032]},
                {"page": 1, "text": "Dita 2000 - ISP", "confidence": 0.93, "bbox": [0.30, 0.78, 0.40, 0.018]},
                {"page": 1, "text": "Tiranë, 2000", "confidence": 0.95, "bbox": [0.36, 0.84, 0.28, 0.017]},
            ],
        },
        {
            "page": 2,
            "is_ocr": True,
            "lines": [
                {"page": 2, "text": "Camc", "confidence": 0.62, "bbox": [0.42, 0.14, 0.12, 0.026]},
                {"page": 2, "text": "Përkthyer nga anglishtja", "confidence": 0.95, "bbox": [0.12, 0.28, 0.60, 0.018]},
                {"page": 2, "text": "Virgjil Muçi", "confidence": 0.96, "bbox": [0.12, 0.32, 0.40, 0.018]},
                {"page": 2, "text": "Drejtues i kolanës", "confidence": 0.94, "bbox": [0.12, 0.40, 0.50, 0.018]},
                {"page": 2, "text": "Arben Imami", "confidence": 0.96, "bbox": [0.12, 0.44, 0.40, 0.018]},
                {"page": 2, "text": "Shtëpia Botuese Dita 2000", "confidence": 0.95, "bbox": [0.12, 0.54, 0.60, 0.018]},
            ],
        },
        {
            "page": 3,
            "is_ocr": True,
            "lines": [
                {"page": 3, "text": "Ky libër shqyrton kulturën bashkëkohore të autenticitetit dhe sfidat morale të individualizmit modern.", "confidence": 0.95, "bbox": [0.10, 0.20, 0.80, 0.018]},
            ],
        },
    ]

    annotated, _stats = analyze_geometric_layout(raw_pages)
    # Confirm `Camc` is NEVER tagged as H1 or H2 and never rendered as `#`/`##`
    camc_lines = [ln for ln in annotated[1]["lines"] if ln["text"].strip().lower() == "camc"]
    assert camc_lines and all(ln["tag"] == "BODY" for ln in camc_lines)
    assert "## Camc" not in annotated[1]["draft_text"]
    assert "# Camc" not in annotated[1]["draft_text"]

    ckpt = CheckpointManager("taylor210polish", work_root=tmp_path)
    dna = run_stage3_book_dna(
        {"pages": annotated},
        ckpt,
        source_filename="77-Etika e Autenticitetit - Charles Taylor.pdf",
        use_ollama=False,
    )
    meta = dna["metadata"]
    assert meta["title"] == "Etika e Autenticitetit"
    assert meta["author"] == "Charles Taylor"
    assert meta["translator"] == "Virgjil Muçi"
    assert meta["editor"] == "Arben Imami"
    assert meta["series"] == "Kolana e Filozofisë dhe e Shkencave Politike"
    assert "Dita 2000" in meta["publisher"]
    assert meta["year"] == "2000"
    assert len(meta["description"]) >= 25


def test_v210_health_version():
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["version"] == "2.1.1"
