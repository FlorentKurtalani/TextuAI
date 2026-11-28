"""Regression tests for TextuAI v2.0.2 fixes:
1. Ollama model selection excludes custom domain Modelfiles (`1564`, `screenplay`, `coder`, `embed`).
2. Strict colophon role separation on Albanian scanned front matter (`77-Etika e Autenticitetit - Charles Taylor.pdf`):
   - `Kolana e ...` -> `series` (NEVER `title`)
   - `Përkthyer nga anglishtja` -> `translator` (NEVER `author`)
   - `Drejtues i kolanës` -> `editor` (NEVER `author`)
   - `Dita 2000 - ISP` -> `publisher` (NEVER `title`)
   - Grounded non-empty `description` + explicit `comprehension_engine` audit field.
3. Garbage short-token headings (`Camc`) never promoted to `##`.
4. 4-step `pipeline_steps` checklist populated on `ir.ai_audit`.
"""

from __future__ import annotations

from backend.cleaner import clean_document
from backend.cognitive.comprehension import comprehend_book
from backend.cognitive.ollama_client import _select_preferred_model, is_excluded_model
from backend.cognitive.pipeline import run_cognitive_pipeline
from backend.ir import DocumentIR, DocumentMetadata, TextBlock


def test_ollama_model_selection_excludes_domain_modelfiles():
    assert is_excluded_model("gemma4-1564:latest")
    assert is_excluded_model("my-screenplay-writer:latest")
    assert is_excluded_model("qwen2.5-coder:14b")
    assert is_excluded_model("nomic-embed-text:latest")
    assert not is_excluded_model("gemma4:31b")
    assert not is_excluded_model("qwen3.8:27b")

    chosen = _select_preferred_model(
        [
            "gemma4-1564:latest",
            "qwen2.5-coder:32b",
            "nomic-embed-text:latest",
            "screenplay-albanian:latest",
            "gemma4:31b",
            "llama3:8b",
        ]
    )
    assert chosen == "gemma4:31b"

    # If ONLY excluded models are installed, return None rather than hijacking a screenplay/coder model.
    assert _select_preferred_model(["gemma4-1564:latest", "nomic-embed-text:latest"]) is None


def test_charles_taylor_albanian_colophon_role_separation_and_description():
    ir = DocumentIR(
        metadata=DocumentMetadata(
            source_format="pdf",
            source_filename="77-Etika e Autenticitetit - Charles Taylor.pdf",
            language="sq",
            page_count=4,
        ),
        blocks=[
            TextBlock(
                kind="paragraph",
                text=(
                    "KOLANA E FILOZOFISË DHE E SHKENCAVE POLITIKE\n"
                    "Charles Taylor\n"
                    "Etika e Autenticitetit\n"
                    "Dita 2000 - ISP\n"
                    "Tiranë, 2000"
                ),
                page=1,
                is_ocr=True,
                font_size=12.0,
            ),
            TextBlock(
                kind="paragraph",
                text=(
                    "Përkthyer nga anglishtja\n"
                    "Virgjil Muçi\n"
                    "Drejtues i kolanës\n"
                    "Arben Imami\n"
                    "Shtëpia Botuese Dita 2000"
                ),
                page=2,
                is_ocr=True,
                font_size=11.0,
            ),
            TextBlock(
                kind="paragraph",
                text="Camc",
                page=2,
                is_ocr=True,
                font_size=11.0,
            ),
            TextBlock(
                kind="paragraph",
                text=(
                    "Ky libër trajton kulturën bashkëkohore të autenticitetit dhe sfidat morale "
                    "të individualizmit në shoqërinë moderne."
                ),
                page=3,
                is_ocr=True,
                font_size=11.0,
            ),
        ],
    )

    intel = comprehend_book(ir, use_ollama=False)

    assert intel.title == "Etika e Autenticitetit"
    assert intel.author == "Charles Taylor"
    assert intel.translator == "Virgjil Muçi"
    assert intel.editor == "Arben Imami"
    assert "KOLANA E FILOZOFISË" in intel.series.upper()
    assert "Dita 2000" in intel.publisher
    assert intel.year == "2000"
    assert len(intel.description) >= 25
    assert ir.ai_audit.comprehension_engine == "heuristics"
    assert ir.metadata.series == intel.series
    assert ir.metadata.description == intel.description


def test_short_garbage_token_camc_not_promoted_to_heading_and_pipeline_steps():
    ir = DocumentIR(
        metadata=DocumentMetadata(
            source_format="pdf",
            source_filename="77-Etika e Autenticitetit - Charles Taylor.pdf",
            language="sq",
            page_count=3,
        ),
        blocks=[
            TextBlock(
                kind="paragraph",
                text="Charles Taylor\nEtika e Autenticitetit",
                page=1,
                bbox=(100.0, 200.0, 420.0, 260.0),
                page_width=600.0,
                page_height=800.0,
                is_ocr=True,
                font_size=12.0,
            ),
            TextBlock(
                kind="paragraph",
                text="Camc",
                page=2,
                bbox=(240.0, 140.0, 310.0, 160.0),
                page_width=600.0,
                page_height=800.0,
                is_ocr=True,
                font_size=12.0,
            ),
            TextBlock(
                kind="paragraph",
                text=(
                    "Kultura moderne e autenticitetit lind nga një ideal moral i fuqishëm "
                    "që meriton të rikuperohet me kujdes filozofik."
                ),
                page=3,
                bbox=(80.0, 140.0, 520.0, 220.0),
                page_width=600.0,
                page_height=800.0,
                is_ocr=True,
                font_size=11.0,
            ),
        ],
    )

    cleaned = clean_document(ir)
    camc_headings = [b for b in cleaned.blocks if b.kind == "heading" and b.text.strip().lower() == "camc"]
    assert camc_headings == []

    run_cognitive_pipeline(cleaned, enable_mlx_reread=False, use_ollama=False)
    assert len(cleaned.ai_audit.pipeline_steps) == 4
    step_ids = [s["id"] for s in cleaned.ai_audit.pipeline_steps]
    assert step_ids == ["layer0", "layer1", "layer2", "layer3"]
    assert all(s["status"] == "done" for s in cleaned.ai_audit.pipeline_steps)
