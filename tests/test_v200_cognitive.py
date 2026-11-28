"""Comprehensive v2.0.0 regression & guardrail test suite for TextuAI Cognitive Book Engine.

Covers all 10 anti-hallucination, layout, structure, and KDP EPUB3 guardrails:
1. Empirical OCR diacritics & homoglyphs (`kohě`, `tillě`, `pěr`, `idetě`, `Jloj`, `veğantë`, `diatektikë`, `realifet`).
2. `EditVeto` deterministic gate (blocks Geg dialect modernization, paraphrases, >±2 word shifts, <92% similarity).
3. Evidence-Quoted Book Comprehension & Unified Colophon (rejects hallucinated LLM fields lacking verbatim quotes).
4. 3-Filter Structural Sequence Auditor (recovers subtle `I–IV` before `V` in strictly monotonic order).
5. XY-Cut 2-column geometric layout segmentation (Column 1 top-to-bottom -> Column 2 top-to-bottom).
6. Multi-page footnote continuation stitching (`¹)` spanning Page 4->5 + `²)` on Page 8) & KDP bi-directional links.
7. Semantic tables (<=4 cols -> HTML `<table>`, >4 cols -> B&W raster figure) & `<ul>`/`<ol>` lists.
8. Clickable B&W Figure Appendix (default) & Inline B&W Figure mode with bi-directional links.
9. Unified Colophon page, 100% hyperlinked TOC (`nav.xhtml` + `toc.ncx` + `toc_page.xhtml`) & 8-check `Kindle-Ready ✓`.
10. FastAPI `/api/health` (`2.0.0`) & `/api/convert` (`pipeline_mode="cognitive"` vs `"fast"`, `ai_audit` payload).
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.cleaner import clean_albanian_document, clean_document
from backend.cognitive import (
    apply_edit_veto,
    audit_heading_sequence,
    build_protected_glossary,
    comprehend_book,
    detect_suspicious_spans,
    run_cognitive_pipeline,
)
from backend.formats import export_document, ingest_file, validate_epub
from backend.ir import DocumentIR, DocumentMetadata, TextBlock, normalize_text

FIXTURES = Path(__file__).resolve().parent / "fixtures"
V200_PDF = FIXTURES / "v200_cognitive_book.pdf"


class _MockHallucinatingOllama:
    """Mock Ollama returning both hallucinated colophon fields and unauthorized Geg rewrites."""

    def __init__(self, payload: dict[str, Any] | None = None, text_reply: str | None = None) -> None:
        self._payload = payload
        self._text_reply = text_reply
        self.model = "gemma4-mock"

    def detect_model(self) -> str:
        return self.model

    def chat_json(self, prompt: str, system: str = "", **kwargs: Any) -> dict[str, Any] | None:
        return self._payload

    def generate_text(self, prompt: str, system: str = "", **kwargs: Any) -> str | None:
        return self._text_reply


def test_g1_g2_edit_veto_accepts_empirical_ocr_and_vetoes_geg_dialect_and_paraphrase() -> None:
    """Guardrails 1 & 2: EditVeto accepts visual OCR fixes and strictly vetoes dialect/paraphrase."""
    # Case A: Empirical OCR fixes ACCEPTED
    ocr_1 = "Një kohě e tillě pěr idetě."
    llm_1 = "Një kohë e tillë për idetë."
    out_1, acc_1, vet_1 = apply_edit_veto(
        ocr_1,
        llm_1,
        suspicious_tokens={"kohě", "tillě", "pěr", "idetě"},
        protected_glossary=set(),
        page=4,
    )
    assert out_1 == "Një kohë e tillë për idetë."
    assert len(acc_1) == 4
    assert len(vet_1) == 0

    # Case B: Mid-sentence J -> l and ğ -> ç ACCEPTED
    ocr_2 = "Këto Jloj fantazmash nuk kanë ndonjë emër të veğantë."
    llm_2 = "Këto lloj fantazmash nuk kanë ndonjë emër të veçantë."
    out_2, acc_2, vet_2 = apply_edit_veto(
        ocr_2,
        llm_2,
        suspicious_tokens={"Jloj", "veğantë"},
        protected_glossary=set(),
        page=4,
    )
    assert out_2 == "Këto lloj fantazmash nuk kanë ndonjë emër të veçantë."
    assert {(e["original"], e["corrected"]) for e in acc_2} == {("Jloj", "lloj"), ("veğantë", "veçantë")}
    assert len(vet_2) == 0

    # Case C: Geg dialect modernization strictly VETOED verbatim
    ocr_3 = "Kjo punë asht e rëndë për me shkue në qishtu rruge."
    llm_3 = "Kjo punë është e rëndë për të shkuar në kështu rruge."
    out_3, acc_3, vet_3 = apply_edit_veto(
        ocr_3,
        llm_3,
        suspicious_tokens=set(),
        protected_glossary={"asht", "shkue", "qishtu"},
        page=4,
    )
    assert out_3 == ocr_3
    assert len(acc_3) == 0
    assert len(vet_3) >= 1

    # Case D: Word-count / paraphrase lock rejects whole block
    ocr_4 = "Një fjali e shkurtër historike."
    llm_4 = "Kjo është një rishkrim i gjatë krejtësisht i shpikur nga modeli me fjalë të reja."
    out_4, acc_4, vet_4 = apply_edit_veto(
        ocr_4,
        llm_4,
        suspicious_tokens={"fjali"},
        protected_glossary=set(),
        page=5,
    )
    assert out_4 == ocr_4
    assert len(acc_4) == 0
    assert len(vet_4) >= 1


def test_g3_evidence_quoted_comprehension_rejects_hallucinations() -> None:
    """Guardrail 3: Comprehension verifies verbatim quotes from pages 1-10 and rejects hallucinations."""
    ir = ingest_file(V200_PDF, ocr_enabled=False)
    mock_hallucinator = _MockHallucinatingOllama(
        payload={
            "title": {"value": "FILOZOFIA E QYTETIT TË VJETËR", "quote": "FILOZOFIA E QYTETIT TË VJETËR", "page": 1},
            "author": {"value": "Ismail Kadare", "quote": "Shkruar nga Ismail Kadare", "page": 1},  # Hallucinated!
            "publisher": {"value": "Hallucinated Press", "quote": "Hallucinated Press", "page": 2},  # Hallucinated!
            "year": {"value": "1985", "quote": "Botuar 1985", "page": 2},  # Hallucinated!
        }
    )
    profile = comprehend_book(ir, ollama_client=mock_hallucinator, use_ollama=True)

    # Hallucinated values MUST be rejected; verified deterministic quotes from pages 1-3 succeed!
    assert profile.title == "FILOZOFIA E QYTETIT TË VJETËR"
    assert profile.subtitle == "Një studim mbi mendimin e lashtë"
    assert profile.author == "Eqrem Çabej"
    assert profile.author != "Ismail Kadare"
    assert profile.author != "Arben Hoxha"  # Never confuse Translator for Author!
    assert profile.translator == "Arben Hoxha"
    assert profile.editor == "Mira Kola"
    assert profile.proofreader_lektor == "Dritan Basha"
    assert profile.publisher == "Shtëpia Botuese Onufri"
    assert profile.year == "2024"
    assert len(profile.special_notes) >= 2
    assert "author" in profile.evidence and "Eqrem Çabej" in profile.evidence["author"]["quote"]
    assert "translator" in profile.evidence and profile.evidence["translator"]["page"] == 2


def test_g4_g5_g6_g7_g8_g9_full_cognitive_book_pipeline_to_kdp_epub3(tmp_path: Path) -> None:
    """Guardrails 4-9: Full 90/9/1 Cognitive pipeline on v200_cognitive_book.pdf -> Kindle-Ready EPUB3."""
    ir = ingest_file(V200_PDF, ocr_enabled=False)
    ir.figure_mode = "appendix"
    ir = clean_document(ir, enable_polish=False, albanian_fix=False, ocr_proofread=False)
    ir = run_cognitive_pipeline(ir, pdf_path=V200_PDF, enable_mlx_reread=False, use_ollama=False)
    clean_albanian_document(ir, enabled=True)

    full_body = "\n".join(b.text for b in ir.blocks if b.text)

    # Guardrail 1 & 2: Empirical OCR repairs accepted, Geg dialect preserved verbatim
    assert "Një kohë e tillë për idetë e reja" in full_body
    assert "Këto lloj fantazmash nuk kanë ndonjë emër të veçantë" in full_body
    assert "Në dialektikë, realitet i kohës" in full_body
    assert "Kjo punë asht e rëndë për me shkue ma tej në qishtu rruge." in full_body
    assert len(ir.ai_audit.accepted_edits) >= 6

    # Guardrail 4: Sequence Auditor recovered I, II, III, IV before V in strictly monotonic order
    headings = [(b.text, b.page) for b in ir.blocks if b.kind == "heading"]
    recovered_titles = [h["text"] for h in ir.ai_audit.recovered_headings]
    for expected in ("I. Hyrja", "II. Metoda", "III. Analiza", "IV. Kthesa"):
        assert expected in recovered_titles, f"Missing recovered heading {expected}: {recovered_titles}"
    roman_pages = [
        next(p for t, p in headings if t.startswith(prefix))
        for prefix in ("I. ", "II. ", "III. ", "IV. ", "V. ")
    ]
    assert roman_pages == sorted(roman_pages) and len(set(roman_pages)) == 5, roman_pages

    # Guardrail 5: XY-Cut 2-column reading order on Page 5 (Left column strictly before Right column)
    p5_text = "\n".join(b.text for b in ir.blocks if b.page == 5)
    assert p5_text.index("Kolona e majtë") < p5_text.index("Shtresa e parë")
    assert p5_text.index("Shtresa e parë") < p5_text.index("Kolona e djathtë")
    assert p5_text.index("Kolona e djathtë") < p5_text.index("Shtresa e dytë")

    # Guardrail 6: Multi-page footnote (Page 4 -> Page 5) stitched into 1 complete footnote + Page 8 footnote
    assert len(ir.footnotes) == 2
    assert "vazhdon pa ndalur në faqen pasuese me referencë të plotë bibliografike." in ir.footnotes[0].text
    assert "katalogun e botimeve klasike në Tiranë dhe Prishtinë." in ir.footnotes[1].text

    # Guardrail 7: Semantic <ul> bullet list, <ol> ordered list, and 3-col <table>
    assert any(b.kind == "list_item" and "dialektit" in b.text for b in ir.blocks)
    assert any(b.kind == "ordered_list_item" and "Apple Vision" in b.text for b in ir.blocks)
    table_blocks = [b for b in ir.blocks if b.kind == "table" and b.table_rows]
    assert len(table_blocks) >= 1
    assert any("Herakliti" in " ".join(r) for r in table_blocks[0].table_rows or [])
    assert ir.ai_audit.tables_structured >= 1

    # Guardrail 8: Embedded diagram extracted as crisp grayscale/B&W PNG
    assert len(ir.figures) >= 1
    assert any(b.kind == "figure_ref" for b in ir.blocks)

    # Guardrail 9: Export Appendix Mode EPUB3 & pass ALL 8 Kindle-Ready checks
    out_appendix = tmp_path / "v200_appendix.epub"
    export_document(ir, "epub", out_appendix, preserve_structure=True)
    report = validate_epub(out_appendix)
    assert report["valid"] is True, report
    assert report["kindle_ready"] is True, report
    assert all(report["checks"].values()), report["checks"]
    assert report["toc_links_total"] >= 5
    assert report["toc_links_verified"] == report["toc_links_total"]
    assert report["figures_verified"] >= 1
    assert report["noteref_count"] == 2
    assert report["footnote_count"] == 2

    with zipfile.ZipFile(out_appendix, "r") as zf:
        names = set(zf.namelist())
        assert "EPUB/colophon.xhtml" in names
        assert "EPUB/toc_page.xhtml" in names
        assert "EPUB/figures.xhtml" in names
        colophon_html = zf.read("EPUB/colophon.xhtml").decode("utf-8")
        assert "Eqrem Çabej" in colophon_html
        assert "Arben Hoxha" in colophon_html
        assert "Mira Kola" in colophon_html
        assert "Dritan Basha" in colophon_html
        assert "Shtëpia Botuese Onufri" in colophon_html

        figures_html = zf.read("EPUB/figures.xhtml").decode("utf-8")
        assert 'id="fig-1"' in figures_html
        assert 'class="fn-back"' in figures_html

        # Verify Markdown also renders semantic table, lists, and footnotes
        md_out = tmp_path / "v200_book.md"
        export_document(ir, "md", md_out, preserve_structure=True)
        md = md_out.read_text(encoding="utf-8")
        assert "| Periudha | Qyteti | Mendimtari |" in md
        assert "1. Skanimi i shpejtë me Apple Vision" in md
        assert "[^1]:" in md and "[^2]:" in md

    # Also test Inline B&W Figure Mode EPUB3
    ir.figure_mode = "inline"
    out_inline = tmp_path / "v200_inline.epub"
    export_document(ir, "epub", out_inline, preserve_structure=True)
    inline_report = validate_epub(out_inline)
    assert inline_report["valid"] is True and inline_report["kindle_ready"] is True
    with zipfile.ZipFile(out_inline, "r") as zf:
        assert "EPUB/figures.xhtml" not in set(zf.namelist())
        all_chaps = "\n".join(
            zf.read(n).decode("utf-8") for n in zf.namelist() if n.startswith("EPUB/chap_")
        )
        assert 'class="inline-figure"' in all_chaps


def test_g7_wide_table_over_4_cols_rasterizes_to_bw_figure(tmp_path: Path) -> None:
    """Guardrail 7b: Wide tables (>4 columns) rasterize cleanly to crisp B&W figure in Appendix."""
    wide_pdf = tmp_path / "wide_table.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    tx0, ty0 = 40.0, 120.0
    col_w = 85.0
    row_h = 26.0
    rows = [
        ["Viti", "Qyteti", "Autori", "Botuesi", "Gjuha", "Tirazhi"],
        ["1920", "Shkodër", "Fishta", "Franc.", "SQ", "2000"],
        ["1971", "Tiranë", "Kadare", "Naim", "SQ", "5000"],
    ]
    for r in range(len(rows) + 1):
        page.draw_line((tx0, ty0 + r * row_h), (tx0 + 6 * col_w, ty0 + r * row_h), width=0.8)
    for c in range(7):
        page.draw_line((tx0 + c * col_w, ty0), (tx0 + c * col_w, ty0 + len(rows) * row_h), width=0.8)
    for r_i, row in enumerate(rows):
        for c_i, cell in enumerate(row):
            page.insert_text((tx0 + c_i * col_w + 5, ty0 + r_i * row_h + 16), cell, fontsize=9)
    doc.save(wide_pdf)
    doc.close()

    ir = ingest_file(wide_pdf, ocr_enabled=False)
    assert ir.ai_audit.tables_rasterized >= 1
    assert any(f.is_table_fallback for f in ir.figures)


def test_g10_api_v200_health_and_cognitive_vs_fast_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guardrail 10: /api/health reports v2.0.0 + Ollama status; /api/convert runs Cognitive & Fast."""
    monkeypatch.setenv("TEXTUAI_OUTPUT_DIR", str(tmp_path / "outputs"))
    from backend.api.main import app

    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    h_json = h.json()
    assert h_json["version"].startswith("2.0.")
    assert "ollama_available" in h_json
    assert "ollama_model" in h_json

    # Cognitive AI mode -> EPUB3 with Appendix figures + AI Audit payload
    with V200_PDF.open("rb") as fh:
        res_cog = client.post(
            "/api/convert",
            files={"file": ("v200_cognitive_book.pdf", fh, "application/pdf")},
            data={
                "output_format": "epub",
                "clean_book_text": "true",
                "ocr_mode": "off",
                "pipeline_mode": "cognitive",
                "figure_mode": "appendix",
                "rename_mode": "kindle",
                "auto_cover": "always",
            },
        )
    assert res_cog.status_code == 200, res_cog.text
    d_cog = res_cog.json()
    assert d_cog["epub_validation"]["valid"] is True
    assert d_cog["epub_validation"]["kindle_ready"] is True
    assert d_cog["ai_audit"]["mode"] == "cognitive"
    assert len(d_cog["ai_audit"]["accepted_edits"]) >= 6
    assert len(d_cog["ai_audit"]["recovered_headings"]) == 4
    assert d_cog["ai_audit"]["toc_links_verified"] == d_cog["ai_audit"]["toc_links_total"]
    assert d_cog["ai_audit"]["figures_linked"] >= 1
    assert d_cog["colophon"]["translator"] == "Arben Hoxha"
    assert d_cog["colophon"]["editor"] == "Mira Kola"
    assert d_cog["colophon"]["proofreader_lektor"] == "Dritan Basha"
    assert d_cog["output_filename"].startswith("Eqrem Çabej - ")

    # Fast mode comparison
    with V200_PDF.open("rb") as fh:
        res_fast = client.post(
            "/api/convert",
            files={"file": ("v200_cognitive_book.pdf", fh, "application/pdf")},
            data={
                "output_format": "epub",
                "clean_book_text": "true",
                "ocr_mode": "off",
                "pipeline_mode": "fast",
                "figure_mode": "appendix",
            },
        )
    assert res_fast.status_code == 200, res_fast.text
    d_fast = res_fast.json()
    assert d_fast["ai_audit"]["mode"] == "fast"
    assert d_fast["epub_validation"]["kindle_ready"] is True
