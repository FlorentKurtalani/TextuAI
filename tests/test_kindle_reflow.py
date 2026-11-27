"""Comprehensive tests for TextuAI's Kindle-Grade Reflowable Book & Footnote Pipeline."""

from __future__ import annotations

import re
import subprocess
import zipfile
from pathlib import Path

import pymupdf
import pytest
from bs4 import BeautifulSoup
from fastapi.testclient import TestClient

from backend.cleaner import clean_document
from backend.formats import export_document, ingest_file
from backend.formats.pdf_ingest import _ocr_text_to_blocks
from backend.ir import normalize_text
from backend.ocr.mlx_ocr import postprocess_ocr_book_text

FIXTURES = Path(__file__).resolve().parent / "fixtures"
KINDLE_PDF = FIXTURES / "kindle_book_test.pdf"


def test_kindle_book_spatial_reflow_headings_and_footnotes() -> None:
    """Verify H1/H2/H3 hierarchy, footnote isolation BEFORE stitching, and cross-page joins."""
    ir = ingest_file(KINDLE_PDF, ocr_enabled=False)
    assert ir.page_separator_ys == {1: [668.0], 2: [690.0], 3: [695.0]}

    cleaned = clean_document(ir)
    stats = cleaned.clean_stats

    assert stats.headers_removed == 4
    assert stats.footers_removed == 4
    assert stats.page_numbers_removed == 4
    assert stats.hyphens_joined == 2
    assert stats.headings_detected == 5
    assert stats.footnotes_isolated == 4
    assert stats.cross_page_joins == 3

    # Heading hierarchy (H1, H2, H3)
    headings = [(b.level, b.text) for b in cleaned.blocks if b.kind == "heading"]
    assert headings == [
        (1, "KAPITULLI I: QYTETI DHE FJALA"),
        (2, "1.1 Rrënjët e Gjuhës së Shkruar"),
        (3, "Shënim Metodologjik"),
        (1, "KAPITULLI II: SHTYPSHKRONJA E RE"),
        (2, "2.1 Tipografia Moderne Shqipe"),
    ]

    # Zero footnotes inside body paragraphs
    body_paragraphs = [b.text for b in cleaned.blocks if b.kind == "paragraph"]
    body_joined = "\n\n".join(body_paragraphs)
    for fn in cleaned.footnotes:
        assert fn.text not in body_joined, f"Footnote leaked into body prose: {fn.text}"

    # All 3 cross-page sentences stitched seamlessly into single paragraphs
    assert any(
        "trade routes in ancient Adriatic ports, preserving every diacritic cleanly" in p
        for p in body_paragraphs
    )
    assert any(
        "botuesit bashkëkohorë hartonin botime të qarta për lexuesit e rinj në Tiranë dhe Shkodër." in p
        for p in body_paragraphs
    )
    assert any(
        "Arkivi mblodhi botime nga Shkodra, Korça dhe Prishtina, ensuring seamless bilingual readability" in p
        for p in body_paragraphs
    )

    # All 4 inline markers linked to canonical [^1]..[^4]
    for fid in ("1", "2", "3", "4"):
        assert f"[^{fid}]" in body_joined

    # Footnotes preserve Albanian diacritics (ë, ç, Ë, Ç)
    fn_all = " ".join(fn.text for fn in cleaned.footnotes)
    for ch in ("ë", "ç", "Ë", "Ç"):
        assert ch in fn_all


def test_kindle_epub3_export_zero_margins_toc_and_popup_footnotes(tmp_path: Path) -> None:
    """Verify Kindle-ready EPUB3: zero fixed PDF margins, clickable TOC, and epub:type footnotes."""
    ir = clean_document(ingest_file(KINDLE_PDF, ocr_enabled=False))
    out_epub = tmp_path / "kindle_book_test.epub"
    export_document(ir, "epub", out_epub, preserve_structure=True)
    assert out_epub.exists() and out_epub.stat().st_size > 1000

    with zipfile.ZipFile(out_epub, "r") as zf:
        names = set(zf.namelist())
        assert "EPUB/chap_01.xhtml" in names
        assert "EPUB/chap_02.xhtml" in names
        assert "EPUB/nav.xhtml" in names
        assert "EPUB/toc.ncx" in names
        assert "EPUB/style/main.css" in names

        # 1. Zero fixed PDF margins & zero fixed page widths in EPUB CSS
        css = zf.read("EPUB/style/main.css").decode("utf-8")
        assert "margin: 0;" in css
        assert "padding: 0;" in css
        assert "width: auto;" in css
        assert "margin: 5% 6%" not in css
        assert "page-break-before: always;" in css
        # Ensure body block has no fixed pt/px/cm margins or widths
        body_rule = re.search(r"body\s*\{([^}]+)\}", css)
        assert body_rule is not None
        assert not re.search(r"(?:width|margin)\s*:\s*\d+(?:px|pt|cm|in)", body_rule.group(1))

        # 2. Valid clickable TOC in nav.xhtml AND toc.ncx (both H1 chapters + H2/H3 subheadings)
        nav_xml = zf.read("EPUB/nav.xhtml").decode("utf-8")
        ncx_xml = zf.read("EPUB/toc.ncx").decode("utf-8")
        for expected_toc in (
            "KAPITULLI I: QYTETI DHE FJALA",
            "1.1 Rrënjët e Gjuhës së Shkruar",
            "Shënim Metodologjik",
            "KAPITULLI II: SHTYPSHKRONJA E RE",
            "2.1 Tipografia Moderne Shqipe",
        ):
            assert expected_toc in nav_xml
            assert expected_toc in ncx_xml
        assert 'href="chap_01.xhtml#sec-1"' in nav_xml
        assert 'href="chap_02.xhtml#sec-1"' in nav_xml

        # 3. Standards-compliant EPUB3 Kindle pop-up footnotes (KDP chapter-scoped noteref <-> aside footnote)
        ch1 = zf.read("EPUB/chap_01.xhtml").decode("utf-8")
        ch2 = zf.read("EPUB/chap_02.xhtml").decode("utf-8")
        assert 'xmlns:epub="http://www.idpf.org/2007/ops"' in ch1
        assert 'xmlns:epub="http://www.idpf.org/2007/ops"' in ch2

        for fid in ("1", "2", "3"):
            assert 'epub:type="noteref"' in ch1
            assert f'id="ref-c1-n{fid}"' in ch1
            assert f'href="#fn-c1-n{fid}"' in ch1
            assert f'<aside id="fn-c1-n{fid}" epub:type="footnote" role="doc-footnote"' in ch1
            assert f'href="#ref-c1-n{fid}" class="fn-back"' in ch1
        assert 'id="ref-c2-n4"' in ch2
        assert 'href="#fn-c2-n4"' in ch2
        assert '<aside id="fn-c2-n4" epub:type="footnote" role="doc-footnote"' in ch2
        assert 'href="#ref-c2-n4" class="fn-back"' in ch2

        # 4. Zero footnote text inside main body paragraphs (outside <section class="footnotes">)
        for ch_html in (ch1, ch2):
            soup = BeautifulSoup(ch_html, "xml")
            for fn_sec in soup.find_all("section", class_="footnotes"):
                fn_sec.decompose()
            body_only = soup.get_text(" ")
            assert "Arkivi Qendror Shtetëror" not in body_only
            assert "Early printed volumes preserved" not in body_only
            assert "Çdo fusnotë izolohet" not in body_only
            assert "Përfshin pajisjet Kindle" not in body_only
            assert "HISTORIA E SHKRIMIT" not in body_only

        # 5. Albanian diacritics intact across chapters & footnotes
        combined = ch1 + ch2
        for ch in ("ë", "ç", "Ë", "Ç"):
            assert ch in combined


def test_kindle_book_all_five_exports_md_txt_rtf_pdf_epub(tmp_path: Path) -> None:
    """Verify MD, TXT, RTF, PDF, and EPUB all preserve structure, stitched flow, footnotes & ë/ç."""
    ir = clean_document(ingest_file(KINDLE_PDF, ocr_enabled=False))

    # --- Markdown (.md) ---
    out_md = tmp_path / "book.md"
    export_document(ir, "md", out_md, preserve_structure=True)
    md = normalize_text(out_md.read_text(encoding="utf-8"))
    assert "# KAPITULLI I: QYTETI DHE FJALA" in md
    assert "## 1.1 Rrënjët e Gjuhës së Shkruar" in md
    assert "### Shënim Metodologjik" in md
    assert "# KAPITULLI II: SHTYPSHKRONJA E RE" in md
    assert "## 2.1 Tipografia Moderne Shqipe" in md
    assert "[^1]: Arkivi Qendror Shtetëror, dosja 14, Tiranë — shënim për shkronjat ë dhe ç." in md
    assert "[^4]: Përfshin pajisjet Kindle dhe Apple Books me rrjedhë pa margjina fikse." in md
    assert "HISTORIA E SHKRIMIT" not in md
    assert "SHTËPIA BOTUESE" not in md

    # --- Plain Text (.txt) ---
    out_txt = tmp_path / "book.txt"
    export_document(ir, "txt", out_txt, preserve_structure=True)
    txt = normalize_text(out_txt.read_text(encoding="utf-8"))
    assert "[1]" in txt and "[4]" in txt
    assert "--- Shënime / Notes ---" in txt
    body_part, notes_part = txt.split("--- Shënime / Notes ---", 1)
    assert "Arkivi Qendror Shtetëror" not in body_part
    assert "Arkivi Qendror Shtetëror" in notes_part
    assert "trade routes in ancient Adriatic ports" in body_part
    assert "hartonin botime të qarta" in body_part
    for ch in ("ë", "ç", "Ë", "Ç"):
        assert ch in txt

    # --- RTF (.rtf) ---
    out_rtf = tmp_path / "book.rtf"
    export_document(ir, "rtf", out_rtf, preserve_structure=True)
    assert out_rtf.exists() and out_rtf.stat().st_size > 300
    rtf_plain = normalize_text(
        subprocess.run(
            ["/usr/bin/textutil", "-convert", "txt", "-stdout", str(out_rtf)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert "Shënime / Notes" in rtf_plain
    assert "Arkivi Qendror Shtetëror" in rtf_plain
    assert "hartonin botime të qarta" in rtf_plain
    for ch in ("ë", "ç", "Ë", "Ç"):
        assert ch in rtf_plain

    # --- PDF (.pdf) ---
    out_pdf = tmp_path / "book.pdf"
    export_document(ir, "pdf", out_pdf, preserve_structure=True)
    assert out_pdf.exists() and out_pdf.stat().st_size > 1000
    pdf_doc = pymupdf.open(str(out_pdf))
    pdf_text = normalize_text("\n".join(p.get_text("text") for p in pdf_doc))
    pdf_doc.close()
    assert "Shënime / Notes" in pdf_text
    assert "Arkivi Qendror Shtetëror" in pdf_text
    assert "hartonin botime të qarta" in pdf_text
    assert "HISTORIA E SHKRIMIT" not in pdf_text
    for ch in ("ë", "ç", "Ë", "Ç"):
        assert ch in pdf_text


def test_scanned_ocr_heading_postprocessor_and_block_parser() -> None:
    """Verify MLX OCR post-processor structures chapters & subheadings and drops edge page nums."""
    raw_ocr = (
        "12\n\n"
        "KAPITULLI III: SHTIGJET E VJETRA\n\n"
        "3.1 Lidhjet Kulturore\n\n"
        "3.1.1 Dorëshkrimet e Shkodrës\n\n"
        "Ky paragraf ruan çdo shkronjë ë, ç, Ë dhe Ç pa humbje.\n\n"
        "xiv"
    )
    structured = postprocess_ocr_book_text(raw_ocr)
    assert "# KAPITULLI III: SHTIGJET E VJETRA" in structured
    assert "## 3.1 Lidhjet Kulturore" in structured
    assert "### 3.1.1 Dorëshkrimet e Shkodrës" in structured
    assert not structured.startswith("12")
    assert not structured.endswith("xiv")

    blocks = _ocr_text_to_blocks(structured, page_num=1, page_width=595.0, page_height=842.0)
    levels = [(b.kind, b.level, b.text) for b in blocks]
    assert levels[0] == ("heading", 1, "KAPITULLI III: SHTIGJET E VJETRA")
    assert levels[1] == ("heading", 2, "3.1 Lidhjet Kulturore")
    assert levels[2] == ("heading", 3, "3.1.1 Dorëshkrimet e Shkodrës")
    assert levels[3][0] == "paragraph"
    assert "ë, ç, Ë dhe Ç" in levels[3][2]


def test_api_convert_kindle_book_epub_stats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify FastAPI /api/convert exposes new headings, footnotes, and cross-page stats."""
    monkeypatch.setenv("TEXTUAI_OUTPUT_DIR", str(tmp_path / "outputs"))
    from backend.api.main import app

    client = TestClient(app)
    with KINDLE_PDF.open("rb") as fh:
        res = client.post(
            "/api/convert",
            files={"file": ("kindle_book_test.pdf", fh, "application/pdf")},
            data={
                "output_format": "epub",
                "clean_book_text": "true",
                "ocr_mode": "off",
                "preserve_structure": "true",
            },
        )
    assert res.status_code == 200, res.text
    body = res.json()
    stats = body["stats"]
    assert stats["headings_detected"] == 5
    assert stats["footnotes_isolated"] == 4
    assert stats["cross_page_joins"] == 3
    assert stats["headers_removed"] == 4
    assert stats["page_numbers_removed"] == 4
    assert "[^1]:" in body["after_text"]
    assert Path(body["output_path"]).exists()
