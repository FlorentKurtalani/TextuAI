"""Comprehensive v1.2.0 regression tests for TextuAI Editorial Typography, KDP EPUB3,
Metadata Editor, Page Range Trimmer, OCR Proofreader, and Persistent Quick Guide Prefs.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.cleaner import (
    clean_document,
    normalize_albanian_diacritics,
    proofread_ocr_document,
)
from backend.formats import export_document, ingest_file, parse_page_range, validate_epub
from backend.ir import DocumentIR, DocumentMetadata, TextBlock, normalize_text
from backend.prefs import load_prefs, update_prefs


def _build_exact_screenshot_ir() -> DocumentIR:
    """Build an OCR'd Albanian philosophy book page matching the exact user screenshot artifacts."""
    raw_page_1 = (
        "KREU I\n\n"
        "Filozofia e lashtè e Lin–\ndjes së mesme dhe ban–\nnorë të Jonisë ( i cili jetonte në\n"
        "Efes ) trajtoi ndryshimin e përhershëm¹) . Në at–\nherë mendimi i Herakli–\ntit u përhap\n"
        "shumë , duke frymëzuar « fjala e mençur » në vitet 1990–1999.\n"
        "Në at–\nherë mendimi i Herakli–\ntit u përhap shumë , duke frymëzuar « fjala e mençur » në vitet 1990–1999.\n"
        "— Mirëdita, tha mësuesi në café duke lexuar résumé me shqiptimin [eː] dhe /eː/.\n"
        "Një tjetër grup ban\n-orë studioi tekstin e vjetër²) .\n"
        "_____\n"
        "¹) Shih frag–\nmentin e parë tè Herakli–\ntit në arkiv.\n"
        "²) Krahaso botimin e dytë , faqe 42."
    )
    blocks = [
        TextBlock(kind="paragraph", text="KREU I", page=1, is_ocr=True),
        TextBlock(kind="paragraph", text=raw_page_1.split("KREU I\n\n", 1)[1], page=1, is_ocr=True),
    ]
    return DocumentIR(
        metadata=DocumentMetadata(
            title="",
            author="",
            language="sq",
            source_format="pdf",
            source_filename="filozofia_lashte_scan.pdf",
            page_count=1,
        ),
        blocks=blocks,
    )


def test_exact_screenshot_albanian_dehyphenation_footnotes_dedup_and_diacritics(tmp_path: Path) -> None:
    """Verify every exact user screenshot pattern end-to-end into a Kindle-Ready EPUB3."""
    ir = _build_exact_screenshot_ir()
    cleaned = clean_document(ir, enable_polish=True, albanian_fix=True, ocr_proofread=False)

    # 1. Editorial heading promotion for KREU I
    headings = [(b.level, b.text) for b in cleaned.blocks if b.kind == "heading"]
    assert (1, "KREU I") in headings

    body_text = "\n\n".join(b.text for b in cleaned.blocks if b.kind == "paragraph")
    md_text = cleaned.to_markdown(preserve_structure=True)

    # 2. Universal right/left/doubled-consonant de-hyphenation
    assert "Lindjes" in body_text
    assert "banorë" in body_text
    assert "atëherë" in body_text
    assert "Heraklitit" in body_text
    assert "ban–\nnorë" not in body_text
    assert "ban–norë" not in body_text
    assert "Lin–\ndjes" not in body_text
    assert "at–\nherë" not in body_text
    assert "Herakli–\ntit" not in body_text
    assert "ban\n-orë" not in body_text

    # 3. Dialogue & numeric range preserved
    assert "— Mirëdita" in body_text
    assert "1990–1999" in body_text

    # 4. Punctuation spacing fixed
    assert "(i cili" in body_text
    assert "( i cili" not in body_text
    assert "«fjala e mençur»" in body_text
    assert "« fjala" not in body_text
    assert "shumë," in body_text
    assert "shumë ," not in body_text

    # 5. Albanian diacritic normalization (è/é/ê/ẽ -> ë) while protecting IPA & foreign loanwords
    assert "lashtë" in body_text
    assert "lashtè" not in body_text
    assert "café" in body_text
    assert "résumé" in body_text
    assert "[eː]" in body_text
    assert "/eː/" in body_text
    assert cleaned.clean_stats.diacritics_fixed >= 2

    # 6. Consecutive duplicate OCR line removed
    assert body_text.count("frymëzuar «fjala e mençur»") == 1
    assert cleaned.clean_stats.duplicate_lines_removed >= 1

    # 7. Footnotes ¹) and ²) extracted out of body and linked to [^1] and [^2]
    assert len(cleaned.footnotes) == 2
    assert cleaned.clean_stats.footnotes_isolated == 2
    assert "[^1]" in body_text
    assert "[^2]" in body_text
    assert "¹)" not in body_text
    assert "²)" not in body_text
    assert "fragmentin e parë të Heraklitit në arkiv." in cleaned.footnotes[0].text
    assert "Krahaso botimin e dytë, faqe 42." in cleaned.footnotes[1].text
    assert "fragmentin e parë" not in body_text
    assert "Krahaso botimin e dytë" not in body_text
    assert "[^1]: Shih fragmentin e parë të Heraklitit në arkiv." in md_text
    assert "[^2]: Krahaso botimin e dytë, faqe 42." in md_text

    # 8. Export KDP-compliant EPUB3 & pass built-in Kindle-Ready validator
    cleaned.metadata.title = "Historia e Filozofisë së Lashtë"
    cleaned.metadata.author = "Eqrem Çabej"
    cleaned.metadata.publisher = "Shtëpia Botuese Onufri"
    cleaned.metadata.year = "2024"
    out_epub = tmp_path / "screenshot_verified.epub"
    export_document(cleaned, "epub", out_epub, preserve_structure=True)

    report = validate_epub(out_epub)
    assert report["valid"] is True, report
    assert report["kindle_ready"] is True, report
    assert all(report["checks"].values()), report["checks"]
    assert report["noteref_count"] == 2
    assert report["footnote_count"] == 2
    assert report["errors"] == []

    with zipfile.ZipFile(out_epub, "r") as zf:
        ch1 = zf.read("EPUB/chap_01.xhtml").decode("utf-8")
        css = zf.read("EPUB/style/main.css").decode("utf-8")
        opf = zf.read("EPUB/content.opf").decode("utf-8")

        # Bi-directional KDP footnote anchors
        assert '<sup><a id="ref-c1-n1" href="#fn-c1-n1" epub:type="noteref" role="doc-noteref"' in ch1
        assert '<sup><a id="ref-c1-n2" href="#fn-c1-n2" epub:type="noteref" role="doc-noteref"' in ch1
        assert '<aside id="fn-c1-n1" epub:type="footnote" role="doc-footnote"' in ch1
        assert '<aside id="fn-c1-n2" epub:type="footnote" role="doc-footnote"' in ch1
        assert '<a href="#ref-c1-n1" class="fn-back" aria-label="Back to text">↩</a>' in ch1
        assert '<a href="#ref-c1-n2" class="fn-back" aria-label="Back to text">↩</a>' in ch1

        # KDP CSS compliance: zero forced body font-size/line-height/font-family/color, zero horizontal body margins
        body_blocks = re.findall(r"(?:^|\n)\s*(?:html\s*,\s*)?body\s*\{([^}]*)\}", css)
        assert body_blocks
        for decl in body_blocks:
            assert "font-size" not in decl
            assert "line-height" not in decl
            assert "font-family" not in decl
            assert "color:" not in decl
        assert "margin-left: 0;" in css
        assert "margin-right: 0;" in css
        assert "text-indent: 1.25em;" in css
        assert "text-indent: 0;" in css
        assert "break-after: avoid;" in css

        # OPF file-as, publisher, year
        assert "Çabej, Eqrem" in opf
        assert "Shtëpia Botuese Onufri" in opf
        assert "2024" in opf


def test_albanian_diacritic_normalizer_protects_ipa_and_loanwords() -> None:
    """Verify è/é/ê/ẽ/ē/ė/ę -> ë while protecting IPA brackets and foreign loanwords."""
    sample = "Kètè èndèrr èshtê e vërtetẽ: café, résumé, cliché, naïve, attaché, dhe [eː] ose /é/."
    fixed, count = normalize_albanian_diacritics(sample)
    assert "Këtë ëndërr është e vërtetë:" in fixed
    assert "café" in fixed
    assert "résumé" in fixed
    assert "cliché" in fixed
    assert "naïve" in fixed
    assert "attaché" in fixed
    assert "[eː]" in fixed
    assert "/é/" in fixed
    assert count >= 6


def test_optional_ocr_proofreader_toggle() -> None:
    """OCR Proofread is off by default and fixes obvious confusions when explicitly enabled."""
    ir = DocumentIR(
        metadata=DocumentMetadata(language="sq", source_format="pdf"),
        blocks=[
            TextBlock(
                kind="paragraph",
                text="Në diatektikë, afëherë u pa një realifet i ri dhe i qartë.",
                page=1,
                is_ocr=True,
            )
        ],
    )
    # Off by default
    unchanged = proofread_ocr_document(ir, enabled=False)
    assert "diatektikë" in unchanged.blocks[0].text
    assert unchanged.clean_stats.ocr_proofread_fixes == 0

    # Enabled
    fixed = proofread_ocr_document(ir, enabled=True)
    txt = fixed.blocks[0].text
    assert "dialektikë" in txt
    assert "atëherë" in txt
    assert "realitet" in txt
    assert fixed.clean_stats.ocr_proofread_fixes >= 3


def test_page_range_trimmer_skips_cover_and_stamps(tmp_path: Path) -> None:
    """Page Range trimmer selects exact 1-based pages before OCR/extraction."""
    assert parse_page_range("2–4", 10) == [1, 2, 3]
    assert parse_page_range("1, 3-5, 10", 10) == [0, 2, 3, 4, 9]
    assert parse_page_range("8-", 10) == [7, 8, 9]
    assert parse_page_range("-3", 10) == [0, 1, 2]

    pdf_path = tmp_path / "five_pages.pdf"
    doc = pymupdf.open()
    for p in range(1, 6):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 120), f"MARKER_PAGE_{p}: Tekst shqip me ë dhe ç.", fontsize=14)
    doc.save(pdf_path)
    doc.close()

    ir = ingest_file(pdf_path, ocr_enabled=False, page_range="2–4")
    all_text = "\n".join(b.text for b in ir.blocks)
    assert ir.metadata.page_count == 3
    assert "MARKER_PAGE_1" not in all_text
    assert "MARKER_PAGE_2" in all_text
    assert "MARKER_PAGE_3" in all_text
    assert "MARKER_PAGE_4" in all_text
    assert "MARKER_PAGE_5" not in all_text


def test_metadata_strip_regenerate_edit_api_and_prefs_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /api/prefs persistence and /api/metadata/{extract,apply} + Kindle-Ready EPUB badge."""
    monkeypatch.setenv("TEXTUAI_OUTPUT_DIR", str(tmp_path / "outputs"))
    prefs_file = tmp_path / "prefs.json"
    monkeypatch.setenv("TEXTUAI_PREFS_PATH", str(prefs_file))

    from backend.api.main import app

    client = TestClient(app)

    # 1. Persistent Quick Guide "Don't show this again" in prefs.json
    r0 = client.get("/api/prefs")
    assert r0.status_code == 200
    assert r0.json()["quick_guide_dismissed"] is False

    r1 = client.post("/api/prefs", json={"quick_guide_dismissed": True})
    assert r1.status_code == 200
    assert r1.json()["quick_guide_dismissed"] is True
    assert prefs_file.exists()
    assert json.loads(prefs_file.read_text(encoding="utf-8"))["quick_guide_dismissed"] is True
    assert load_prefs()["quick_guide_dismissed"] is True

    # 2. Convert a bilingual book PDF to EPUB with Auto Cover & Kindle Rename
    pdf_path = tmp_path / "scan_099.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 100), "Kronikë në Gur", fontsize=22)
    p1.insert_text((72, 145), "nga Ismail Kadare", fontsize=14)
    p1.insert_text((72, 190), "Shtëpia Botuese Onufri, 1971", fontsize=11)
    p1.insert_text(
        (72, 260),
        "Qyteti i gurtë shtrihej mbi shpatin e malit me çati të pjerrëta dhe rrugë me kalldrëm.",
        fontsize=11,
    )
    doc.set_metadata({"title": "Microsoft Word - dirty_scan", "author": "Administrator"})
    doc.save(pdf_path)
    doc.close()

    with pdf_path.open("rb") as fh:
        conv = client.post(
            "/api/convert",
            files={"file": ("scan_099.pdf", fh, "application/pdf")},
            data={
                "output_format": "epub",
                "clean_book_text": "true",
                "ocr_mode": "off",
                "rename_mode": "kindle",
                "auto_cover": "always",
                "albanian_diacritic_fix": "true",
                "ocr_proofread": "false",
            },
        )
    assert conv.status_code == 200, conv.text
    data = conv.json()
    job_id = data["job_id"]
    assert data["epub_validation"]["valid"] is True
    assert data["epub_validation"]["kindle_ready"] is True

    # 3. Strip All metadata via /api/metadata/apply
    stripped = client.post("/api/metadata/apply", json={"job_id": job_id, "action": "strip"})
    assert stripped.status_code == 200, stripped.text
    s_data = stripped.json()
    assert s_data["metadata"]["author"] == ""
    assert s_data["metadata"]["publisher"] == ""
    assert s_data["epub_validation"]["kindle_ready"] is True

    # 4. AI Regenerate metadata via /api/metadata/apply
    regen = client.post("/api/metadata/apply", json={"job_id": job_id, "action": "regenerate"})
    assert regen.status_code == 200, regen.text
    r_data = regen.json()
    assert "Ismail Kadare" in r_data["metadata"]["author"]
    assert "Kronikë në Gur" in r_data["metadata"]["title"]
    assert r_data["metadata"]["author_sort"] == "Kadare, Ismail"

    # 5. Custom Edit + Apply metadata -> updates OPF, Kindle filename, cover & stays Kindle-Ready
    edited = client.post(
        "/api/metadata/apply",
        json={
            "job_id": job_id,
            "action": "apply",
            "metadata": {
                "title": "Kronikë në Gur",
                "subtitle": "Roman i Gjirokastrës",
                "author": "Ismail Kadare",
                "author_sort": "Kadare, Ismail",
                "language": "sq",
                "publisher": "Onufri",
                "year": "1971",
                "series": "Vepra Letrare",
                "description": "Botim klasik i letërsisë shqipe.",
            },
            "regenerate_cover": True,
        },
    )
    assert edited.status_code == 200, edited.text
    e_data = edited.json()
    assert e_data["output_filename"].startswith("Ismail Kadare - Kronikë në Gur")
    assert e_data["cover_preview_data_url"].startswith("data:image/png;base64,")
    assert e_data["epub_validation"]["valid"] is True
    assert e_data["epub_validation"]["kindle_ready"] is True

    out_epub = Path(e_data["output_path"])
    assert out_epub.exists()
    with zipfile.ZipFile(out_epub, "r") as zf:
        opf = zf.read("EPUB/content.opf").decode("utf-8")
        assert "Kadare, Ismail" in opf
        assert "Onufri" in opf
        assert "1971" in opf
        assert "Roman i Gjirokastrës" in opf
        assert "Vepra Letrare" in opf
