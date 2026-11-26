"""Comprehensive test suite for TextuAI Format Pipeline (`backend/formats/`)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from backend.formats import (
    IMAGE_EXTENSIONS,
    SUPPORTED_INPUT_EXTENSIONS,
    SUPPORTED_OUTPUT_FORMATS,
    export_document,
    ingest_file,
)
from backend.formats.pdf_ingest import parse_pdf
from backend.ir import DocumentIR, DocumentMetadata, TextBlock, normalize_text

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ALBANIAN_CHARS = ("ë", "ç", "Ë", "Ç")


def _assert_albanian_preserved(text: str) -> None:
    normalized = normalize_text(text)
    for ch in ALBANIAN_CHARS:
        assert ch in normalized, f"Missing Albanian character {ch!r} in:\n{normalized[:400]}"


def test_public_exports_and_constants() -> None:
    expected_images = {".png", ".jpg", ".jpeg", ".heic", ".tiff", ".tif", ".webp"}
    expected_inputs = expected_images | {
        ".pdf",
        ".epub",
        ".mobi",
        ".azw3",
        ".rtf",
        ".txt",
        ".md",
        ".fdx",
    }
    assert IMAGE_EXTENSIONS == expected_images
    assert SUPPORTED_INPUT_EXTENSIONS == expected_inputs
    assert SUPPORTED_OUTPUT_FORMATS == ("txt", "md", "pdf", "epub", "rtf")


def test_ingest_book_bilingual_pdf() -> None:
    ir = ingest_file(FIXTURES / "book_bilingual.pdf")
    assert ir.metadata.source_format == "pdf"
    assert ir.metadata.source_filename == "book_bilingual.pdf"
    assert ir.metadata.page_count == 5
    assert ir.metadata.language == "bilingual"
    assert ir.clean_stats.ocr_pages == 0
    assert ir.clean_stats.ocr_embedded_images == 0
    assert ir.raw_markdown

    # Verify spatial metadata and heading classification
    headings = [b for b in ir.blocks if b.kind == "heading"]
    assert len(headings) >= 5
    assert all(b.level in (1, 2) for b in headings)
    assert any("PARATHËNIE" in h.text for h in headings)
    assert any("KAPITULLI II" in h.text for h in headings)

    for blk in ir.blocks:
        assert blk.page is not None
        assert blk.bbox is not None
        assert blk.page_width == pytest.approx(595.0, abs=1.0)
        assert blk.page_height == pytest.approx(842.0, abs=1.0)
        assert "\xa0" not in blk.text
        assert "\xad" not in blk.text

    full_md = ir.to_markdown()
    _assert_albanian_preserved(full_md)
    assert "arki-\ntekturën" in full_md
    assert "documen-\ntation" in full_md


def test_ingest_scanned_blurred_pdf_smart_routing() -> None:
    calls: list[bytes] = []

    def mock_ocr(png_bytes: bytes) -> str:
        calls.append(png_bytes)
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        if len(calls) == 1:
            return "Çështja e Gjuhës Shqipe\n\nËshtë koha për ë, ç, Ë dhe Ç."
        return "Shënim i Skanuar (Embedded Note)\nÇdo detaj lexohet me ë, ç, Ë, Ç."

    ir = parse_pdf(FIXTURES / "scanned_blurred.pdf", ocr_callback=mock_ocr, ocr_enabled=True)
    assert ir.metadata.page_count == 2
    assert len(calls) == 2
    assert ir.clean_stats.ocr_pages == 1
    assert ir.clean_stats.ocr_embedded_images == 1

    # Page 1: full scan OCR blocks
    p1_blocks = [b for b in ir.blocks if b.page == 1]
    assert p1_blocks
    assert all(b.is_ocr for b in p1_blocks)
    p1_text = "\n".join(b.text for b in p1_blocks)
    _assert_albanian_preserved(p1_text)

    # Page 2: hybrid digital text + embedded OCR block in vertical reading order
    p2_blocks = [b for b in ir.blocks if b.page == 2]
    digital_p2 = [b for b in p2_blocks if not b.is_ocr]
    ocr_p2 = [b for b in p2_blocks if b.is_ocr]
    assert digital_p2
    assert ocr_p2
    assert any("Faqe Hibride" in b.text for b in digital_p2)
    assert any("OCR-processed" in b.text for b in digital_p2)
    assert any("Shënim i Skanuar" in b.text for b in ocr_p2)

    # Embedded image sits at y0=190, below digital text at y=90..154, so OCR block comes after digital blocks
    last_digital_idx = max(i for i, b in enumerate(p2_blocks) if not b.is_ocr)
    first_ocr_idx = min(i for i, b in enumerate(p2_blocks) if b.is_ocr)
    assert first_ocr_idx > last_digital_idx


def test_ingest_scanned_pdf_ocr_disabled() -> None:
    called = False

    def fail_ocr(_: bytes) -> str:
        nonlocal called
        called = True
        return "should not run"

    ir = parse_pdf(FIXTURES / "scanned_blurred.pdf", ocr_callback=fail_ocr, ocr_enabled=False)
    assert not called
    assert ir.clean_stats.ocr_pages == 0
    assert ir.clean_stats.ocr_embedded_images == 0
    assert any("Faqe Hibride" in b.text for b in ir.blocks)


def test_ingest_epub() -> None:
    ir = ingest_file(FIXTURES / "sample.epub")
    assert ir.metadata.source_format == "epub"
    assert ir.metadata.source_filename == "sample.epub"
    assert ir.metadata.title == "Libri i Testit — Test Book"
    assert ir.metadata.author == "Autori i Testit"
    assert ir.raw_markdown

    headings = [b for b in ir.blocks if b.kind == "heading"]
    assert any(h.level == 1 and "Kapitulli i Parë" in h.text for h in headings)
    assert any(h.level == 2 and "Kapitulli i Dytë" in h.text for h in headings)

    md = ir.to_markdown()
    _assert_albanian_preserved(md)
    assert "Second chapter content" in md


def test_ingest_mobi() -> None:
    ir = ingest_file(FIXTURES / "sample.mobi")
    assert ir.metadata.source_format == "mobi"
    assert ir.metadata.source_filename == "sample.mobi"
    assert ir.raw_markdown

    headings = [b for b in ir.blocks if b.kind == "heading"]
    assert any("Libër MOBI" in h.text for h in headings)
    md = ir.to_markdown()
    _assert_albanian_preserved(md)
    assert "PalmDOC/MOBI" in md


def test_ingest_rtf() -> None:
    ir = ingest_file(FIXTURES / "sample.rtf")
    assert ir.metadata.source_format == "rtf"
    assert ir.metadata.source_filename == "sample.rtf"
    assert ir.raw_markdown

    md = ir.to_markdown()
    assert "Dokument Zyrtar — Official RTF" in md
    assert "Native macOS textutil" in md
    _assert_albanian_preserved(md)


def test_ingest_txt() -> None:
    ir = ingest_file(FIXTURES / "sample.txt")
    assert ir.metadata.source_format == "txt"
    assert ir.metadata.source_filename == "sample.txt"
    assert len(ir.blocks) == 2
    assert all(b.kind == "paragraph" for b in ir.blocks)
    _assert_albanian_preserved(ir.to_plain_text())


def test_ingest_md_fixture_and_extended_blocks(tmp_path: Path) -> None:
    ir = ingest_file(FIXTURES / "sample.md")
    assert ir.metadata.source_format == "md"
    assert ir.metadata.source_filename == "sample.md"
    assert any(b.kind == "heading" and b.level == 1 for b in ir.blocks)
    assert any(b.kind == "heading" and b.level == 2 for b in ir.blocks)
    assert sum(1 for b in ir.blocks if b.kind == "list_item") == 3
    _assert_albanian_preserved(ir.to_markdown())

    rich_md = tmp_path / "rich.md"
    rich_md.write_text(
        "# Titulli me Ë dhe Ç\n\n"
        "> Një citim me ë dhe ç.\n\n"
        "---\n\n"
        "```python\nprint('ëçËÇ')\n```\n\n"
        "* Pika e parë\n"
        "- Pika e dytë\n",
        encoding="utf-8",
    )
    rich_ir = ingest_file(rich_md)
    kinds = [b.kind for b in rich_ir.blocks]
    assert "heading" in kinds
    assert "blockquote" in kinds
    assert "hr" in kinds
    assert "code" in kinds
    assert kinds.count("list_item") == 2
    _assert_albanian_preserved(rich_ir.to_markdown())


def test_ingest_fdx_screenplay() -> None:
    ir = ingest_file(FIXTURES / "sample.fdx")
    assert ir.metadata.source_format == "fdx"
    assert ir.metadata.source_filename == "sample.fdx"
    assert ir.metadata.is_screenplay is True
    assert ir.metadata.title == "KAFENEJA E MËNGJESIT"
    assert ir.metadata.author == "Florent Test"
    assert ir.raw_markdown

    kinds = {b.kind for b in ir.blocks}
    expected_kinds = {
        "scene_heading",
        "action",
        "character",
        "parenthetical",
        "dialogue",
        "transition",
    }
    assert expected_kinds.issubset(kinds)
    _assert_albanian_preserved(ir.to_markdown())


@pytest.mark.parametrize(
    "filename",
    [
        "scan_sample.png",
        "scan_sample.heic",
        "scan_sample.webp",
        "scan_sample.jpg",
        "scan_sample.tiff",
    ],
)
def test_ingest_images(filename: str) -> None:
    received: list[bytes] = []

    def mock_ocr(png_bytes: bytes) -> str:
        received.append(png_bytes)
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        return "Çështja e Gjuhës Shqipe\n\nËshtë ruajtur çdo ë, ç, Ë dhe Ç."

    ir = ingest_file(FIXTURES / filename, ocr_callback=mock_ocr, ocr_enabled=True)
    assert len(received) == 1
    assert ir.clean_stats.ocr_pages == 1
    assert ir.metadata.source_filename == filename
    assert ir.blocks
    assert all(b.is_ocr for b in ir.blocks)
    _assert_albanian_preserved(ir.to_plain_text())


def _build_bilingual_ir() -> DocumentIR:
    ir = DocumentIR(
        metadata=DocumentMetadata(
            title="Çështja e Gjuhës — Bilingual Monograph",
            author="Autori Shqiptar",
            source_format="md",
            source_filename="bilingual.md",
        ),
        blocks=[
            TextBlock(kind="heading", level=1, text="Çështja e Gjuhës — Chapter One"),
            TextBlock(
                kind="paragraph",
                text=(
                    "Është e rëndësishme që çdo shkronjë (ë, ç, Ë, Ç) të ruhet me "
                    "besnikëri të plotë edhe në eksportet moderne OCR-ready."
                ),
            ),
            TextBlock(kind="heading", level=2, text="Pika Kryesore — Key Points"),
            TextBlock(kind="list_item", text="Ruajtja e ë, ç, Ë dhe Ç në çdo format."),
            TextBlock(kind="list_item", text="Clean bilingual typography in English & Albanian."),
            TextBlock(kind="blockquote", text="Çdo fjalë e qartë mbetet e gjallë ndër breza."),
            TextBlock(kind="code", text='normalize_text("ëçËÇ-test")'),
            TextBlock(kind="hr", text=""),
            TextBlock(
                kind="paragraph",
                text="Final English & Albanian closing paragraph: Ëndërr, Çelës, përpunim, çështje.",
            ),
        ],
    )
    ir.refresh_language()
    ir.snapshot_raw()
    return ir


def test_export_all_five_formats_roundtrip(tmp_path: Path) -> None:
    ir = _build_bilingual_ir()

    # 1. TXT
    txt_out = export_document(ir, "txt", tmp_path / "out.txt")
    assert txt_out.exists()
    txt_content = txt_out.read_text(encoding="utf-8")
    _assert_albanian_preserved(txt_content)
    assert "OCR-ready" in txt_content

    # 2. MD
    md_out = export_document(ir, "md", tmp_path / "out.md")
    assert md_out.exists()
    md_content = md_out.read_text(encoding="utf-8")
    _assert_albanian_preserved(md_content)
    assert "# Çështja e Gjuhës — Chapter One" in md_content
    assert "## Pika Kryesore — Key Points" in md_content
    assert "> Çdo fjalë e qartë" in md_content
    assert "```" in md_content

    # 3. PDF — verify direct PyMuPDF extraction preserves ë, ç, Ë, Ç identically!
    pdf_out = export_document(ir, "pdf", tmp_path / "out.pdf")
    assert pdf_out.exists() and pdf_out.stat().st_size > 1000
    doc = pymupdf.open(str(pdf_out))
    try:
        assert len(doc) >= 1
        extracted_pdf_text = "\n".join(page.get_text() for page in doc)
    finally:
        doc.close()
    _assert_albanian_preserved(extracted_pdf_text)
    assert "OCR-ready" in extracted_pdf_text
    assert "Ëndërr" in extracted_pdf_text
    assert "Çelës" in extracted_pdf_text
    assert "përpunim" in extracted_pdf_text
    assert "çështje" in extracted_pdf_text

    # 4. EPUB — verify round-trip re-ingestion preserves metadata & Albanian text
    epub_out = export_document(ir, "epub", tmp_path / "out.epub")
    assert epub_out.exists() and epub_out.stat().st_size > 1000
    epub_ir = ingest_file(epub_out)
    assert epub_ir.metadata.title == ir.metadata.title
    assert epub_ir.metadata.author == ir.metadata.author
    epub_text = epub_ir.to_markdown()
    _assert_albanian_preserved(epub_text)
    assert "Ëndërr" in epub_text
    assert "Çelës" in epub_text

    # 5. RTF — verify round-trip re-ingestion via /usr/bin/textutil preserves Albanian text
    rtf_out = export_document(ir, "rtf", tmp_path / "out.rtf")
    assert rtf_out.exists() and rtf_out.stat().st_size > 200
    rtf_ir = ingest_file(rtf_out)
    rtf_text = rtf_ir.to_markdown()
    _assert_albanian_preserved(rtf_text)
    assert "Ëndërr" in rtf_text
    assert "Çelës" in rtf_text


def test_export_screenplay_all_formats(tmp_path: Path) -> None:
    fdx_ir = ingest_file(FIXTURES / "sample.fdx")
    for fmt in SUPPORTED_OUTPUT_FORMATS:
        out = export_document(fdx_ir, fmt, tmp_path / f"script.{fmt}")
        assert out.exists() and out.stat().st_size > 0

    doc = pymupdf.open(str(tmp_path / "script.pdf"))
    try:
        pdf_text = "\n".join(page.get_text() for page in doc)
    finally:
        doc.close()
    _assert_albanian_preserved(pdf_text)
    assert "KAFENEJA E VJETËR" in pdf_text
    assert "ARBENI" in pdf_text
    assert "CUT TO:" in pdf_text


def test_unsupported_format_errors(tmp_path: Path) -> None:
    bad_file = tmp_path / "archive.zip"
    bad_file.write_bytes(b"PK\x03\x04")
    with pytest.raises(ValueError):
        ingest_file(bad_file)

    with pytest.raises(FileNotFoundError):
        ingest_file(tmp_path / "does_not_exist.txt")

    ir = _build_bilingual_ir()
    with pytest.raises(ValueError):
        export_document(ir, "docx", tmp_path / "out.docx")


def test_export_empty_and_unstructured_and_latin1_txt(tmp_path: Path) -> None:
    empty_ir = DocumentIR(metadata=DocumentMetadata(source_filename="empty.txt"))
    for fmt in SUPPORTED_OUTPUT_FORMATS:
        out = export_document(empty_ir, fmt, tmp_path / f"empty.{fmt}", preserve_structure=False)
        assert out.exists()

    ir = _build_bilingual_ir()
    for fmt in SUPPORTED_OUTPUT_FORMATS:
        out = export_document(ir, fmt, tmp_path / f"flat.{fmt}", preserve_structure=False)
        assert out.exists() and out.stat().st_size > 0
    assert "# " not in (tmp_path / "flat.md").read_text(encoding="utf-8")

    # Non-UTF-8 text file exercises charset_normalizer fallback
    latin1_file = tmp_path / "latin1.txt"
    latin1_file.write_bytes("Çështja e gjuhës shqipe.\n\nParagrafi i dytë.".encode("cp1252"))
    latin1_ir = ingest_file(latin1_file)
    assert len(latin1_ir.blocks) == 2
    assert "Çështja" in latin1_ir.to_plain_text()

