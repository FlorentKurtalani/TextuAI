"""Comprehensive tests for TextuAI Pass 1 (spatial) and Pass 2 (polish) cleaners."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pymupdf
import pytest

from backend.cleaner import clean_document, clean_document_spatial, polish_document
from backend.cleaner.polish import (
    apply_with_diacritic_guard,
    count_albanian_diacritics,
)
from backend.ir import DocumentIR, DocumentMetadata, TextBlock, normalize_text

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
BOOK_PDF = FIXTURES_DIR / "book_bilingual.pdf"
SAMPLE_FDX = FIXTURES_DIR / "sample.fdx"


def _load_pdf_to_ir(pdf_path: Path) -> DocumentIR:
    """Self-contained PyMuPDF loader for testing spatial cleaner without backend.formats."""
    doc = pymupdf.open(pdf_path)
    blocks: list[TextBlock] = []
    for page_idx, page in enumerate(doc, start=1):
        pw = float(page.rect.width)
        ph = float(page.rect.height)
        page_dict = page.get_text("dict")
        for b in page_dict["blocks"]:
            if b["type"] != 0:
                continue
            x0, y0, x1, y1 = b["bbox"]
            lines: list[str] = []
            max_size = 0.0
            any_bold = False
            for line in b["lines"]:
                line_text = "".join(span["text"] for span in line["spans"])
                lines.append(line_text)
                for span in line["spans"]:
                    max_size = max(max_size, float(span["size"]))
                    if span["flags"] & 16:
                        any_bold = True
            text = normalize_text("\n".join(lines).replace("\u00a0", " ")).strip()
            if not text:
                continue
            kind = "heading" if (max_size >= 13.5 and any_bold) else "paragraph"
            blocks.append(
                TextBlock(
                    kind=kind,
                    text=text,
                    level=2 if kind == "heading" else 0,
                    page=page_idx,
                    bbox=(x0, y0, x1, y1),
                    page_width=pw,
                    page_height=ph,
                    font_size=max_size,
                    is_bold=any_bold,
                )
            )
    page_count = len(doc)
    doc.close()
    return DocumentIR(
        metadata=DocumentMetadata(
            source_format="pdf",
            source_filename=pdf_path.name,
            page_count=page_count,
        ),
        blocks=blocks,
    )


def _load_fdx_to_ir(fdx_path: Path) -> DocumentIR:
    """Self-contained Final Draft XML loader for testing screenplay preservation."""
    type_map = {
        "Scene Heading": "scene_heading",
        "Action": "action",
        "Character": "character",
        "Parenthetical": "parenthetical",
        "Dialogue": "dialogue",
        "Transition": "transition",
    }
    tree = ET.parse(fdx_path)
    root = tree.getroot()
    blocks: list[TextBlock] = []
    content = root.find("Content")
    assert content is not None
    for para in content.findall("Paragraph"):
        ptype = para.attrib.get("Type", "Action")
        kind = type_map.get(ptype, "action")
        text = "".join(t.text or "" for t in para.findall("Text")).strip()
        if text:
            blocks.append(TextBlock(kind=kind, text=text))
    return DocumentIR(
        metadata=DocumentMetadata(
            source_format="fdx",
            source_filename=fdx_path.name,
            is_screenplay=True,
        ),
        blocks=blocks,
    )


def test_book_bilingual_pdf_spatial_cleaning() -> None:
    """Verify exact header/footer/page-number removal, hyphen joining, and Albanian diacritics."""
    ir = _load_pdf_to_ir(BOOK_PDF)

    # Count Albanian diacritics in body blocks (excluding the repeating footer 'TIRANË').
    body_before = "\n".join(
        b.text
        for b in ir.blocks
        if "BOTIM AKADEMIK" not in b.text and "KRONIKA E GURIT" not in b.text
    )
    expected_diacritics = count_albanian_diacritics(body_before)

    cleaned = clean_document_spatial(ir)
    stats = cleaned.clean_stats

    assert stats.headers_removed == 5
    assert stats.footers_removed == 5
    assert stats.page_numbers_removed == 5
    assert stats.hyphens_joined >= 8
    assert stats.hyphens_joined == 9
    assert stats.paragraphs_repaired > 0

    after_md = cleaned.to_markdown(preserve_structure=True)

    # Before/After diff invariant: raw_markdown retains original headers, footers, page numbers.
    assert "KRONIKA E GURIT — CHRONICLE IN STONE" in cleaned.raw_markdown
    assert "BOTIM AKADEMIK • TIRANË" in cleaned.raw_markdown
    for pnum in ("ii", "iii", "1", "2", "3"):
        assert f"\n\n{pnum}\n\n" in f"\n\n{cleaned.raw_markdown}\n\n"

    # Cleaned markdown must not contain repeating headers, footers, or standalone page numbers.
    assert "KRONIKA E GURIT — CHRONICLE IN STONE" not in after_md
    assert "BOTIM AKADEMIK • TIRANË" not in after_md
    after_lines = [line.strip() for line in after_md.splitlines() if line.strip()]
    for pnum in ("ii", "iii", "1", "2", "3"):
        assert pnum not in after_lines

    # All 9 hyphenated Albanian & English words must be cleanly rejoined.
    expected_words = [
        "arkitekturën",
        "documentation",
        "përpunimit",
        "distracting",
        "ndriçonin",
        "manuscripts",
        "Përndryshe",
        "diacritics",
        "transcription",
    ]
    for word in expected_words:
        assert word in after_md, f"Expected de-hyphenated word {word!r} in cleaned output"

    # Headings must be preserved.
    assert "## PARATHËNIE — PREFACE" in after_md
    assert "## SHËNIM I AUTORIT — AUTHOR NOTE" in after_md
    assert "## KAPITULLI I: QYTETI I GURTË" in after_md
    assert "## KAPITULLI II: KTHIMI NË SHTËPI" in after_md

    # Every Albanian diacritic (ë, ç, Ë, Ç) from body prose must be preserved verbatim.
    after_diacritics = count_albanian_diacritics(after_md)
    assert after_diacritics == expected_diacritics
    assert all(c > 0 for c in after_diacritics)


def test_combined_header_with_page_number_and_various_page_formats() -> None:
    """Combined header+page numbers normalize via digit stripping; Roman/Arabic/labeled numbers strip."""
    blocks = [
        # Page 1
        TextBlock(kind="paragraph", text="KRONIKA E GURIT    47", page=1, bbox=(72, 30, 500, 42), page_height=842),
        TextBlock(kind="paragraph", text="Paragrafi i parë në gjuhën shqipe me ë dhe ç.", page=1, bbox=(72, 150, 500, 170), page_height=842),
        TextBlock(kind="paragraph", text="— 47 —", page=1, bbox=(280, 800, 320, 812), page_height=842),
        # Page 2
        TextBlock(kind="paragraph", text="KRONIKA E GURIT    48", page=2, bbox=(72, 30, 500, 42), page_height=842),
        TextBlock(kind="paragraph", text="Paragrafi i dytë me Ç dhe Ë të ruajtura.", page=2, bbox=(72, 150, 500, 170), page_height=842),
        TextBlock(kind="paragraph", text="Faqe 48", page=2, bbox=(270, 800, 330, 812), page_height=842),
        # Page 3
        TextBlock(kind="paragraph", text="KRONIKA E GURIT    49", page=3, bbox=(72, 30, 500, 42), page_height=842),
        TextBlock(kind="paragraph", text="Third page body prose.", page=3, bbox=(72, 150, 500, 170), page_height=842),
        TextBlock(kind="paragraph", text="Page 49", page=3, bbox=(270, 800, 330, 812), page_height=842),
        # Page 4
        TextBlock(kind="paragraph", text="KRONIKA E GURIT    50", page=4, bbox=(72, 30, 500, 42), page_height=842),
        TextBlock(kind="paragraph", text="Fourth page body prose.", page=4, bbox=(72, 150, 500, 170), page_height=842),
        TextBlock(kind="paragraph", text="p. 50", page=4, bbox=(270, 800, 330, 812), page_height=842),
        # Page 5
        TextBlock(kind="paragraph", text="KRONIKA E GURIT    51", page=5, bbox=(72, 30, 500, 42), page_height=842),
        TextBlock(kind="paragraph", text="Fifth page body prose.", page=5, bbox=(72, 150, 500, 170), page_height=842),
        TextBlock(kind="paragraph", text="- xii -", page=5, bbox=(270, 800, 330, 812), page_height=842),
    ]
    ir = DocumentIR(blocks=blocks)
    clean_document_spatial(ir)

    assert ir.clean_stats.headers_removed == 5
    assert ir.clean_stats.page_numbers_removed == 5
    assert len(ir.blocks) == 5
    out = ir.to_markdown()
    assert "KRONIKA E GURIT" not in out
    assert "Faqe 48" not in out
    assert "Page 49" not in out
    assert "p. 50" not in out
    assert "xii" not in out
    assert "ë dhe ç" in out
    assert "Ç dhe Ë" in out


def test_intra_block_hyphenation_and_compound_preservation() -> None:
    """Intra-block hyphen splits join cleanly while preserving proper compounds and inline prefixes."""
    blocks = [
        TextBlock(
            kind="paragraph",
            text=(
                "Studimi për arki-\ntekturën dhe marrëdhëniet Shqipëri-\nKosovë "
                "përfshin e-mail, self-contained, anti-hero dhe pre-existing "
                "pa prishur trans-\ncription."
            ),
        ),
        TextBlock(
            kind="code",
            text="def foo():\n    x = arki-\n    tekturen\n    return x",
        ),
        TextBlock(
            kind="list_item",
            text="Pika e parë me ë dhe ç",
        ),
    ]
    ir = DocumentIR(blocks=blocks)
    clean_document_spatial(ir)

    para_text = ir.blocks[0].text
    assert "arkitekturën" in para_text
    assert "transcription" in para_text
    assert "Shqipëri-Kosovë" in para_text
    assert "e-mail" in para_text
    assert "self-contained" in para_text
    assert "anti-hero" in para_text
    assert "pre-existing" in para_text
    assert ir.clean_stats.hyphens_joined == 2

    # Code and list blocks must remain untouched.
    assert ir.blocks[1].text == "def foo():\n    x = arki-\n    tekturen\n    return x"
    assert ir.blocks[2].text == "Pika e parë me ë dhe ç"


def test_screenplay_structure_preserved_through_spatial_and_polish() -> None:
    """Screenplay blocks from sample.fdx must never be merged or mangled."""
    ir = _load_fdx_to_ir(SAMPLE_FDX)
    original_kinds = [b.kind for b in ir.blocks]
    original_texts = [b.text for b in ir.blocks]
    original_diacritics = count_albanian_diacritics("\n".join(original_texts))

    clean_document(ir, enable_polish=True)

    assert [b.kind for b in ir.blocks] == original_kinds
    assert [b.text for b in ir.blocks] == original_texts
    assert count_albanian_diacritics("\n".join(b.text for b in ir.blocks)) == original_diacritics
    assert ir.clean_stats.mlx_polished is True


def test_polish_document_deterministic_and_mlx_diacritic_invariant() -> None:
    """Pass 2 cleans OCR punctuation/spacing/soft-hyphens and enforces Albanian diacritic safety."""
    blocks = [
        TextBlock(
            kind="paragraph",
            text="Ky   është  një\u00ad tekst\u200b me  ë , ç , Ë  dhe  Ç .  Shiko ( detajet ) -- dhe ﬁgurat .",
            is_ocr=True,
            page=1,
        ),
        TextBlock(
            kind="paragraph",
            text="vazhdon fjalinë e shkëputur me   “ citim ”  dhe « shqip » !",
            is_ocr=True,
            page=1,
        ),
        TextBlock(
            kind="code",
            text="spaced   code  ,  untouched .",
        ),
    ]

    # Deterministic mode (use_mlx=False)
    ir_det = DocumentIR(blocks=[TextBlock(**vars(b)) for b in blocks])
    polish_document(ir_det, use_mlx=False)
    assert ir_det.clean_stats.mlx_polished is False
    p0 = ir_det.blocks[0].text
    assert "\u00ad" not in p0
    assert "\u200b" not in p0
    assert "  " not in p0
    assert "ë, ç, Ë dhe Ç." in p0
    assert "(detajet) — dhe figurat." in p0
    assert ir_det.blocks[2].text == "spaced   code  ,  untouched ."

    # Enhanced polish mode (use_mlx=True)
    ir_mlx = DocumentIR(blocks=[TextBlock(**vars(b)) for b in blocks])
    before_counts = count_albanian_diacritics("\n".join(b.text for b in ir_mlx.blocks))
    polish_document(ir_mlx, use_mlx=True)
    assert ir_mlx.clean_stats.mlx_polished is True
    assert "“citim”" in ir_mlx.to_markdown()
    assert "«shqip»!" in ir_mlx.to_markdown()
    after_counts = count_albanian_diacritics("\n".join(b.text for b in ir_mlx.blocks))
    assert after_counts == before_counts

    # Diacritic guard must roll back any transform that strips Albanian ë/ç/Ë/Ç.
    sample = "Është çështje e rëndësishme: Çdo fjalë me ë dhe ç."
    corrupted_result = apply_with_diacritic_guard(
        sample,
        lambda s: s.replace("ë", "e").replace("ç", "c"),
    )
    assert corrupted_result == sample


@pytest.mark.parametrize("enable_polish", [False, True])
def test_clean_document_convenience_wrapper(enable_polish: bool) -> None:
    """clean_document runs Pass 1 + Pass 2 end-to-end with proper mlx_polished flag."""
    ir = _load_pdf_to_ir(BOOK_PDF)
    clean_document(ir, enable_polish=enable_polish)
    assert ir.clean_stats.headers_removed == 5
    assert ir.clean_stats.footers_removed == 5
    assert ir.clean_stats.page_numbers_removed == 5
    assert ir.clean_stats.hyphens_joined == 9
    assert ir.clean_stats.mlx_polished is enable_polish


def test_cross_page_hyphen_and_sentence_continuation_after_margin_removal() -> None:
    """Sentences & hyphenated words split across a page break stitch cleanly once margins are stripped."""
    blocks = [
        TextBlock(kind="paragraph", text="TITULLI\u00a0I\u00a0LIBRIT", page=1, bbox=(72, 32, 300, 44), page_height=842),
        TextBlock(kind="paragraph", text="Fjalia e parë fillon këtu dhe vazhdon me përpun\u00ad", page=1, bbox=(72, 700, 480, 714), page_height=842),
        TextBlock(kind="paragraph", text="1", page=1, bbox=(290, 804, 302, 816), page_height=842),
        TextBlock(kind="paragraph", text="TITULLI\u00a0I\u00a0LIBRIT", page=2, bbox=(72, 32, 300, 44), page_height=842),
        TextBlock(kind="paragraph", text="imin e tekstit në faqen tjetër", page=2, bbox=(72, 120, 480, 134), page_height=842),
        TextBlock(kind="paragraph", text="pa humbur asnjë shkronjë ë apo ç.", page=2, bbox=(72, 140, 480, 154), page_height=842),
        TextBlock(kind="paragraph", text="2", page=2, bbox=(290, 804, 302, 816), page_height=842),
    ]
    ir = DocumentIR(blocks=blocks)
    clean_document_spatial(ir)

    assert ir.clean_stats.headers_removed == 2
    assert ir.clean_stats.page_numbers_removed == 2
    assert ir.clean_stats.hyphens_joined == 1
    assert len(ir.blocks) == 1
    assert ir.blocks[0].text == (
        "Fjalia e parë fillon këtu dhe vazhdon me përpunimin e tekstit në faqen tjetër "
        "pa humbur asnjë shkronjë ë apo ç."
    )


def test_single_page_pdf_strips_page_number_but_keeps_top_title() -> None:
    """Single-page documents must not mistake a top title for a repeating running header."""
    blocks = [
        TextBlock(kind="heading", text="TITULLI KRYESOR ME Ë DHE Ç", level=1, page=1, bbox=(72, 40, 400, 60), page_height=842),
        TextBlock(kind="paragraph", text="Teksti kryesor i dokumentit njëfaqësh.", page=1, bbox=(72, 140, 480, 160), page_height=842),
        TextBlock(kind="paragraph", text="1", page=1, bbox=(290, 808, 300, 820), page_height=842),
    ]
    ir = DocumentIR(blocks=blocks)
    clean_document_spatial(ir)

    assert ir.clean_stats.headers_removed == 0
    assert ir.clean_stats.page_numbers_removed == 1
    assert len(ir.blocks) == 2
    assert ir.blocks[0].text == "TITULLI KRYESOR ME Ë DHE Ç"

