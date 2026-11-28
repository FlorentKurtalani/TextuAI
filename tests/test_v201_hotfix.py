"""Regression tests for TextuAI v2.0.1 real-world scanned-book hotfixes.

Covers:
1. Non-Latin logo/ornament OCR hallucination filter (`Dita 2000 SP गाडर Camc` -> zero Devanagari chars,
   plus CJK/Arabic/Hebrew/Thai/Cyrillic filtering in Latin-script books & suspicious-span flagging).
2. Front-matter cross-page stitch guard (title page + publisher blurb + colophon on pages 1-5 never
   merged into 1 paragraph, while normal chapter cross-page stitching remains intact).
3. Landscape 2-page book spread auto-splitting (`width > height * 1.15` splits into Left Page then
   Right Page before OCR) and strict top-to-bottom Apple Vision line sorting (`--json` and plain).
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from backend.cleaner import clean_document
from backend.cleaner.albanian import (
    clean_albanian_document,
    strip_stray_non_latin_artifacts,
)
from backend.cognitive.suspicious import build_protected_glossary, detect_suspicious_spans
from backend.formats.pdf_ingest import _is_landscape_spread, parse_pdf
from backend.ir import DocumentIR, DocumentMetadata, TextBlock
from backend.ocr.vision_ocr import is_vision_available, ocr_with_vision, ocr_with_vision_boxes


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Supplemental/Georgia.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def test_non_latin_logo_ornament_hallucination_stripped_and_flagged() -> None:
    """Fix 1: Stray Devanagari (`गाडर`), CJK, Arabic, Hebrew, Thai, Cyrillic stripped in Latin books."""
    cleaned, removed = strip_stray_non_latin_artifacts("Dita 2000 SP गाडर Camc")
    assert removed == 1
    assert cleaned == "Dita 2000 SP Camc"
    assert not re.search(r"[\u0900-\u097F]", cleaned)

    # Full IR pipeline test with Albanian book prose + publisher logo artifacts
    ir = DocumentIR(
        metadata=DocumentMetadata(language="sq", source_format="pdf"),
        blocks=[
            TextBlock(kind="paragraph", text="ETIKA E AUTENTICITETIT", page=1, is_ocr=True),
            TextBlock(
                kind="paragraph",
                text="Dita 2000 SP गाडर Camc — Botime filozofike shqiptare 中文 dhe العربية dhe привет.",
                page=2,
                is_ocr=True,
            ),
            TextBlock(kind="paragraph", text="गाडर", page=2, is_ocr=True),
            TextBlock(
                kind="paragraph",
                text="Charles Taylor analizon kulturën moderne dhe shqiptimin [eː] me kujdes.",
                page=3,
                is_ocr=True,
            ),
        ],
    )

    # Suspicious detector flags stray non-Latin ornament tokens & glossary never protects them
    susp = detect_suspicious_spans(ir)
    flagged_reasons = [item["reason"] for items in susp.values() for item in items]
    assert "stray_non_latin_ornament" in flagged_reasons
    glossary = build_protected_glossary(ir)
    assert "गाडर" not in glossary

    # Albanian cleaner strips all stray non-Latin scripts while preserving Albanian & IPA
    cleaned_ir = clean_albanian_document(ir, enabled=True)
    joined = "\n".join(b.text for b in cleaned_ir.blocks)
    assert "गाडर" not in joined
    assert "中文" not in joined
    assert "العربية" not in joined
    assert "привет" not in joined
    assert "Dita 2000 SP Camc" in joined
    assert "Charles Taylor analizon kulturën moderne dhe shqiptimin [eː] me kujdes." in joined
    # Pure-ornament block was dropped completely
    assert all(b.text.strip() for b in cleaned_ir.blocks)


def test_front_matter_cross_page_stitch_guard_preserves_separation() -> None:
    """Fix 2: Title page + publisher blurb + colophon on pages 1-5 never merge into one paragraph."""
    ir = DocumentIR(
        metadata=DocumentMetadata(language="sq", source_format="pdf"),
        blocks=[
            # Page 1: Title page (ALL-CAPS, sparse, no terminal period)
            TextBlock(kind="paragraph", text="CHARLES TAYLOR", page=1, is_ocr=True),
            TextBlock(kind="paragraph", text="ETIKA E AUTENTICITETIT", page=1, is_ocr=True),
            # Page 2: Colophon with publisher cues (no terminal periods)
            TextBlock(kind="paragraph", text="Botues: Shtëpia Botuese Dita 2000", page=2, is_ocr=True),
            TextBlock(kind="paragraph", text="Përkthyer nga anglishtja: Agron Tufa", page=2, is_ocr=True),
            TextBlock(kind="paragraph", text="Drejtues i kolanës: Kolana Filozofike", page=2, is_ocr=True),
            TextBlock(kind="paragraph", text="ISBN 99927-0-000-0 © 2004", page=2, is_ocr=True),
            # Page 3: Sparse publisher blurb
            TextBlock(
                kind="paragraph",
                text="Një analizë e thellë e kulturës bashkëkohore dhe identitetit njerëzor",
                page=3,
                is_ocr=True,
            ),
            # Page 6 -> Page 7: Real body prose chapter MUST STILL stitch across pages!
            TextBlock(
                kind="paragraph",
                text="Në kapitullin e parë autori shpjegon se kultura moderne ka nevojë për një dialog të hapur "
                "midis lirisë individuale dhe përgjegjësisë shoqërore në çdo shoqëri demokratike ku qytetarët",
                page=6,
                is_ocr=True,
            ),
            TextBlock(
                kind="paragraph",
                text="kërkojnë kuptim të vërtetë dhe autenticitet moral në jetën e përditshme.",
                page=7,
                is_ocr=True,
            ),
        ],
    )

    cleaned = clean_document(ir, enable_polish=False, albanian_fix=True, ocr_proofread=False)
    texts = [b.text for b in cleaned.blocks]

    # Title page blocks stayed separate from colophon and blurb
    assert any("CHARLES TAYLOR" in t and "Botues:" not in t for t in texts)
    assert any("ETIKA E AUTENTICITETIT" in t and "Botues:" not in t for t in texts)
    assert any("Botues: Shtëpia Botuese Dita 2000" in t and "Përkthyer" not in t for t in texts)
    assert any("Një analizë e thellë" in t and "ISBN" not in t for t in texts)
    assert len([t for t in texts if any(k in t for k in ("CHARLES TAYLOR", "ETIKA", "Botues:", "Përkthyer", "ISBN", "analizë"))]) >= 5

    # Body prose on Page 6 -> Page 7 DID stitch seamlessly across the page break
    assert any(
        "qytetarët kërkojnë kuptim të vërtetë dhe autenticitet moral në jetën e përditshme." in t
        for t in texts
    )
    assert cleaned.clean_stats.cross_page_joins == 1


def test_landscape_two_page_spread_auto_split_and_vision_top_to_bottom_order(tmp_path: Path) -> None:
    """Fix 3: Landscape 2-page spread splits Left then Right before OCR; Vision sorts top-to-bottom."""
    assert _is_landscape_spread(1000.0, 700.0) is True
    assert _is_landscape_spread(595.0, 842.0) is False

    # Build a landscape 2-page scanned spread image (1600 x 1000, aspect = 1.6 > 1.15)
    img = Image.new("RGB", (1600, 1000), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(42)
    f_body = _load_font(34)

    # Left book page (x = 90..720) — 3 vertically stacked lines
    draw.text((90, 130), "LEFT_LINE_ONE TOP", fill=(15, 15, 15), font=f_title)
    draw.text((90, 360), "LEFT_LINE_TWO MIDDLE", fill=(15, 15, 15), font=f_body)
    draw.text((90, 620), "LEFT_LINE_THREE BOTTOM", fill=(15, 15, 15), font=f_body)

    # Center gutter divider
    draw.line([(800, 40), (800, 960)], fill=(210, 210, 210), width=2)

    # Right book page (x = 890..1520) — 3 vertically stacked lines
    draw.text((890, 130), "RIGHT_LINE_ONE TOP", fill=(15, 15, 15), font=f_title)
    draw.text((890, 360), "RIGHT_LINE_TWO MIDDLE", fill=(15, 15, 15), font=f_body)
    draw.text((890, 620), "RIGHT_LINE_THREE BOTTOM", fill=(15, 15, 15), font=f_body)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    spread_png = buf.getvalue()

    pdf_path = tmp_path / "landscape_spread.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=1190, height=744)  # aspect 1.60 > 1.15
    page.insert_image(page.rect, stream=spread_png)
    doc.save(pdf_path)
    doc.close()

    # 1) Test deterministic callback path: verify spread triggers 2 OCR calls (Left then Right)
    ocr_calls: list[tuple[int, int]] = []

    def fake_ocr(png_bytes: bytes) -> str:
        with Image.open(io.BytesIO(png_bytes)) as im:
            ocr_calls.append(im.size)
        return "LEFT_PAGE_TEXT" if len(ocr_calls) == 1 else "RIGHT_PAGE_TEXT"

    ir_mock = parse_pdf(pdf_path, ocr_callback=fake_ocr, ocr_enabled=True, use_vision_boxes=False)
    assert len(ocr_calls) == 2
    assert ir_mock.metadata.page_count == 2
    texts = [b.text for b in ir_mock.blocks]
    assert texts.index("LEFT_PAGE_TEXT") < texts.index("RIGHT_PAGE_TEXT")
    assert ir_mock.blocks[0].page == 1 and ir_mock.blocks[-1].page == 2

    # 2) Live Apple Vision test (both --json Vision boxes and plain text)
    if is_vision_available():
        ir_vision = parse_pdf(pdf_path, ocr_enabled=True, use_vision_boxes=True)
        assert ir_vision.metadata.page_count == 2
        combined = "\n".join(b.text for b in ir_vision.blocks)
        for token in (
            "LEFT_LINE_ONE",
            "LEFT_LINE_TWO",
            "LEFT_LINE_THREE",
            "RIGHT_LINE_ONE",
            "RIGHT_LINE_TWO",
            "RIGHT_LINE_THREE",
        ):
            assert token in combined, f"Missing {token} in Vision spread output:\n{combined}"

        # Strict reading order: ALL Left Page lines top-to-bottom BEFORE ALL Right Page lines top-to-bottom
        order = [
            combined.index("LEFT_LINE_ONE"),
            combined.index("LEFT_LINE_TWO"),
            combined.index("LEFT_LINE_THREE"),
            combined.index("RIGHT_LINE_ONE"),
            combined.index("RIGHT_LINE_TWO"),
            combined.index("RIGHT_LINE_THREE"),
        ]
        assert order == sorted(order), f"Out-of-order reading sequence: {order}\n{combined}"

        # Also verify direct Vision --json Y-order on a single-page vertical stack
        single_img = img.crop((0, 0, 800, 1000))
        sbuf = io.BytesIO()
        single_img.save(sbuf, format="PNG")
        boxes = ocr_with_vision_boxes(sbuf.getvalue())
        y0s = [b["bbox"][1] for b in boxes]
        assert y0s == sorted(y0s), f"Vision --json y0 not strictly top-to-bottom: {y0s}"
        plain = ocr_with_vision(sbuf.getvalue())
        assert plain.index("LEFT_LINE_ONE") < plain.index("LEFT_LINE_TWO") < plain.index("LEFT_LINE_THREE")
