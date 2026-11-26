"""Generate deterministic synthetic test fixtures for TextuAI.

Creates bilingual Albanian (ë, ç, Ë, Ç) + English fixtures across all supported inputs:
- book_bilingual.pdf (multi-page digital PDF with repeating headers/footers, Roman & Arabic page numbers, hyphenated breaks)
- scanned_blurred.pdf (page 1 full-page blurred scan + page 2 hybrid digital text + embedded blurred image)
- scan_sample.png, scan_sample.jpg, scan_sample.webp, scan_sample.tiff, scan_sample.heic
- sample.epub, sample.mobi, sample.rtf, sample.txt, sample.md, sample.fdx
"""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import pillow_heif
import pymupdf
from ebooklib import epub
from PIL import Image, ImageDraw, ImageFilter, ImageFont

pillow_heif.register_heif_opener()

FIXTURES_DIR = Path(__file__).resolve().parent
FONT_REGULAR = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_SERIF = "/System/Library/Fonts/NewYork.ttf"


def _load_pil_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else FONT_REGULAR
    return ImageFont.truetype(path, size=size)


def create_scan_image(
    lines: list[str],
    output_path: Path,
    *,
    width: int = 1240,
    height: int = 860,
    blur_radius: float = 0.85,
) -> Path:
    img = Image.new("RGB", (width, height), color=(248, 246, 240))
    draw = ImageDraw.Draw(img)
    title_font = _load_pil_font(42, bold=True)
    body_font = _load_pil_font(32, bold=False)

    y = 70
    for idx, line in enumerate(lines):
        font = title_font if idx == 0 else body_font
        draw.text((80, y), line, fill=(28, 28, 32), font=font)
        y += 68 if idx == 0 else 54

    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    img.save(output_path)
    return output_path


def create_book_bilingual_pdf() -> Path:
    """Multi-page digital PDF with running headers, footers, Roman/Arabic numbers, and hyphen splits."""
    out = FIXTURES_DIR / "book_bilingual.pdf"
    doc = pymupdf.open()

    pages_data = [
        (
            "ii",
            "PARATHËNIE — PREFACE",
            [
                "Ky libër studion trashëgiminë gjuhësore dhe arki-",
                "tekturën e qyteteve të lashta shqiptare në Ballkan.",
                "Çdo kapitull përmban shënime të hollësishme për",
                "ruajtjen e shkronjave ë, ç, Ë dhe Ç në botimet moderne.",
                "",
                "This monograph examines historical documen-",
                "tation across bilingual archives in Tirana and Shkodër.",
            ],
        ),
        (
            "iii",
            "SHËNIM I AUTORIT — AUTHOR NOTE",
            [
                "Është e rëndësishme që teksti i pastruar të mos",
                "humbasë kuptimin e paragrafëve gjatë përpun-",
                "imit digjital të faqeve të skanuara dhe librave.",
                "",
                "Careful typographic cleaning removes distrac-",
                "ting running headers without damaging real prose.",
            ],
        ),
        (
            "1",
            "KAPITULLI I: QYTETI I GURTË",
            [
                "Në mëngjesin e hershëm, rrugicat me kalldrëm ndri-",
                "çonin nën dritën e ftohtë të vjeshtës. Çështja më e",
                "rëndësishme për udhëtarët ishte gjetja e kronikave",
                "të vjetra që ruheshin në bibliotekën e qytetit.",
                "",
                "Across the valley, stone roofs reflected the clear",
                "morning light while scholars compared manu-",
                "scripts written in both Albanian and English.",
            ],
        ),
        (
            "2",
            "KAPITULLI I: QYTETI I GURTË",
            [
                "Përpjekja për të bashkuar fjalët e ndara me vizë",
                "në fund të rreshtit kërkon saktësi gjuhësore. Për-",
                "ndryshe, lexuesi has ndërprerje të panevojshme në",
                "rrjedhën natyrale të tregimit letrar.",
                "",
                "Modern publishing tools must preserve diacri-",
                "tics like ë and ç alongside clean paragraph flow.",
            ],
        ),
        (
            "3",
            "KAPITULLI II: KTHIMI NË SHTËPI",
            [
                "Çdo fletë e dorëshkrimit mbante gjurmët e kohës,",
                "por mesazhi mbetej i qartë dhe i gjallë. Ëndrrat e",
                "brezave të kaluar flisnin përmes fjalëve të thjeshta",
                "që kapërcenin kufijtë e gjuhëve.",
                "",
                "In the final chapter, the archivist catalogs every",
                "restored folio and verifies its faithful trans-",
                "cription for future generations.",
            ],
        ),
    ]

    for page_num, heading, body_lines in pages_data:
        page = doc.new_page(width=595, height=842)  # A4
        page.insert_font(fontname="ar", fontfile=FONT_REGULAR)
        page.insert_font(fontname="arb", fontfile=FONT_BOLD)

        # Repeating top running header (inside top 10% margin band)
        page.insert_text(
            (72, 42),
            "KRONIKA E GURIT — CHRONICLE IN STONE",
            fontname="ar",
            fontsize=9,
            color=(0.35, 0.35, 0.35),
        )

        # Page content
        y = 115
        page.insert_text((72, y), heading, fontname="arb", fontsize=14, color=(0.05, 0.05, 0.05))
        y += 32
        for line in body_lines:
            if line == "":
                y += 14
                continue
            page.insert_text((72, y), line, fontname="ar", fontsize=11.5, color=(0.08, 0.08, 0.08))
            y += 20

        # Repeating bottom footer + standalone page number (bottom 10% margin band)
        page.insert_text(
            (72, 792),
            "BOTIM AKADEMIK • TIRANË",
            fontname="ar",
            fontsize=8.5,
            color=(0.4, 0.4, 0.4),
        )
        page.insert_text(
            (292, 814),
            page_num,
            fontname="ar",
            fontsize=10,
            color=(0.2, 0.2, 0.2),
        )

    doc.subset_fonts()
    doc.save(out, garbage=4, deflate=True)
    doc.close()
    return out


def create_scanned_and_image_fixtures() -> None:
    scan_lines = [
        "Çështja e Gjuhës Shqipe",
        "Është koha për të ruajtur çdo shkronjë të saktë:",
        "ë, ç, Ë dhe Ç në dokumente të skanuara.",
        "This scanned page verifies local Apple Silicon OCR",
        "accuracy across Albanian and English prose.",
    ]
    png_path = create_scan_image(scan_lines, FIXTURES_DIR / "scan_sample.png", blur_radius=0.8)

    # Save additional image formats
    img = Image.open(png_path)
    img.save(FIXTURES_DIR / "scan_sample.jpg", quality=90)
    img.save(FIXTURES_DIR / "scan_sample.webp", quality=90)
    img.save(FIXTURES_DIR / "scan_sample.tiff")
    img.save(FIXTURES_DIR / "scan_sample.heic")

    # Embedded image snippet for hybrid page 2
    embed_lines = [
        "Shënim i Skanuar (Embedded Note)",
        "Çdo detaj në figurë lexohet me përpikmëri.",
        "Embedded PDF figure text in English & Albanian.",
    ]
    embed_path = create_scan_image(
        embed_lines, FIXTURES_DIR / "_tmp_embed.png", width=1100, height=340, blur_radius=0.7
    )

    # Build scanned_blurred.pdf: Page 1 = full scan, Page 2 = digital text + embedded image
    pdf_out = FIXTURES_DIR / "scanned_blurred.pdf"
    doc = pymupdf.open()

    p1 = doc.new_page(width=595, height=842)
    p1.insert_image(pymupdf.Rect(36, 120, 559, 482), filename=str(png_path))

    p2 = doc.new_page(width=595, height=842)
    p2.insert_font(fontname="ar", fontfile=FONT_REGULAR)
    p2.insert_font(fontname="arb", fontfile=FONT_BOLD)
    p2.insert_text((72, 90), "Faqe Hibride — Hybrid PDF Page", fontname="arb", fontsize=15)
    p2.insert_text(
        (72, 130),
        "Ky paragraf është tekst digjital i pastër me ë dhe ç.",
        fontname="ar",
        fontsize=12,
    )
    p2.insert_text(
        (72, 154),
        "Below is an embedded scanned image that must also be OCR-processed:",
        fontname="ar",
        fontsize=11.5,
    )
    p2.insert_image(pymupdf.Rect(72, 190, 523, 330), filename=str(embed_path))

    doc.subset_fonts()
    doc.save(pdf_out, garbage=4, deflate=True)
    doc.close()
    embed_path.unlink(missing_ok=True)


def create_text_and_md_fixtures() -> None:
    txt_content = (
        "Përshëndetje nga TextuAI\n\n"
        "Çdo fjalë me ë, ç, Ë dhe Ç ruhet me besnikëri të plotë.\n"
        "Plain UTF-8 text fixture for local document conversion.\n"
    )
    (FIXTURES_DIR / "sample.txt").write_text(txt_content, encoding="utf-8")

    md_content = (
        "# Udhëzuesi i TextuAI — TextuAI Guide\n\n"
        "## Hyrje\n\n"
        "Ky dokument demonstron konvertimin e **shkronjave shqipe** (`ë`, `ç`, `Ë`, `Ç`) "
        "dhe tekstit anglisht pa humbje strukture.\n\n"
        "- Përpunim 100% lokal në Apple Silicon\n"
        "- Zero telemetri dhe zero shërbime cloud\n"
        "- Clean typography across all five export formats\n"
    )
    (FIXTURES_DIR / "sample.md").write_text(md_content, encoding="utf-8")


def create_rtf_fixture() -> None:
    html_src = FIXTURES_DIR / "_tmp_rtf.html"
    rtf_out = FIXTURES_DIR / "sample.rtf"
    html_src.write_text(
        """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Dokument RTF</title></head>
<body>
<h1>Dokument Zyrtar — Official RTF</h1>
<p>Ky është një dokument RTF me shkronjat ë, ç, Ë dhe Ç.</p>
<p>Native macOS textutil converts RTF seamlessly while keeping Unicode intact.</p>
</body></html>
""",
        encoding="utf-8",
    )
    subprocess.run(
        ["/usr/bin/textutil", "-convert", "rtf", "-output", str(rtf_out), str(html_src)],
        check=True,
    )
    html_src.unlink(missing_ok=True)


def create_epub_fixture() -> None:
    out = FIXTURES_DIR / "sample.epub"
    book = epub.EpubBook()
    book.set_identifier("textuai-fixture-001")
    book.set_title("Libri i Testit — Test Book")
    book.set_language("sq")
    book.add_author("Autori i Testit")

    c1 = epub.EpubHtml(title="Kapitulli i Parë", file_name="chap_01.xhtml", lang="sq")
    c1.content = (
        "<html><head><title>Kapitulli i Parë</title></head><body>"
        "<h1>Kapitulli i Parë — Chapter One</h1>"
        "<p>Në fillim ishte fjala, e shkruar qartë me ë, ç, Ë dhe Ç.</p>"
        "<p>This EPUB chapter verifies clean HTML-to-IR extraction and metadata capture.</p>"
        "</body></html>"
    )
    c2 = epub.EpubHtml(title="Kapitulli i Dytë", file_name="chap_02.xhtml", lang="sq")
    c2.content = (
        "<html><head><title>Kapitulli i Dytë</title></head><body>"
        "<h2>Kapitulli i Dytë — Chapter Two</h2>"
        "<p>Çështja e strukturës ruhet në çdo format eksporti.</p>"
        "<p>Second chapter content with clean paragraph separation.</p>"
        "</body></html>"
    )
    book.add_item(c1)
    book.add_item(c2)
    book.toc = (c1, c2)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", c1, c2]
    epub.write_epub(str(out), book, {})


def create_mobi_fixture() -> None:
    """Create a valid minimal uncompressed PalmDOC + MOBI6 UTF-8 file readable by `mobi.extract`."""
    out = FIXTURES_DIR / "sample.mobi"
    html_bytes = (
        "<html><head><meta charset='utf-8'><title>Libër MOBI</title></head>"
        "<body><h1>Libër MOBI — MOBI Sample</h1>"
        "<p>Përmbajtje në gjuhën shqipe me ë, ç, Ë dhe Ç në formatin MOBI.</p>"
        "<p>This minimal PalmDOC/MOBI fixture validates local e-book unpacking.</p>"
        "</body></html>"
    ).encode("utf-8")

    # Split text into 4096-byte uncompressed records
    chunk_size = 4096
    text_records = [html_bytes[i : i + chunk_size] for i in range(0, len(html_bytes), chunk_size)]
    num_text_recs = len(text_records)

    # Record 0: PalmDOC header (16 bytes) + MOBI header (232 bytes) + Full Name
    full_name = b"Liber MOBI Test"
    # PalmDOC header: compression=1 (none), unused=0, text_len, rec_count, rec_size=4096, enc=0, unknown=0
    palmdoc = struct.pack(">HHIHHHH", 1, 0, len(html_bytes), num_text_recs, 4096, 0, 0)

    mobi_header_len = 232
    full_name_offset = 16 + mobi_header_len
    # MOBI header (232 bytes)
    mobi_hdr = bytearray(mobi_header_len)
    mobi_hdr[0:4] = b"MOBI"
    struct.pack_into(">I", mobi_hdr, 4, mobi_header_len)  # header length
    struct.pack_into(">I", mobi_hdr, 8, 2)  # mobi type: 2 = Mobipocket Book
    struct.pack_into(">I", mobi_hdr, 12, 65001)  # text encoding: UTF-8
    struct.pack_into(">I", mobi_hdr, 16, 12345678)  # unique id
    struct.pack_into(">I", mobi_hdr, 20, 6)  # file version
    for off in range(24, 64, 4):
        struct.pack_into(">I", mobi_hdr, off, 0xFFFFFFFF)  # unused index pointers
    struct.pack_into(">I", mobi_hdr, 64, num_text_recs + 1)  # first non-book index
    struct.pack_into(">I", mobi_hdr, 68, full_name_offset)
    struct.pack_into(">I", mobi_hdr, 72, len(full_name))
    struct.pack_into(">I", mobi_hdr, 76, 9)  # locale (en)
    struct.pack_into(">I", mobi_hdr, 80, 0)
    struct.pack_into(">I", mobi_hdr, 84, 0)
    struct.pack_into(">I", mobi_hdr, 88, 6)  # min version
    struct.pack_into(">I", mobi_hdr, 92, 0xFFFFFFFF)  # first image index
    struct.pack_into(">I", mobi_hdr, 96, 0)
    struct.pack_into(">I", mobi_hdr, 100, 0)
    struct.pack_into(">I", mobi_hdr, 104, 0)
    struct.pack_into(">I", mobi_hdr, 108, 0)
    struct.pack_into(">I", mobi_hdr, 112, 0)  # EXTH flags = 0 (no EXTH)
    struct.pack_into(">I", mobi_hdr, 152, 0xFFFFFFFF)  # DRM offset = none
    struct.pack_into(">I", mobi_hdr, 156, 0)
    struct.pack_into(">I", mobi_hdr, 160, 0)
    struct.pack_into(">I", mobi_hdr, 164, 0)
    struct.pack_into(">HH", mobi_hdr, 176, 1, num_text_recs)  # first/last content record
    struct.pack_into(">I", mobi_hdr, 180, 1)
    struct.pack_into(">I", mobi_hdr, 184, 0xFFFFFFFF)  # FCIS
    struct.pack_into(">I", mobi_hdr, 188, 0)
    struct.pack_into(">I", mobi_hdr, 192, 0xFFFFFFFF)  # FLIS
    struct.pack_into(">I", mobi_hdr, 196, 0)
    struct.pack_into(">I", mobi_hdr, 224, 0)  # extra record data flags
    struct.pack_into(">I", mobi_hdr, 228, 0xFFFFFFFF)  # NCX index = none

    rec0 = palmdoc + bytes(mobi_hdr) + full_name + b"\x00\x00"
    records = [rec0] + text_records

    # PalmDB header (78 bytes) + record info list (8 bytes per record) + 2 zero padding bytes
    num_recs = len(records)
    pdb_name = b"Liber_MOBI_Test".ljust(32, b"\x00")[:32]
    pdb_hdr = struct.pack(
        ">32sHHIIIIII4s4sIIH",
        pdb_name,
        0,  # attributes
        0,  # version
        0,  # creation date
        0,  # mod date
        0,  # backup date
        0,  # mod number
        0,  # appInfoID
        0,  # sortInfoID
        b"BOOK",
        b"MOBI",
        0,  # uniqueIDSeed
        0,  # nextRecordListID
        num_recs,
    )

    offset = 78 + 8 * num_recs + 2
    rec_entries = bytearray()
    for idx, rec in enumerate(records):
        rec_entries += struct.pack(">IB3s", offset, 0, idx.to_bytes(3, "big"))
        offset += len(rec)

    out.write_bytes(pdb_hdr + bytes(rec_entries) + b"\x00\x00" + b"".join(records))


def create_fdx_fixture() -> None:
    out = FIXTURES_DIR / "sample.fdx"
    fdx_xml = """<?xml version="1.0" encoding="UTF-8" standalone="no" ?>
<FinalDraft DocumentType="Script" Template="No" Version="5">
  <Content>
    <Paragraph Type="Scene Heading">
      <Text>INT. KAFENEJA E VJETËR, TIRANË - MËNGJES</Text>
    </Paragraph>
    <Paragraph Type="Action">
      <Text>Drita e mëngjesit bie mbi tryezën e drurit. Çaji avullon ngadalë pranë një dorëshkrimi të hapur.</Text>
    </Paragraph>
    <Paragraph Type="Character">
      <Text>ARBENI</Text>
    </Paragraph>
    <Paragraph Type="Parenthetical">
      <Text>(duke buzëqeshur qetësisht)</Text>
    </Paragraph>
    <Paragraph Type="Dialogue">
      <Text>Është gati çdo faqe. Edhe shënimet në anglisht janë kontrolluar me kujdes.</Text>
    </Paragraph>
    <Paragraph Type="Character">
      <Text>ELENA</Text>
    </Paragraph>
    <Paragraph Type="Dialogue">
      <Text>Perfect. Every single character — including ë and ç — came through untouched.</Text>
    </Paragraph>
    <Paragraph Type="Transition">
      <Text>CUT TO:</Text>
    </Paragraph>
  </Content>
  <TitlePage>
    <Content>
      <Paragraph Type="Title"><Text>KAFENEJA E MËNGJESIT</Text></Paragraph>
      <Paragraph Type="Author"><Text>Florent Test</Text></Paragraph>
    </Content>
  </TitlePage>
</FinalDraft>
"""
    out.write_text(fdx_xml, encoding="utf-8")


def create_kindle_book_test_pdf() -> Path:
    """Create a 4-page bilingual book PDF exercising H1/H2/H3, wide margins,
    repeating headers/footers, Roman & Arabic page numbers, cross-page sentences,
    and bottom-of-page footnotes with separator rules & Albanian ë/ç/Ë/Ç diacritics.
    """
    out = FIXTURES_DIR / "kindle_book_test.pdf"
    doc = pymupdf.open()
    regular_font = pymupdf.Font(fontfile=FONT_REGULAR)

    left_margin = 96.0  # Wide fixed PDF margins to test zero-margin reflow

    def draw_header_footer(page: pymupdf.Page, page_num: str) -> None:
        page.insert_text(
            (left_margin, 44),
            "HISTORIA E SHKRIMIT — HISTORY OF PRINT",
            fontname="ar",
            fontsize=8.5,
            color=(0.35, 0.35, 0.35),
        )
        page.insert_text(
            (left_margin, 790),
            "SHTËPIA BOTUESE • TIRANË",
            fontname="ar",
            fontsize=8.5,
            color=(0.4, 0.4, 0.4),
        )
        page.insert_text(
            (292, 814),
            page_num,
            fontname="ar",
            fontsize=9.5,
            color=(0.2, 0.2, 0.2),
        )

    def draw_line_with_sup(
        page: pymupdf.Page,
        y: float,
        before_sup: str,
        sup_marker: str,
        after_sup: str,
        fontsize: float = 11.0,
    ) -> None:
        x = left_margin
        page.insert_text((x, y), before_sup, fontname="ar", fontsize=fontsize)
        x += regular_font.text_length(before_sup, fontsize=fontsize)
        page.insert_text((x, y - 3.6), sup_marker, fontname="ar", fontsize=7.0)
        x += regular_font.text_length(sup_marker, fontsize=7.0)
        if after_sup:
            page.insert_text((x, y), after_sup, fontname="ar", fontsize=fontsize)

    def draw_footnote_area(page: pymupdf.Page, y_rule: float, notes: list[str]) -> None:
        # Classic horizontal footnote separator rule
        page.draw_line(
            pymupdf.Point(left_margin, y_rule),
            pymupdf.Point(left_margin + 145.0, y_rule),
            color=(0.25, 0.25, 0.25),
            width=0.75,
        )
        y = y_rule + 16.0
        for note in notes:
            for line in note.splitlines():
                page.insert_text(
                    (left_margin, y),
                    line,
                    fontname="ar",
                    fontsize=8.5,
                    color=(0.15, 0.15, 0.15),
                )
                y += 12.5
            y += 5.0

    # --- PAGE 1 (Roman page iv): H1 Chapter 1 + H2 Subheading + 2 footnotes + cross-page sentence ---
    p1 = doc.new_page(width=595, height=842)
    p1.insert_font(fontname="ar", fontfile=FONT_REGULAR)
    p1.insert_font(fontname="arb", fontfile=FONT_BOLD)
    draw_header_footer(p1, "iv")

    p1.insert_text((left_margin, 128), "KAPITULLI I: QYTETI DHE FJALA", fontname="arb", fontsize=19.0)
    p1.insert_text((left_margin, 168), "1.1 Rrënjët e Gjuhës së Shkruar", fontname="arb", fontsize=14.0)

    y = 204.0
    draw_line_with_sup(
        p1,
        y,
        "Në arkivat e vjetra të Mesdheut",
        "1",
        ", studiuesit gjetën fletë të",
    )
    y += 18.0
    p1.insert_text((left_margin, y), "ruajtura me kujdes për trashëgiminë gjuhësore dhe arki-", fontname="ar", fontsize=11.0)
    y += 18.0
    p1.insert_text((left_margin, y), "tekturën e bibliotekave publike.", fontname="ar", fontsize=11.0)

    y += 32.0
    draw_line_with_sup(
        p1,
        y,
        "This bilingual edition examines early Albanian",
        "2",
        " typography",
    )
    y += 18.0
    p1.insert_text((left_margin, y), "across coastal towns, while modern scholars discovered rare", fontname="ar", fontsize=11.0)
    y += 18.0
    p1.insert_text((left_margin, y), "chronicles describing everyday life and trade routes in", fontname="ar", fontsize=11.0)

    draw_footnote_area(
        p1,
        668.0,
        [
            "1. Arkivi Qendror Shtetëror, dosja 14, Tiranë — shënim për shkronjat ë dhe ç.",
            "2. Early printed volumes preserved both Ë and Ç across liturgical\nand secular editions.",
        ],
    )

    # --- PAGE 2 (Arabic 1): Cross-page continuation + H3 section + footnote 3 + cross-page hyphen ---
    p2 = doc.new_page(width=595, height=842)
    p2.insert_font(fontname="ar", fontfile=FONT_REGULAR)
    p2.insert_font(fontname="arb", fontfile=FONT_BOLD)
    draw_header_footer(p2, "1")

    y = 120.0
    p2.insert_text((left_margin, y), "ancient Adriatic ports, preserving every diacritic cleanly", fontname="ar", fontsize=11.0)
    y += 18.0
    p2.insert_text((left_margin, y), "for readers across generations.", fontname="ar", fontsize=11.0)

    y += 36.0
    p2.insert_text((left_margin, y), "Shënim Metodologjik", fontname="arb", fontsize=12.0)

    y += 28.0
    p2.insert_text((left_margin, y), "Përpunimi i librave digjitalë kërkon heqjen e kufijve fiksë [3]", fontname="ar", fontsize=11.0)
    y += 18.0
    p2.insert_text((left_margin, y), "dhe transformoi mënyrën se si botuesit bashkëkohorë harto-", fontname="ar", fontsize=11.0)

    draw_footnote_area(
        p2,
        690.0,
        [
            "[3] Çdo fusnotë izolohet nga rrjedha kryesore përpara bashkimit të paragrafëve.",
        ],
    )

    # --- PAGE 3 (Arabic 2): Cross-page hyphen continuation + H1 Chapter 2 + H2 Subheading + mid-sentence end ---
    p3 = doc.new_page(width=595, height=842)
    p3.insert_font(fontname="ar", fontfile=FONT_REGULAR)
    p3.insert_font(fontname="arb", fontfile=FONT_BOLD)
    draw_header_footer(p3, "2")

    y = 120.0
    p3.insert_text((left_margin, y), "nin botime të qarta për lexuesit e rinj në Tiranë dhe Shkodër.", fontname="ar", fontsize=11.0)

    y += 46.0
    p3.insert_text((left_margin, y), "KAPITULLI II: SHTYPSHKRONJA E RE", fontname="arb", fontsize=19.0)
    y += 38.0
    p3.insert_text((left_margin, y), "2.1 Tipografia Moderne Shqipe", fontname="arb", fontsize=14.0)

    y += 34.0
    p3.insert_text((left_margin, y), "Është e domosdoshme që formatimi i ri për lexues elektronikë*", fontname="ar", fontsize=11.0)
    y += 18.0
    p3.insert_text((left_margin, y), "të mos ndërpritet nga shënimet e poshtme. Arkivi mblodhi botime nga", fontname="ar", fontsize=11.0)

    draw_footnote_area(
        p3,
        695.0,
        [
            "* Përfshin pajisjet Kindle dhe Apple Books me rrjedhë pa margjina fikse.",
        ],
    )

    # --- PAGE 4 (Arabic 3): Cross-page capitalized proper-noun continuation + closing paragraph ---
    p4 = doc.new_page(width=595, height=842)
    p4.insert_font(fontname="ar", fontfile=FONT_REGULAR)
    p4.insert_font(fontname="arb", fontfile=FONT_BOLD)
    draw_header_footer(p4, "3")

    y = 120.0
    p4.insert_text((left_margin, y), "Shkodra, Korça dhe Prishtina, ensuring seamless bilingual", fontname="ar", fontsize=11.0)
    y += 18.0
    p4.insert_text((left_margin, y), "readability across every screen size.", fontname="ar", fontsize=11.0)

    y += 32.0
    p4.insert_text((left_margin, y), "Ky kapitull përmbyll analizën me saktësi të plotë për ë, ç, Ë dhe Ç.", fontname="ar", fontsize=11.0)

    doc.set_metadata({"title": "Historia e Shkrimit — History of Print", "author": "Autori i Testit"})
    doc.subset_fonts()
    doc.save(out, garbage=4, deflate=True)
    doc.close()
    return out


def main() -> None:
    create_book_bilingual_pdf()
    create_kindle_book_test_pdf()
    create_scanned_and_image_fixtures()
    create_text_and_md_fixtures()
    create_rtf_fixture()
    create_epub_fixture()
    create_mobi_fixture()
    create_fdx_fixture()
    print("Generated fixtures in", FIXTURES_DIR)


if __name__ == "__main__":
    main()
