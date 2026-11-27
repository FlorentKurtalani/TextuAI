"""Generate comprehensive synthetic PDF fixture `v200_cognitive_book.pdf` for TextuAI v2.0.0."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

OUT_PATH = Path(__file__).resolve().parent / "v200_cognitive_book.pdf"
FONT_PATH = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
FALLBACK_FONT = "/System/Library/Fonts/Supplemental/Georgia.ttf"


def _pick_font() -> str:
    for p in (FONT_PATH, FALLBACK_FONT):
        if Path(p).is_file():
            return p
    return ""


def _make_sample_diagram_png() -> bytes:
    """Create a crisp color diagram image to test extraction & B&W e-ink conversion."""
    img = Image.new("RGB", (480, 260), (248, 246, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(18, 18), (462, 242)], outline=(24, 48, 96), width=3)
    draw.rectangle([(48, 60), (190, 170)], fill=(215, 232, 248), outline=(30, 60, 110), width=2)
    draw.ellipse([(275, 60), (420, 175)], fill=(252, 224, 195), outline=(180, 82, 20), width=2)
    draw.line([(190, 115), (275, 115)], fill=(20, 20, 20), width=3)
    draw.text((70, 108), "L1 Vision", fill=(10, 20, 40))
    draw.text((305, 108), "L2 MLX", fill=(60, 20, 10))
    draw.text((130, 200), "Diagrama 1: Arkitektura 90/9/1", fill=(30, 30, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_fixture(out_path: Path = OUT_PATH) -> Path:
    fontfile = _pick_font()
    font_kw = {"fontfile": fontfile, "fontname": "u0"} if fontfile else {}

    doc = pymupdf.open()
    w, h = 595.0, 842.0

    def add_text(page: pymupdf.Page, x: float, y: float, text: str, size: float = 11.0) -> None:
        page.insert_text((x, y), text, fontsize=size, **font_kw)

    # Page 1 — Title page
    p1 = doc.new_page(width=w, height=h)
    add_text(p1, 110, 210, "FILOZOFIA E QYTETIT TË VJETËR", size=20)
    add_text(p1, 130, 248, "Një studim mbi mendimin e lashtë", size=13)
    add_text(p1, 220, 340, "Eqrem Çabej", size=14)

    # Page 2 — Copyright / Colophon page
    p2 = doc.new_page(width=w, height=h)
    add_text(p2, 72, 120, "Të dhënat e botimit", size=13)
    add_text(p2, 72, 160, "Autori: Eqrem Çabej", size=11)
    add_text(p2, 72, 182, "Përkthyesi: Arben Hoxha", size=11)
    add_text(p2, 72, 204, "Redaktori: Mira Kola", size=11)
    add_text(p2, 72, 226, "Lektori: Dritan Basha", size=11)
    add_text(p2, 72, 248, "Botuesi: Shtëpia Botuese Onufri", size=11)
    add_text(p2, 72, 270, "Viti i botimit: 2024", size=11)
    add_text(p2, 72, 296, "ISBN 978-9928-00-000-0", size=10)

    # Page 3 — Preface / Dedication (special front-matter notes)
    p3 = doc.new_page(width=w, height=h)
    add_text(p3, 72, 110, "Parathënie", size=14)
    add_text(
        p3,
        72,
        148,
        "Ky libër mbledh studime të hershme mbi historinë e mendimit në Mesdhe.",
        size=11,
    )
    add_text(p3, 72, 200, "Kushtim: Për lexuesit dhe studiuesit e rinj.", size=11)

    # Page 4 — Subtle Section I + OCR diacritic/homoglyph defects + Geg dialect + Footnote 1 start
    p4 = doc.new_page(width=w, height=h)
    add_text(p4, 72, 50, "FILOZOFIA E QYTETIT TË VJETËR", size=9)
    add_text(p4, 72, 120, "I. Hyrja", size=11)  # Subtle body-size heading!
    add_text(p4, 72, 160, "Një kohě e tillě pěr idetě e reja shfaqet rrallë në histori.", size=11)
    add_text(
        p4,
        72,
        190,
        "Këto Jloj fantazmash nuk kanë ndonjë emër të veğantë në tekstet e vjetra.",
        size=11,
    )
    add_text(
        p4,
        72,
        220,
        "Kjo punë asht e rëndë për me shkue ma tej në qishtu rruge.",
        size=11,
    )
    add_text(
        p4,
        72,
        250,
        "Në diatektikë, realifet i kohës kuptohet përmes burimeve të para¹).",
        size=11,
    )
    # Footnote separator rule + Footnote 1 continuing onto Page 5
    p4.draw_line((72, 680), (240, 680), color=(0, 0, 0), width=0.75)
    add_text(
        p4,
        72,
        705,
        "¹) Shënim i parë i arkivit që fillon këtu dhe vazhdon pa ndalur në",
        size=9,
    )
    add_text(p4, 290, 800, "4", size=9)

    # Page 5 — Multi-page footnote continuation + Subtle Section II + 2-column layout
    p5 = doc.new_page(width=w, height=h)
    add_text(p5, 72, 50, "FILOZOFIA E QYTETIT TË VJETËR", size=9)
    add_text(p5, 72, 115, "II. Metoda", size=11)  # Subtle heading!
    # Left column (x=60..275)
    add_text(p5, 60, 165, "Kolona e majtë e faqes paraqet", size=11)
    add_text(p5, 60, 185, "fillimin e metodës krahasuese në", size=11)
    add_text(p5, 60, 205, "qytetet e lashta bregdetare.", size=11)
    add_text(p5, 60, 240, "Shtresa e parë analizon shkrimet", size=11)
    add_text(p5, 60, 260, "origjinale pa shtesa moderne.", size=11)
    # Right column (x=320..535)
    add_text(p5, 320, 165, "Kolona e djathtë vazhdon menjëherë", size=11)
    add_text(p5, 320, 185, "pas kolonës së majtë për lexim të", size=11)
    add_text(p5, 320, 205, "rregullt nga lart poshtë.", size=11)
    add_text(p5, 320, 240, "Shtresa e dytë krahason dorëshkrimet", size=11)
    add_text(p5, 320, 260, "e Tiranës, Shkodrës dhe Korçës.", size=11)
    # Footnote continuation below separator rule on page 5
    p5.draw_line((72, 680), (240, 680), color=(0, 0, 0), width=0.75)
    add_text(p5, 72, 705, "faqen pasuese me referencë të plotë bibliografike.", size=9)
    add_text(p5, 290, 800, "5", size=9)

    # Page 6 — Subtle Section III + Bullet List + Ordered List
    p6 = doc.new_page(width=w, height=h)
    add_text(p6, 72, 50, "FILOZOFIA E QYTETIT TË VJETËR", size=9)
    add_text(p6, 72, 120, "III. Analiza", size=11)
    add_text(p6, 72, 160, "Parimet kryesore të analizës tekstuale përfshijnë:", size=11)
    add_text(p6, 88, 195, "• Ruajtjen e saktë të dialektit dhe formave arkaike", size=11)
    add_text(p6, 88, 220, "• Izolimin e fusnotave dhe tabelave komplekse", size=11)
    add_text(p6, 88, 245, "• Verifikimin e plotë të lidhjeve të përmbajtjes", size=11)
    add_text(p6, 72, 295, "Hapat e renditur të metodës:", size=11)
    add_text(p6, 88, 325, "1. Skanimi i shpejtë me Apple Vision", size=11)
    add_text(p6, 88, 350, "2. Rileximi selektiv me Apple MLX", size=11)
    add_text(p6, 88, 375, "3. Korrigjimi i kontrolluar me EditVeto", size=11)
    add_text(p6, 290, 800, "6", size=9)

    # Page 7 — Subtle Section IV + Semantic 3-col Table + Embedded Figure image
    p7 = doc.new_page(width=w, height=h)
    add_text(p7, 72, 50, "FILOZOFIA E QYTETIT TË VJETËR", size=9)
    add_text(p7, 72, 120, "IV. Kthesa", size=11)
    add_text(p7, 72, 155, "Tabela e mëposhtme përmbledh periudhat kryesore:", size=11)
    # Draw crisp 3x3 ruled table so PyMuPDF find_tables() detects it deterministically
    tx0, ty0 = 72.0, 180.0
    col_ws = [150.0, 140.0, 160.0]
    row_h = 28.0
    table_data = [
        ["Periudha", "Qyteti", "Mendimtari"],
        ["Lashtësia", "Efes", "Herakliti"],
        ["Rilindja", "Shkodër", "Marin Barleti"],
    ]
    total_w = sum(col_ws)
    for r_idx in range(len(table_data) + 1):
        y_line = ty0 + r_idx * row_h
        p7.draw_line((tx0, y_line), (tx0 + total_w, y_line), color=(0, 0, 0), width=0.8)
    x_cur = tx0
    for cw in col_ws + [0.0]:
        p7.draw_line((x_cur, ty0), (x_cur, ty0 + len(table_data) * row_h), color=(0, 0, 0), width=0.8)
        x_cur += cw
    for r_idx, row in enumerate(table_data):
        x_cur = tx0
        for c_idx, cell in enumerate(row):
            add_text(p7, x_cur + 8, ty0 + r_idx * row_h + 18, cell, size=10)
            x_cur += col_ws[c_idx]

    # Embedded raster figure diagram
    fig_png = _make_sample_diagram_png()
    p7.insert_image(pymupdf.Rect(95, 320, 500, 540), stream=fig_png)
    add_text(p7, 150, 562, "Figura 1: Skema e përpunimit kognitiv", size=10)
    add_text(p7, 290, 800, "7", size=9)

    # Page 8 — Prominent H1 Section V + Footnote 2
    p8 = doc.new_page(width=w, height=h)
    add_text(p8, 72, 50, "FILOZOFIA E QYTETIT TË VJETËR", size=9)
    add_text(p8, 72, 130, "V. Përfundimi", size=19)  # Prominent H1 triggers I–IV recovery!
    add_text(
        p8,
        72,
        180,
        "Përfundimi i studimit konfirmon rëndësinë e ruajtjes së tekstit origjinal²).",
        size=11,
    )
    p8.draw_line((72, 680), (240, 680), color=(0, 0, 0), width=0.75)
    add_text(p8, 72, 705, "²) Shih katalogun e botimeve klasike në Tiranë dhe Prishtinë.", size=9)
    add_text(p8, 290, 800, "8", size=9)

    doc.set_metadata({"title": "Microsoft Word - scan_raw", "author": "Administrator"})
    try:
        doc.subset_fonts()
    except Exception:
        pass
    doc.save(out_path, garbage=4, deflate=True)
    doc.close()
    return out_path


if __name__ == "__main__":
    p = build_fixture()
    print(f"Generated {p} ({p.stat().st_size} bytes)")
