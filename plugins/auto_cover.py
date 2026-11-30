"""Phase 2 Plugin — Swiss/Braun Minimalist Auto Cover Generator (`plugins/auto_cover.py`).

Generates a crisp Obsidian (`#0B0B0D`) or Porcelain (`#F7F7F8`) book cover with `#EA7600`
hairline accent rule and stores PNG bytes + thumbnail data URL in `doc.extensions["auto_cover"]`.
"""

from __future__ import annotations

import base64
import io
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from core.ir import DocumentIR, normalize_text

_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNS.ttf",
)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_minimal_cover(title: str, author: str = "", *, theme: str = "dark") -> bytes:
    """Render a 1200×1800 Swiss/Braun minimalist cover PNG (strict UTF-8 Albanian ë/ç safe)."""
    w, h = 1200, 1800
    is_light = (theme or "dark").strip().lower() == "light"
    bg = (247, 247, 248) if is_light else (11, 11, 13)
    ink = (17, 17, 19) if is_light else (245, 245, 247)
    ink2 = (110, 110, 115) if is_light else (161, 161, 166)
    accent = (234, 118, 0)
    hairline = (210, 210, 215) if is_light else (42, 42, 48)

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Hairline outer frame + Braun #EA7600 signal rule
    draw.rectangle((72, 72, w - 72, h - 72), outline=hairline, width=2)
    draw.rectangle((120, 260, 240, 268), fill=accent)

    title_font = _load_font(76)
    author_font = _load_font(42)

    clean_title = normalize_text(title or "Untitled").strip()
    wrapped = textwrap.wrap(clean_title, width=20)[:6]
    y = 330
    for line in wrapped:
        draw.text((120, y), line, fill=ink, font=title_font)
        y += 96

    clean_author = normalize_text(author or "").strip()
    if clean_author:
        draw.line((120, h - 250, w - 120, h - 250), fill=hairline, width=2)
        draw.text((120, h - 210), clean_author, fill=ink2, font=author_font)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


class AutoCoverPlugin:
    id = "auto_cover"
    name = "Swiss/Braun Auto Cover"
    hook = "post_clean"

    def is_available(self) -> bool:
        return True

    def transform(self, doc: DocumentIR, config: dict[str, Any]) -> DocumentIR:
        theme = str(config.get("theme") or "dark")
        title = doc.metadata.title or Path(doc.metadata.source_filename or "Document").stem
        author = doc.metadata.author or ""
        png_bytes = render_minimal_cover(title, author, theme=theme)

        with Image.open(io.BytesIO(png_bytes)) as im:
            im.thumbnail((160, 240))
            tbuf = io.BytesIO()
            im.save(tbuf, format="PNG", optimize=True)
            thumb_b64 = base64.b64encode(tbuf.getvalue()).decode("ascii")

        doc.extensions["auto_cover"] = {
            "cover_bytes": png_bytes,
            "theme": theme,
            "thumbnail_data_url": f"data:image/png;base64,{thumb_b64}",
        }
        return doc


__all__ = ["AutoCoverPlugin", "render_minimal_cover"]
