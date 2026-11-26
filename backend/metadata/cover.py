"""Minimalist Swiss / Dieter Rams Braun Editorial Book Cover Generator.

Generates crisp 1600×2560 (Kindle 1:1.6 high-res editorial ratio) typographic book covers
with native macOS Unicode fonts that strictly preserve Albanian diacritics (ë, ç, Ë, Ç).
Zero clipart, zero gradients, zero visual clutter.
"""

from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from backend.ir import normalize_text

BRAND_ACCENTS: tuple[str, ...] = ("#EA7600", "#E53935", "#10B981", "#3B82F6", "#8E8E93")
COVER_WIDTH = 1600
COVER_HEIGHT = 2560

_TITLE_FONT_CANDIDATES: tuple[str, ...] = (
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/NewYork.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)

_AUTHOR_FONT_CANDIDATES: tuple[str, ...] = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)


def _hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in candidates:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _pick_accent_color(title: str, accent_index: int | None) -> str:
    if accent_index is not None:
        return BRAND_ACCENTS[accent_index % len(BRAND_ACCENTS)]
    key = normalize_text(title).strip().casefold().encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return BRAND_ACCENTS[digest[0] % len(BRAND_ACCENTS)]


def _measure_text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    tracking: int = 0,
) -> float:
    if not text:
        return 0.0
    if tracking <= 0:
        bbox = draw.textbbox((0, 0), text, font=font)
        return float(bbox[2] - bbox[0])
    total = 0.0
    for idx, ch in enumerate(text):
        total += float(draw.textlength(ch, font=font))
        if idx < len(text) - 1:
            total += tracking
    return total


def _draw_tracked_centered(
    draw: ImageDraw.ImageDraw,
    text: str,
    cx: float,
    y: float,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    tracking: int = 0,
) -> float:
    """Draw horizontally centered text with optional letter-spacing; returns total width."""
    if not text:
        return 0.0
    width = _measure_text_width(draw, text, font=font, tracking=tracking)
    x = cx - (width / 2.0)
    if tracking <= 0:
        draw.text((x, y), text, font=font, fill=fill)
        return width

    cursor = x
    for idx, ch in enumerate(text):
        draw.text((cursor, y), ch, font=font, fill=fill)
        cursor += float(draw.textlength(ch, font=font))
        if idx < len(text) - 1:
            cursor += tracking
    return width


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    tracking: int = 0,
) -> list[str]:
    """Word-wrap text cleanly to fit within `max_width` pixels, breaking ultra-long words safely."""
    words = text.split()
    if not words:
        return []

    lines: list[str] = []
    current = ""

    def _split_long_word(word: str) -> list[str]:
        chunks: list[str] = []
        part = ""
        for ch in word:
            trial = part + ch
            if part and _measure_text_width(draw, trial, font=font, tracking=tracking) > max_width:
                chunks.append(part)
                part = ch
            else:
                part = trial
        if part:
            chunks.append(part)
        return chunks

    for word in words:
        trial = f"{current} {word}".strip() if current else word
        if _measure_text_width(draw, trial, font=font, tracking=tracking) <= max_width:
            current = trial
            continue

        if current:
            lines.append(current)
            current = ""

        if _measure_text_width(draw, word, font=font, tracking=tracking) <= max_width:
            current = word
        else:
            split_chunks = _split_long_word(word)
            lines.extend(split_chunks[:-1])
            current = split_chunks[-1]

    if current:
        lines.append(current)
    return lines


def _fit_title_layout(
    draw: ImageDraw.ImageDraw,
    title: str,
    max_width: int = 1240,
    max_height: int = 780,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, list[str], int]:
    """Select an editorial title font size (112px down to 64px) and wrapped lines."""
    candidate_sizes = (112, 104, 96, 88, 80, 72, 64)
    chosen_font = _load_font(_TITLE_FONT_CANDIDATES, candidate_sizes[-1])
    chosen_lines: list[str] = [title]
    chosen_size = candidate_sizes[-1]

    for size in candidate_sizes:
        font = _load_font(_TITLE_FONT_CANDIDATES, size)
        lines = _wrap_text(draw, title, font=font, max_width=max_width)
        line_height = round(size * 1.24)
        total_height = len(lines) * line_height
        max_allowed_lines = 5 if size >= 88 else 7
        if len(lines) <= max_allowed_lines and total_height <= max_height:
            chosen_font = font
            chosen_lines = lines
            chosen_size = size
            break
        chosen_font = font
        chosen_lines = lines
        chosen_size = size

    # Gracefully clamp extremely long titles so they stay inside the Swiss grid.
    max_lines = 7
    if len(chosen_lines) > max_lines:
        kept = chosen_lines[:max_lines]
        last = kept[-1].rstrip(" .,;:-–—")
        while last and _measure_text_width(draw, f"{last}…", font=chosen_font) > max_width:
            last = last[:-1].rstrip()
        kept[-1] = f"{last}…" if last else "…"
        chosen_lines = kept

    return chosen_font, chosen_lines, chosen_size


def _draw_minimal_book_glyph(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    stroke: tuple[int, int, int, int],
) -> None:
    """Draw a minimalist geometric 2-page hairline book mark (pure Swiss geometry)."""
    page_w = 24
    page_h = 32
    top = cy - page_h // 2
    bottom = cy + page_h // 2
    # Left page & right page sharing a single clean central spine.
    draw.rectangle((cx - page_w, top, cx, bottom), outline=stroke, width=2)
    draw.rectangle((cx, top, cx + page_w, bottom), outline=stroke, width=2)


def generate_minimal_cover(
    title: str,
    author: str = "",
    *,
    theme: str = "dark",
    accent_index: int | None = None,
    output_format: str = "png",
) -> bytes:
    """Generate a minimalist Swiss/Braun typographic book cover (`1600×2560`) as raw bytes."""
    clean_title = " ".join(normalize_text(title).split()).strip() or "Untitled"
    clean_author = " ".join(normalize_text(author).split()).strip()
    theme_norm = normalize_text(theme or "dark").strip().lower()
    is_light = theme_norm == "light"

    if is_light:
        canvas_rgba = _hex_to_rgba("#F5F5F7", 255)
        title_rgba = _hex_to_rgba("#0B0B0D", 255)
        author_rgba = _hex_to_rgba("#636369", 255)
        hairline_rgba = (11, 11, 13, 31)  # rgba(11, 11, 13, 0.12)
        colophon_rgba = (11, 11, 13, 102)  # calm muted 40% ink
    else:
        canvas_rgba = _hex_to_rgba("#0B0B0D", 255)
        title_rgba = _hex_to_rgba("#F5F5F7", 255)
        author_rgba = _hex_to_rgba("#8E8E93", 255)
        hairline_rgba = (245, 245, 247, 31)  # rgba(245, 245, 247, 0.12)
        colophon_rgba = (245, 245, 247, 96)  # calm muted 38% ink

    accent_hex = _pick_accent_color(clean_title, accent_index)
    accent_rgba = _hex_to_rgba(accent_hex, 255)

    base = Image.new("RGBA", (COVER_WIDTH, COVER_HEIGHT), canvas_rgba)
    overlay = Image.new("RGBA", (COVER_WIDTH, COVER_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    cx = COVER_WIDTH // 2
    grid_left = 180
    grid_right = COVER_WIDTH - 180
    max_text_width = grid_right - grid_left  # 1240px

    # Outer editorial 1px hairline frame.
    frame_margin = 92
    draw.rectangle(
        (frame_margin, frame_margin, COVER_WIDTH - frame_margin, COVER_HEIGHT - frame_margin),
        outline=hairline_rgba,
        width=1,
    )

    # Top Zone: Uppercase letter-spaced AUTHOR NAME near y ≈ 310.
    accent_bar_y = 350
    if clean_author:
        author_upper = normalize_text(clean_author.upper())
        author_size = 34
        author_tracking = 9
        author_font = _load_font(_AUTHOR_FONT_CANDIDATES, author_size)
        author_lines = _wrap_text(
            draw, author_upper, font=author_font, max_width=max_text_width, tracking=author_tracking
        )
        if len(author_lines) > 2:
            author_size = 28
            author_tracking = 6
            author_font = _load_font(_AUTHOR_FONT_CANDIDATES, author_size)
            author_lines = _wrap_text(
                draw, author_upper, font=author_font, max_width=max_text_width, tracking=author_tracking
            )[:2]

        author_y = 310
        author_line_h = round(author_size * 1.45)
        for idx, line in enumerate(author_lines):
            _draw_tracked_centered(
                draw,
                line,
                cx=cx,
                y=author_y + idx * author_line_h,
                font=author_font,
                fill=author_rgba,
                tracking=author_tracking,
            )
        accent_bar_y = author_y + len(author_lines) * author_line_h + 54

    # Single razor-thin horizontal Braun accent bar (220×10).
    bar_w = 220
    bar_h = 10
    bar_x0 = cx - bar_w // 2
    draw.rectangle((bar_x0, accent_bar_y, bar_x0 + bar_w, accent_bar_y + bar_h), fill=accent_rgba)

    # Middle Zone: Editorial Book Title optically centered around y ≈ 980..1580.
    title_font, title_lines, title_size = _fit_title_layout(
        draw, clean_title, max_width=max_text_width, max_height=780
    )
    title_line_h = round(title_size * 1.24)
    total_title_h = len(title_lines) * title_line_h
    optical_center_y = 1260
    title_start_y = max(accent_bar_y + 180, optical_center_y - (total_title_h // 2))

    for idx, line in enumerate(title_lines):
        line_y = title_start_y + idx * title_line_h
        _draw_tracked_centered(
            draw,
            line,
            cx=cx,
            y=line_y,
            font=title_font,
            fill=title_rgba,
            tracking=0,
        )

    # Bottom Zone: Subtle hairline rule + geometric 2-page glyph + calm colophon (y ≈ 2280).
    bottom_rule_y = 2180
    draw.line((grid_left, bottom_rule_y, grid_right, bottom_rule_y), fill=hairline_rgba, width=1)
    _draw_minimal_book_glyph(draw, cx=cx, cy=2258, stroke=colophon_rgba)

    colophon_font = _load_font(_AUTHOR_FONT_CANDIDATES, 20)
    _draw_tracked_centered(
        draw,
        "TEXTUAI EDITION",
        cx=cx,
        y=2302,
        font=colophon_font,
        fill=colophon_rgba,
        tracking=8,
    )

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    buf = io.BytesIO()
    fmt_norm = normalize_text(output_format or "png").strip().lower()
    if fmt_norm in ("jpg", "jpeg"):
        composed.save(buf, format="JPEG", quality=92, optimize=True)
    else:
        composed.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def generate_cover_thumbnail_data_url(cover_bytes: bytes, width: int = 160) -> str:
    """Resize cover bytes cleanly with LANCZOS and return a PNG data URL for instant UI preview."""
    target_w = max(16, int(width))
    with Image.open(io.BytesIO(cover_bytes)) as img:
        aspect = img.height / max(1, img.width)
        target_h = max(16, round(target_w * aspect))
        resized = img.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, format="PNG", optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
