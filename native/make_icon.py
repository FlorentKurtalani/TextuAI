"""Generate razor-sharp macOS AppIcon.icns for TextuAI from the official vector SVG mark.

Renders the Distilled Typography open-book symbol (Obsidian #0B0B0D squircle, clean blank
monochrome left page #F5F5F7, 5 curved right-page accent lines in Blender Orange, Crimson,
Emerald, Cobalt, Slate — zero top bar) inside Apple's standard macOS Dock optical squircle
with subtle ambient shadow, downsampling cleanly via iconutil into all 16px..1024px slots.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "native" / "bin" / "AppIcon.icns"
DEFAULT_SVG = REPO_ROOT / "frontend" / "assets" / "logo-textuai-on-light.svg"

ICONSET_SPECS: tuple[tuple[str, int], ...] = (
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
)


def _render_svg_rgba(svg_path: Path, target_px: int) -> Image.Image:
    """Rasterize a square vector SVG cleanly via PyMuPDF with alpha transparency."""
    svg_bytes = svg_path.read_bytes()
    doc = pymupdf.open(stream=svg_bytes, filetype="svg")
    try:
        page = doc[0]
        scale = float(target_px) / max(float(page.rect.width), 1.0)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=True)
        return Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
    finally:
        doc.close()


def render_macos_dock_master(svg_path: Path = DEFAULT_SVG, size: int = 1024) -> Image.Image:
    """Compose the 1024x1024 macOS icon with Apple Big Sur+ optical Dock padding & soft shadow."""
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    # Apple HIG macOS app icon squircle occupies ~824x824 centered inside 1024x1024 canvas
    inner_px = int(round(size * 0.865))
    offset = (size - inner_px) // 2

    # Soft macOS ambient dock shadow beneath the squircle
    shadow_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer)
    pad = offset + int(round(inner_px * (32.0 / 1024.0)))
    sq_w = inner_px - 2 * int(round(inner_px * (32.0 / 1024.0)))
    rx = int(round(sq_w * (224.0 / 960.0)))
    sdraw.rounded_rectangle(
        (pad, pad + 14, pad + sq_w, pad + sq_w + 14),
        radius=rx,
        fill=(0, 0, 0, 110),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=22))
    canvas.alpha_composite(shadow_layer)

    # Vector-rendered squircle + open-book mark at 2x supersampling for crisp edges
    mark_hi = _render_svg_rgba(svg_path, inner_px * 2)
    mark = mark_hi.resize((inner_px, inner_px), Image.Resampling.LANCZOS)
    canvas.alpha_composite(mark, (offset, offset))
    return canvas


def build_icns(output_path: Path, svg_path: Path = DEFAULT_SVG) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    master = render_macos_dock_master(svg_path, size=1024)

    tmp_dir = Path(tempfile.mkdtemp(prefix="textuai_icon_"))
    iconset_dir = tmp_dir / "AppIcon.iconset"
    iconset_dir.mkdir(parents=True, exist_ok=True)
    try:
        for filename, px in ICONSET_SPECS:
            resized = master if px == 1024 else master.resize((px, px), Image.Resampling.LANCZOS)
            resized.save(iconset_dir / filename, format="PNG")

        subprocess.run(
            ["/usr/bin/iconutil", "-c", "icns", str(iconset_dir), "-o", str(output_path)],
            check=True,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return output_path


def main() -> None:
    out = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else DEFAULT_OUT
    build_icns(out)
    print(f"Generated macOS icon: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
