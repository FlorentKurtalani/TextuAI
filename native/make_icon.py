"""Generate the minimalist macOS TextuAI.icns app icon.

Design ("Steve Jobs in 2030"):
- Deep obsidian continuous-curvature squircle (#0D0D11) with subtle radial
  studio highlight (#1A1A22) and crisp 1px inner titanium hairline rim.
- Centered ultra-minimal architectural 'T' + balanced typographic text lines
  in luminous alabaster (#F5F5F7) with subtle optical drop shadow.
- Renders a 1024x1024 master PNG, downsamples cleanly with LANCZOS into all
  macOS .iconset sizes (16, 32, 64, 128, 256, 512, 1024 across 1x and 2x),
  and compiles the .icns bundle via /usr/bin/iconutil.
"""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

# macOS iconutil exact required entries covering 16, 32, 64, 128, 256, 512, 1024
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


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if value < lo else (hi if value > hi else value)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge0 == edge1:
        return 0.0 if x < edge0 else 1.0
    t = _clamp((x - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def _build_squircle_masks(
    size: int = 1024,
    pad: float = 100.0,
    exponent: float = 5.0,
) -> tuple[Image.Image, Image.Image]:
    """Build antialiased continuous-curvature squircle fill and 1px inner rim masks."""
    half = size // 2
    radius = (size - 2.0 * pad) / 2.0
    inv_r = 1.0 / radius
    inv_exp = 1.0 / exponent

    # Pixel transition width in normalized superellipse radius units
    aa_w = 1.25 / radius
    rim_outer = 1.0 - 0.55 / radius
    rim_inner = 1.0 - 2.35 / radius
    rim_aa = 0.85 / radius

    # Precompute |d / radius|^exponent for one quadrant (512 elements)
    coords = [((i + 0.5) * inv_r) ** exponent for i in range(half)]

    fill_q = bytearray(half * half)
    rim_q = bytearray(half * half)

    for y in range(half):
        py = coords[y]
        row_offset = y * half
        for x in range(half):
            d_pow = coords[x] + py
            if d_pow <= 0.0:
                fill_q[row_offset + x] = 255
                continue
            r = d_pow ** inv_exp
            if r < rim_inner - rim_aa:
                fill_q[row_offset + x] = 255
                continue
            if r > 1.0 + aa_w:
                continue

            # Outer antialiased squircle edge
            fill_a = 1.0 - _smoothstep(1.0 - aa_w, 1.0 + aa_w, r)
            fill_q[row_offset + x] = int(round(fill_a * 255.0))

            # Crisp 1px inner titanium rim
            in_edge = _smoothstep(rim_inner - rim_aa, rim_inner + rim_aa, r)
            out_edge = 1.0 - _smoothstep(rim_outer - rim_aa, rim_outer + rim_aa, r)
            rim_a = _clamp(in_edge * out_edge)
            rim_q[row_offset + x] = int(round(rim_a * 255.0))

    def _mirror_quadrant(buf: bytearray) -> Image.Image:
        br = Image.frombytes("L", (half, half), bytes(buf))
        bl = br.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        tr = br.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        tl = tr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        full = Image.new("L", (size, size), 0)
        full.paste(tl, (0, 0))
        full.paste(tr, (half, 0))
        full.paste(bl, (0, half))
        full.paste(br, (half, half))
        return full

    return _mirror_quadrant(fill_q), _mirror_quadrant(rim_q)


def _build_obsidian_surface(size: int = 1024) -> Image.Image:
    """Create deep obsidian (#0D0D11) studio surface with radial highlight (#1A1A22)."""
    # Compute smooth radial studio gradient at 256x256 and bicubic-upscale to 1024x1024
    gsize = 256
    cx = gsize * 0.50
    cy = gsize * 0.34
    max_dist = gsize * 0.62

    # Base obsidian: #0D0D11 (13, 13, 17)
    # Studio highlight: #1A1A22 (26, 26, 34)
    # Subtle lower vignette: #09090C (9, 9, 12)
    pixels = bytearray(gsize * gsize * 3)
    idx = 0
    for y in range(gsize):
        dy = y - cy
        dy2 = dy * dy
        v_frac = y / float(gsize - 1)
        for x in range(gsize):
            dx = x - cx
            dist = math.sqrt(dx * dx + dy2)
            glow = _clamp(1.0 - dist / max_dist)
            glow = glow * glow * (3.0 - 2.0 * glow)  # smooth radial falloff

            # Subtle vertical darkening toward bottom edge
            bottom_shade = _clamp((v_frac - 0.55) / 0.45)

            r = 13.0 + (26.0 - 13.0) * glow - 4.0 * bottom_shade
            g = 13.0 + (26.0 - 13.0) * glow - 4.0 * bottom_shade
            b = 17.0 + (34.0 - 17.0) * glow - 5.0 * bottom_shade

            pixels[idx] = int(_clamp(r, 0.0, 255.0))
            pixels[idx + 1] = int(_clamp(g, 0.0, 255.0))
            pixels[idx + 2] = int(_clamp(b, 0.0, 255.0))
            idx += 3

    grad = Image.frombytes("RGB", (gsize, gsize), bytes(pixels))
    return grad.resize((size, size), Image.Resampling.BICUBIC).convert("RGBA")


def _build_rim_layer(rim_mask: Image.Image) -> Image.Image:
    """Apply directional studio titanium highlight along the 1px inner hairline rim."""
    size = rim_mask.size[0]
    # Vertical alpha modulation: brighter specular top edge, subtle lower edge
    v_grad = Image.new("L", (1, size))
    v_pix = []
    for y in range(size):
        t = y / float(size - 1)
        # Top ~0.24 opacity -> mid ~0.11 -> bottom ~0.07
        if t < 0.35:
            a = 0.24 - (0.24 - 0.11) * (t / 0.35)
        else:
            a = 0.11 - (0.11 - 0.07) * ((t - 0.35) / 0.65)
        v_pix.append(int(round(_clamp(a) * 255.0)))
    v_grad.putdata(v_pix)
    v_grad = v_grad.resize((size, size), Image.Resampling.BILINEAR)

    rim_alpha = ImageChops.multiply(rim_mask, v_grad)
    rim_layer = Image.new("RGBA", (size, size), (240, 240, 248, 255))
    rim_layer.putalpha(rim_alpha)
    return rim_layer


def _build_monogram_layer(size: int = 1024) -> Image.Image:
    """Render 2x-supersampled luminous alabaster (#F5F5F7) T + clean-text monogram."""
    scale = 2
    hi = size * scale

    def s(v: float) -> int:
        return int(round(v * scale))

    # Primary geometric 'T' mask
    t_mask = Image.new("L", (hi, hi), 0)
    td = ImageDraw.Draw(t_mask)

    # Top crossbar: sleek architectural proportion
    td.rounded_rectangle(
        [s(290), s(282), s(734), s(350)],
        radius=s(18),
        fill=255,
    )
    # Centered vertical stem seamlessly joined beneath crossbar
    td.rounded_rectangle(
        [s(476), s(324), s(548), s(748)],
        radius=s(18),
        fill=255,
    )

    # Subtle balanced typographic text lines flanking the stem (clean pages motif)
    lines_mask = Image.new("L", (hi, hi), 0)
    ld = ImageDraw.Draw(lines_mask)

    # Row 1: crisp symmetric lines
    ld.rounded_rectangle([s(290), s(442), s(422), s(476)], radius=s(12), fill=96)
    ld.rounded_rectangle([s(602), s(442), s(734), s(476)], radius=s(12), fill=96)

    # Row 2: slightly softer mid-page lines
    ld.rounded_rectangle([s(290), s(532), s(422), s(566)], radius=s(12), fill=72)
    ld.rounded_rectangle([s(602), s(532), s(734), s(566)], radius=s(12), fill=72)

    # Row 3: subtle indented paragraph cadence
    ld.rounded_rectangle([s(324), s(622), s(422), s(656)], radius=s(12), fill=50)
    ld.rounded_rectangle([s(602), s(622), s(700), s(656)], radius=s(12), fill=50)

    # Downsample masks cleanly with LANCZOS for subpixel crispness
    t_mask_1x = t_mask.resize((size, size), Image.Resampling.LANCZOS)
    lines_mask_1x = lines_mask.resize((size, size), Image.Resampling.LANCZOS)

    # Luminous alabaster gradient (#FFFFFF top -> #F5F5F7 mid -> #E2E2EA bottom)
    alabaster = Image.new("RGBA", (1, size))
    al_pix = []
    for y in range(size):
        t = _clamp((y - 280.0) / 470.0)
        r = int(round(252.0 - 20.0 * t))
        g = int(round(252.0 - 20.0 * t))
        b = int(round(255.0 - 15.0 * t))
        al_pix.append((r, g, b, 255))
    alabaster.putdata(al_pix)
    alabaster = alabaster.resize((size, size), Image.Resampling.BILINEAR)

    # Composite layer with subtle optical drop shadow
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    # Optical drop shadow behind T glyph
    shadow_alpha = t_mask_1x.filter(ImageFilter.GaussianBlur(radius=18))
    shadow_alpha = shadow_alpha.point(lambda p: int(p * 0.56))
    shadow = Image.new("RGBA", (size, size), (0, 0, 0, 255))
    shadow.putalpha(shadow_alpha)
    layer.alpha_composite(shadow, dest=(0, 14))

    # Subtle ambient glow behind T for luminous presence on obsidian
    glow_alpha = t_mask_1x.filter(ImageFilter.GaussianBlur(radius=28))
    glow_alpha = glow_alpha.point(lambda p: int(p * 0.08))
    glow = Image.new("RGBA", (size, size), (245, 245, 247, 255))
    glow.putalpha(glow_alpha)
    layer.alpha_composite(glow)

    # Secondary text-flow bars
    lines_layer = Image.new("RGBA", (size, size), (245, 245, 247, 255))
    lines_layer.putalpha(lines_mask_1x)
    layer.alpha_composite(lines_layer)

    # Luminous alabaster 'T'
    t_layer = alabaster.copy()
    t_layer.putalpha(t_mask_1x)
    layer.alpha_composite(t_layer)

    return layer


def render_master_icon(size: int = 1024) -> Image.Image:
    """Render the 1024x1024 RGBA master TextuAI macOS app icon."""
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    fill_mask, rim_mask = _build_squircle_masks(size=size, pad=100.0, exponent=5.0)

    # Subtle outer macOS dock shadow
    outer_shadow_alpha = fill_mask.filter(ImageFilter.GaussianBlur(radius=24))
    outer_shadow_alpha = outer_shadow_alpha.point(lambda p: int(p * 0.42))
    outer_shadow = Image.new("RGBA", (size, size), (0, 0, 0, 255))
    outer_shadow.putalpha(outer_shadow_alpha)
    canvas.alpha_composite(outer_shadow, dest=(0, 14))

    # Obsidian radial studio body clipped to squircle
    obsidian = _build_obsidian_surface(size=size)
    obsidian.putalpha(fill_mask)
    canvas.alpha_composite(obsidian)

    # Crisp 1px inner titanium hairline rim
    rim = _build_rim_layer(rim_mask)
    canvas.alpha_composite(rim)

    # Centered architectural 'T' + clean text monogram
    monogram = _build_monogram_layer(size=size)
    canvas.alpha_composite(monogram)

    return canvas


def build_icns(output_path: Path) -> Path:
    """Generate all .iconset PNGs and compile them into a macOS .icns file."""
    output_path = Path(unicodedata.normalize("NFC", str(output_path))).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    master = render_master_icon(size=1024)

    with tempfile.TemporaryDirectory(prefix="textuai_icon_") as tmp_dir:
        iconset_dir = Path(tmp_dir) / "TextuAI.iconset"
        iconset_dir.mkdir(parents=True, exist_ok=True)

        for filename, px in ICONSET_SPECS:
            resized = master if px == 1024 else master.resize((px, px), Image.Resampling.LANCZOS)
            resized.save(iconset_dir / filename, format="PNG", optimize=True)

        subprocess.run(
            ["/usr/bin/iconutil", "-c", "icns", str(iconset_dir), "-o", str(output_path)],
            check=True,
            capture_output=True,
            text=True,
        )

    return output_path


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args:
        target = Path(args[0])
    else:
        repo_dir = Path(__file__).resolve().parent.parent
        target = repo_dir / "native" / "bin" / "TextuAI.icns"

    out = build_icns(target)
    print(f"Generated macOS icon: {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
