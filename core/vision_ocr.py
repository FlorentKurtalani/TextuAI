"""Core Native Apple Vision OCR wrapper with automatic 90°/270° sideways-scan orientation fix."""

from __future__ import annotations

import io
import json
import os
import statistics
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from core.ir import normalize_text

VISION_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class VisionLine:
    text: str
    bbox: tuple[float, float, float, float]  # normalized 0..1 [x0, y0, x1, y1]
    confidence: float


def get_vision_binary() -> Path | None:
    """Resolve compiled native `vision_ocr` binary dynamically (zero hardcoded user paths)."""
    env_bin = os.environ.get("TEXTUAI_VISION_BIN")
    if env_bin:
        cand = Path(env_bin).expanduser()
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    repo_root = Path(__file__).resolve().parents[1]
    cand = repo_root / "native" / "bin" / "vision_ocr"
    if cand.is_file() and os.access(cand, os.X_OK):
        return cand
    return None


def is_vision_available() -> bool:
    return get_vision_binary() is not None


def _run_vision_raw(png_path: Path) -> list[VisionLine]:
    binary = get_vision_binary()
    if binary is None:
        raise RuntimeError("Native Apple Vision OCR binary (`native/bin/vision_ocr`) not found.")
    proc = subprocess.run(
        [str(binary), "--json", str(png_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=VISION_TIMEOUT_SECONDS,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"vision_ocr failed ({proc.returncode}): {(proc.stderr or '').strip()}")
    raw = proc.stdout.strip()
    if not raw.startswith("["):
        return []
    parsed = json.loads(raw)
    out: list[VisionLine] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        txt = normalize_text(str(item.get("text") or "")).strip()
        if not txt:
            continue
        bb = item.get("bbox")
        if isinstance(bb, list) and len(bb) == 4:
            box = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        else:
            box = (0.05, 0.10, 0.95, 0.12)
        out.append(VisionLine(text=txt, bbox=box, confidence=float(item.get("confidence", 1.0))))
    return out


def _looks_sideways(lines: list[VisionLine]) -> bool:
    """Detect 90°/270° rotated scans where Vision text boxes are taller than they are wide."""
    if len(lines) < 2:
        return False
    tall_boxes = 0
    for ln in lines:
        w = max(1e-4, ln.bbox[2] - ln.bbox[0])
        h = max(1e-4, ln.bbox[3] - ln.bbox[1])
        if h > w * 1.45 and len(ln.text) >= 6:
            tall_boxes += 1
    if tall_boxes / len(lines) >= 0.45:
        return True
    med_h = statistics.median(max(0.0, ln.bbox[3] - ln.bbox[1]) for ln in lines)
    return med_h > 0.18


def ocr_image_lines(image_input: Path | bytes) -> tuple[list[VisionLine], bool]:
    """Run native Apple Vision OCR on an image path or PNG/JPEG bytes.

    Automatically detects sideways 90°/270° scans and rotates upright before re-running Vision.
    Returns ``(lines, was_rotated_fix_applied)``.
    """
    tmp_path: Path | None = None
    try:
        if isinstance(image_input, (bytes, bytearray)):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(image_input)
                tmp_path = Path(tmp.name)
            target = tmp_path
            raw_bytes = bytes(image_input)
        else:
            target = Path(image_input)
            if not target.is_file():
                raise FileNotFoundError(target)
            raw_bytes = target.read_bytes()

        lines = _run_vision_raw(target)
        if not _looks_sideways(lines):
            return lines, False

        # Sideways scan detected: try 90° and 270° rotations and pick upright orientation with best confidence.
        best_lines = lines
        best_score = -1.0
        with Image.open(io.BytesIO(raw_bytes)) as img:
            upright_base = ImageOps.exif_transpose(img).convert("RGB")
            for angle in (90, 270):
                rotated = upright_base.rotate(angle, expand=True)
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as rtmp:
                    rpath = Path(rtmp.name)
                try:
                    rotated.save(rpath, format="PNG")
                    cand = _run_vision_raw(rpath)
                    if cand and not _looks_sideways(cand):
                        score = sum(ln.confidence * len(ln.text) for ln in cand)
                        if score > best_score:
                            best_score = score
                            best_lines = cand
                finally:
                    rpath.unlink(missing_ok=True)
        return best_lines, (best_lines is not lines)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


__all__ = [
    "VisionLine",
    "get_vision_binary",
    "is_vision_available",
    "ocr_image_lines",
]
