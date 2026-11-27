"""Apple Vision OCR wrapper invoking the compiled native Swift CLI (`vision_ocr`)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from backend.ir import normalize_text

VISION_TIMEOUT_SECONDS = 90


def get_vision_binary_path() -> Path | None:
    """Resolve the compiled `vision_ocr` binary path.

    Checks `TEXTUAI_VISION_BIN` first (used by packaged `.app` bundles),
    then falls back to `<repo_root>/native/bin/vision_ocr`.
    """
    env_override = os.environ.get("TEXTUAI_VISION_BIN")
    if env_override:
        candidate = Path(env_override).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / "native" / "bin" / "vision_ocr"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate
    return None


def is_vision_available() -> bool:
    """Return True if the compiled Apple Vision OCR CLI binary is available and executable."""
    return get_vision_binary_path() is not None


def ocr_with_vision(image_input: Path | bytes) -> str:
    """Run Apple Vision OCR on an image file path or raw image bytes.

    Supports PNG, JPEG, HEIC, TIFF, WebP natively via macOS ImageIO + Vision.
    Returns UTF-8 NFC normalized text.
    """
    binary = get_vision_binary_path()
    if binary is None:
        raise RuntimeError(
            "Apple Vision OCR binary not found. Expected `native/bin/vision_ocr` or TEXTUAI_VISION_BIN."
        )

    temp_path: Path | None = None
    try:
        if isinstance(image_input, (bytes, bytearray)):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(image_input)
                temp_path = Path(tmp.name)
            target_path = temp_path
        else:
            target_path = Path(image_input)
            if not target_path.is_file():
                raise FileNotFoundError(f"Image file not found: {target_path}")

        proc = subprocess.run(
            [str(binary), str(target_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=VISION_TIMEOUT_SECONDS,
            check=False,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"Apple Vision OCR failed: {err_msg}")

        return normalize_text(proc.stdout).strip()
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def ocr_with_vision_boxes(image_input: Path | bytes) -> list[dict[str, Any]]:
    """Run Apple Vision OCR and return per-line text, normalized top-down bbox, and confidence.

    Each item has keys: `text` (str), `bbox` ([x0, y0, x1, y1] in 0..1), `confidence` (float).
    Falls back cleanly to plain-text lines if an older binary lacks `--json`.
    """
    binary = get_vision_binary_path()
    if binary is None:
        raise RuntimeError(
            "Apple Vision OCR binary not found. Expected `native/bin/vision_ocr` or TEXTUAI_VISION_BIN."
        )

    temp_path: Path | None = None
    try:
        if isinstance(image_input, (bytes, bytearray)):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(image_input)
                temp_path = Path(tmp.name)
            target_path = temp_path
        else:
            target_path = Path(image_input)
            if not target_path.is_file():
                raise FileNotFoundError(f"Image file not found: {target_path}")

        proc = subprocess.run(
            [str(binary), "--json", str(target_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=VISION_TIMEOUT_SECONDS,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip().startswith("["):
            parsed = json.loads(proc.stdout)
            out: list[dict[str, Any]] = []
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                txt = normalize_text(str(item.get("text") or "")).strip()
                if not txt:
                    continue
                bbox = item.get("bbox")
                if not (isinstance(bbox, list) and len(bbox) == 4):
                    bbox = [0.0, 0.0, 1.0, 1.0]
                out.append(
                    {
                        "text": txt,
                        "bbox": [float(v) for v in bbox],
                        "confidence": float(item.get("confidence", 1.0)),
                    }
                )
            return out

        # Fallback for plain-text output
        plain = ocr_with_vision(target_path)
        lines = [ln.strip() for ln in plain.splitlines() if ln.strip()]
        n = max(1, len(lines))
        return [
            {
                "text": ln,
                "bbox": [0.05, idx / n, 0.95, (idx + 0.9) / n],
                "confidence": 1.0,
            }
            for idx, ln in enumerate(lines)
        ]
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
