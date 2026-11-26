"""Apple Vision OCR wrapper invoking the compiled native Swift CLI (`vision_ocr`)."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from backend.ir import normalize_text

VISION_TIMEOUT_SECONDS = 30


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
