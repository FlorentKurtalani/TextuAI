"""Unified local OCR engine combining Apple MLX VLM and Apple Vision."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from backend.ir import normalize_text
from backend.ocr.mlx_ocr import MLXModelManager, model_manager
from backend.ocr.vision_ocr import is_vision_available, ocr_with_vision

logger = logging.getLogger(__name__)


class OCREngine:
    """Routes OCR requests across Apple MLX VLM and native Apple Vision."""

    def __init__(self, manager: MLXModelManager | None = None) -> None:
        self.manager = manager or model_manager

    def _mlx_ready(self) -> bool:
        return self.manager.is_mlx_available() and self.manager.is_model_downloaded(
            self.manager.active_model_id
        )

    def ocr_image(self, image_input: Path | bytes, mode: str = "auto") -> tuple[str, str]:
        """Extract UTF-8 NFC text from an image path or raw bytes.

        Args:
            image_input: Path to an image file or raw image bytes.
            mode: One of `"auto"`, `"mlx"`, `"vision"`, or `"off"`.

        Returns:
            Tuple `(extracted_text, engine_used)` where `engine_used` is
            `"mlx"`, `"vision"`, or `"none"`.
        """
        normalized_mode = (mode or "auto").strip().lower()

        if normalized_mode == "off":
            return "", "none"

        if normalized_mode == "vision":
            text = ocr_with_vision(image_input)
            return normalize_text(text), "vision"

        if normalized_mode == "mlx":
            if self._mlx_ready():
                try:
                    text = self.manager.ocr_image(image_input)
                    return normalize_text(text), "mlx"
                except Exception as exc:
                    if is_vision_available():
                        logger.warning(
                            "MLX OCR failed (%s); gracefully falling back to Apple Vision.", exc
                        )
                        text = ocr_with_vision(image_input)
                        return normalize_text(text), "vision"
                    raise
            logger.warning(
                "MLX OCR requested for model '%s', but model is not downloaded or MLX is unavailable; "
                "falling back to Apple Vision.",
                self.manager.active_model_id,
            )
            text = ocr_with_vision(image_input)
            return normalize_text(text), "vision"

        # Default: mode == "auto"
        if self._mlx_ready():
            try:
                text = self.manager.ocr_image(image_input)
                return normalize_text(text), "mlx"
            except Exception as exc:
                if is_vision_available():
                    logger.warning(
                        "Auto OCR MLX inference failed (%s); falling back to Apple Vision.", exc
                    )
                    text = ocr_with_vision(image_input)
                    return normalize_text(text), "vision"
                raise

        text = ocr_with_vision(image_input)
        return normalize_text(text), "vision"


_default_engine = OCREngine()


def ocr_image(image_input: Path | bytes, mode: str = "auto") -> tuple[str, str]:
    """Run unified OCR and return `(extracted_text, engine_used)`."""
    return _default_engine.ocr_image(image_input, mode=mode)


def make_ocr_callback(mode: str = "auto") -> tuple[Callable[[bytes], str], list[str]]:
    """Create an OCR callback suitable for document/PDF ingest pipelines.

    Returns `(callback, engines_used)` where `engines_used` records each distinct
    OCR backend invoked (e.g. `["mlx"]`, `["vision"]`).
    """
    engines_used: list[str] = []

    def _callback(image_bytes: bytes | Path) -> str:
        text, engine = ocr_image(image_bytes, mode=mode)
        if engine and engine != "none" and engine not in engines_used:
            engines_used.append(engine)
        return text

    return _callback, engines_used
