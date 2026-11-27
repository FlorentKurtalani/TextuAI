"""Unified local OCR engine combining Apple MLX VLM and Apple Vision."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path

from backend.ir import ConversionCancelled, normalize_text
from backend.ocr.mlx_ocr import MLXModelManager, PER_PAGE_TIMEOUT_SECONDS, model_manager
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

    def ocr_image(
        self,
        image_input: Path | bytes,
        mode: str = "auto",
        *,
        cancel_event: threading.Event | None = None,
        timeout_seconds: float = PER_PAGE_TIMEOUT_SECONDS,
    ) -> tuple[str, str]:
        """Extract UTF-8 NFC text from an image path or raw bytes.

        Returns `(extracted_text, engine_used)` where `engine_used` is
        `"mlx"`, `"vision"`, `"vision_fallback"`, or `"none"`.
        """
        if cancel_event is not None and cancel_event.is_set():
            raise ConversionCancelled("Conversion cancelled by user.")

        normalized_mode = (mode or "auto").strip().lower()

        if normalized_mode == "off":
            return "", "none"

        if normalized_mode == "vision":
            text = ocr_with_vision(image_input)
            return normalize_text(text), "vision"

        if normalized_mode in ("mlx", "auto"):
            if self._mlx_ready():
                try:
                    text = self.manager.ocr_image(
                        image_input,
                        timeout_seconds=timeout_seconds,
                        cancel_event=cancel_event,
                    )
                    return normalize_text(text), "mlx"
                except ConversionCancelled:
                    raise
                except Exception as exc:
                    if cancel_event is not None and cancel_event.is_set():
                        raise ConversionCancelled("Conversion cancelled by user.") from exc
                    if is_vision_available():
                        logger.warning(
                            "MLX OCR page fallback (%s); switching to Apple Vision for this page.",
                            exc,
                        )
                        text = ocr_with_vision(image_input)
                        return normalize_text(text), "vision_fallback"
                    raise
            if normalized_mode == "mlx":
                logger.warning(
                    "MLX OCR requested for model '%s', but model is not downloaded or MLX is unavailable; "
                    "falling back to Apple Vision.",
                    self.manager.active_model_id,
                )
            text = ocr_with_vision(image_input)
            return normalize_text(text), "vision"

        text = ocr_with_vision(image_input)
        return normalize_text(text), "vision"


_default_engine = OCREngine()


def ocr_image(
    image_input: Path | bytes,
    mode: str = "auto",
    *,
    cancel_event: threading.Event | None = None,
    timeout_seconds: float = PER_PAGE_TIMEOUT_SECONDS,
) -> tuple[str, str]:
    """Run unified OCR and return `(extracted_text, engine_used)`."""
    text, engine = _default_engine.ocr_image(
        image_input,
        mode=mode,
        cancel_event=cancel_event,
        timeout_seconds=timeout_seconds,
    )
    if engine == "vision_fallback":
        return text, "vision"
    return text, engine


def make_ocr_callback(
    mode: str = "auto",
    *,
    cancel_event: threading.Event | None = None,
    timeout_seconds: float = PER_PAGE_TIMEOUT_SECONDS,
    fallback_counter: list[int] | None = None,
) -> tuple[Callable[[bytes], str], list[str]]:
    """Create an OCR callback suitable for document/PDF ingest pipelines.

    Returns `(callback, engines_used)` where `engines_used` records each distinct
    OCR backend invoked (e.g. `["mlx"]`, `["vision"]`).
    """
    engines_used: list[str] = []

    def _callback(image_bytes: bytes | Path) -> str:
        text, raw_engine = _default_engine.ocr_image(
            image_bytes,
            mode=mode,
            cancel_event=cancel_event,
            timeout_seconds=timeout_seconds,
        )
        engine = "vision" if raw_engine == "vision_fallback" else raw_engine
        if raw_engine == "vision_fallback" and fallback_counter is not None:
            fallback_counter.append(1)
        if engine and engine != "none" and engine not in engines_used:
            engines_used.append(engine)
        return text

    return _callback, engines_used
