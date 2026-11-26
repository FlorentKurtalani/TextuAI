"""Local AI OCR Engine (Apple MLX VLM + Native Apple Vision) for TextuAI."""

from __future__ import annotations

from backend.ocr.engine import OCREngine, make_ocr_callback, ocr_image
from backend.ocr.mlx_ocr import MODEL_CATALOG, MLXModelManager, model_manager
from backend.ocr.vision_ocr import get_vision_binary_path, is_vision_available, ocr_with_vision

__all__ = [
    "MODEL_CATALOG",
    "MLXModelManager",
    "OCREngine",
    "get_vision_binary_path",
    "is_vision_available",
    "make_ocr_callback",
    "model_manager",
    "ocr_image",
    "ocr_with_vision",
]
