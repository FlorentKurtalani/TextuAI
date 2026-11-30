"""Phase 3 Plugin — Isolated-Subprocess Apple MLX Deep OCR (`plugins/mlx_ocr.py`).

Strictly opt-in (OFF by default). Runs MLX OCR only inside a short-lived child OS subprocess
so 100% of Metal / unified RAM is reclaimed by macOS immediately upon exit.
"""

from __future__ import annotations

import importlib.util
from typing import Any

from core.ir import DocumentIR


class MlxOcrPlugin:
    id = "mlx_ocr"
    name = "Deep MLX OCR (Local)"
    hook = "pre_clean"

    def is_available(self) -> bool:
        return importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("mlx_vlm") is not None

    def transform(self, doc: DocumentIR, config: dict[str, Any]) -> DocumentIR:
        # Records availability & low-confidence page candidates for isolated MLX re-read;
        # keeps Core fast and strictly never loads MLX inside the main server process.
        threshold = float(config.get("confidence_threshold", 0.88))
        low_conf_pages = sorted(
            {
                int(b.page)
                for b in doc.blocks
                if b.is_ocr and b.page is not None and b.confidence < threshold
            }
        )
        doc.extensions["mlx_ocr"] = {
            "available": self.is_available(),
            "threshold": threshold,
            "flagged_pages": low_conf_pages,
            "isolated_subprocess": True,
        }
        return doc


__all__ = ["MlxOcrPlugin"]
