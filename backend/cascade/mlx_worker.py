"""Isolated child worker subprocess for Stage 2 Deep MLX OCR.

Invoked strictly via `python -m backend.cascade.mlx_worker --manifest <in.json> --output <out.json>`
so the MLX model lives exclusively inside this short-lived OS process and 100% of its Metal /
unified RAM is reclaimed by macOS the instant this process exits — BEFORE Ollama runs in Stage 3/4.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pymupdf

from backend.ir import normalize_text
from backend.ocr.mlx_ocr import model_manager


def _render_target_png(doc: pymupdf.Document, pdf_page_index: int, half: str) -> bytes:
    page = doc[pdf_page_index]
    rect = page.rect
    w, h = float(rect.width), float(rect.height)
    if half == "left":
        clip = pymupdf.Rect(0.0, 0.0, w * 0.5, h)
    elif half == "right":
        clip = pymupdf.Rect(w * 0.5, 0.0, w, h)
    else:
        clip = rect
    long_edge = max(float(clip.width), float(clip.height), 1.0)
    scale = min(200.0 / 72.0, 1600.0 / long_edge)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip, alpha=False)
    return pix.tobytes("png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TextuAI Stage 2 Isolated MLX OCR Worker")
    parser.add_argument("--manifest", required=True, help="Path to input JSON manifest")
    parser.add_argument("--output", required=True, help="Path to output JSON file")
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    output_path = Path(args.output)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    pdf_path = Path(manifest["pdf_path"])
    targets: list[dict[str, Any]] = manifest.get("pages", [])
    model_id: str | None = manifest.get("model_id") or None

    if model_id and model_manager.is_model_downloaded(model_id):
        model_manager.active_model_id = model_id

    results: dict[str, dict[str, Any]] = {}
    payload = {
        "stage": 2,
        "worker_pid": os.getpid(),
        "model_id": model_manager.active_model_id,
        "pages": results,
    }
    partial_path = output_path.with_suffix(".tmp")
    doc = pymupdf.open(str(pdf_path))
    try:
        for idx, item in enumerate(targets, start=1):
            logical_p = int(item["logical_page"])
            pdf_idx = int(item["pdf_page_index"])
            half = str(item.get("half") or "full")
            t0 = time.perf_counter()
            try:
                png_bytes = _render_target_png(doc, pdf_idx, half)
                text = model_manager.ocr_image(png_bytes)
                results[str(logical_p)] = {
                    "page": logical_p,
                    "text": normalize_text(text).strip(),
                    "engine": f"mlx:{model_manager.active_model_id}",
                    "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                    "error": "",
                }
            except Exception as exc:
                results[str(logical_p)] = {
                    "page": logical_p,
                    "text": "",
                    "engine": "mlx_error",
                    "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                    "error": str(exc),
                }
            partial_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            partial_path.replace(output_path)
            print(f"PROGRESS {idx}/{len(targets)} page={logical_p}", flush=True)
    finally:
        doc.close()
        try:
            import mlx.core as mx  # type: ignore[import-not-found]

            mx.clear_cache()
        except Exception:
            pass
        gc.collect()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
