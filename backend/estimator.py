"""Live Time & Hardware Estimator for TextuAI.

Provides real-time Apple Silicon hardware telemetry (chip model, logical cores,
total & live available RAM, adaptive concurrency recommendations) and lightweight
page/OCR workload inspection across arbitrary batch sizes.
"""

from __future__ import annotations

import functools
import os
import subprocess
from pathlib import Path
from typing import Any

import psutil
import pymupdf

from backend.ir import normalize_text

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".heic", ".tiff", ".tif", ".webp"}
)

SCANNED_TEXT_THRESHOLD = 40
EMBEDDED_MIN_WIDTH = 120
EMBEDDED_MIN_HEIGHT = 60
MAX_ESTIMATED_DOC_PAGES = 10_000


@functools.lru_cache(maxsize=1)
def _get_chip_name() -> str:
    """Return the macOS CPU / Apple Silicon brand string (cached)."""
    try:
        out = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            timeout=2,
        ).strip()
        if out:
            return normalize_text(out)
    except Exception:
        pass
    return "Apple Silicon"


def recommended_workers(ocr_mode: str = "vision") -> int:
    """Return the safe concurrent worker count for the given OCR mode.

    - ``mlx``: always returns ``1`` to serialize MLX Metal GPU calls and prevent
      unified memory pressure.
    - All other modes (``vision``, ``auto``, ``off``): adaptive
      ``min(4, max(1, min(cores // 2, int(free_ram_gb // 2))))``.
    """
    mode = (ocr_mode or "vision").strip().lower()
    if mode == "mlx":
        return 1

    cores = os.cpu_count() or 4
    vm = psutil.virtual_memory()
    free_ram_gb = vm.available / (1024**3)
    return min(4, max(1, min(cores // 2, int(free_ram_gb // 2))))


def get_hardware_telemetry() -> dict[str, Any]:
    """Return live Apple Silicon hardware telemetry and memory pressure status."""
    chip = _get_chip_name()
    cores = os.cpu_count() or 4
    vm = psutil.virtual_memory()
    total_ram_gb = round(vm.total / (1024**3), 1)
    free_ram_gb = round(vm.available / (1024**3), 1)
    workers_vision = min(4, max(1, min(cores // 2, int(free_ram_gb // 2))))

    return {
        "chip": chip,
        "cores": cores,
        "total_ram_gb": total_ram_gb,
        "free_ram_gb": free_ram_gb,
        "recommended_workers": workers_vision,
        "recommended_workers_vision": workers_vision,
        "recommended_workers_mlx": 1,
        "status": "ready" if free_ram_gb >= 2.0 else "low_memory",
    }


def _page_has_large_embedded_image(page: pymupdf.Page, images: list[tuple[Any, ...]]) -> bool:
    """Return True if the page contains any embedded raster image >= 120x60 px."""
    for img_tuple in images:
        if len(img_tuple) >= 4:
            width = int(img_tuple[2] or 0)
            height = int(img_tuple[3] or 0)
            if width >= EMBEDDED_MIN_WIDTH and height >= EMBEDDED_MIN_HEIGHT:
                return True

    # Fallback: check rendered image info when tuple dimensions are absent/zero.
    if images:
        try:
            for info in page.get_image_info(xrefs=False):
                width = int(info.get("width", 0) or 0)
                height = int(info.get("height", 0) or 0)
                if width >= EMBEDDED_MIN_WIDTH and height >= EMBEDDED_MIN_HEIGHT:
                    return True
        except Exception:
            pass
    return False


def inspect_file_pages(filename: str, data: bytes) -> dict[str, Any]:
    """Fast lightweight inspection of a single uploaded file's page/OCR profile."""
    clean_name = normalize_text(filename)
    suffix = Path(clean_name).suffix.lower()
    size_bytes = len(data)

    if suffix in IMAGE_EXTENSIONS:
        return {
            "filename": clean_name,
            "extension": suffix,
            "size_bytes": size_bytes,
            "total_pages": 1,
            "digital_pages": 0,
            "scanned_pages": 1,
            "is_image": True,
        }

    if suffix == ".pdf":
        digital_pages = 0
        scanned_pages = 0
        total_pages = 0
        doc: pymupdf.Document | None = None
        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
            total_pages = len(doc)
            for page in doc:
                text_len = len(page.get_text("text").strip())
                images = page.get_images(full=True)

                if text_len < SCANNED_TEXT_THRESHOLD:
                    has_visual = bool(images)
                    if not has_visual:
                        try:
                            has_visual = bool(page.get_drawings())
                        except Exception:
                            has_visual = False
                    if has_visual:
                        scanned_pages += 1
                    else:
                        digital_pages += 1
                elif _page_has_large_embedded_image(page, images):
                    scanned_pages += 1
                else:
                    digital_pages += 1
        except Exception:
            est = min(MAX_ESTIMATED_DOC_PAGES, max(1, size_bytes // 3500))
            total_pages = est
            digital_pages = est
            scanned_pages = 0
        finally:
            if doc is not None:
                doc.close()

        return {
            "filename": clean_name,
            "extension": suffix,
            "size_bytes": size_bytes,
            "total_pages": total_pages,
            "digital_pages": digital_pages,
            "scanned_pages": scanned_pages,
            "is_image": False,
        }

    # Other document formats (.epub, .mobi, .azw3, .rtf, .txt, .md, .fdx, etc.)
    est_pages = min(MAX_ESTIMATED_DOC_PAGES, max(1, size_bytes // 3500))
    return {
        "filename": clean_name,
        "extension": suffix,
        "size_bytes": size_bytes,
        "total_pages": est_pages,
        "digital_pages": est_pages,
        "scanned_pages": 0,
        "is_image": False,
    }


def estimate_batch(files: list[tuple[str, bytes]]) -> dict[str, Any]:
    """Estimate page breakdown, conversion duration, and live hardware readiness for a batch."""
    file_summaries = [inspect_file_pages(name, data) for name, data in files]
    file_count = len(file_summaries)
    total_pages = sum(item["total_pages"] for item in file_summaries)
    digital_pages = sum(item["digital_pages"] for item in file_summaries)
    scanned_pages = sum(item["scanned_pages"] for item in file_summaries)
    image_files = sum(1 for item in file_summaries if item["is_image"])

    if file_count == 0:
        est_seconds_vision = 0.0
        est_seconds_mlx = 0.0
        est_seconds_off = 0.0
    else:
        est_seconds_vision = round(
            max(0.2, digital_pages * 0.015 + scanned_pages * 0.22 + file_count * 0.04),
            1,
        )
        est_seconds_mlx = round(
            max(0.2, digital_pages * 0.015 + scanned_pages * 2.40 + file_count * 0.04),
            1,
        )
        est_seconds_off = round(
            max(0.1, digital_pages * 0.015 + file_count * 0.03),
            1,
        )

    return {
        "file_count": file_count,
        "total_pages": total_pages,
        "digital_pages": digital_pages,
        "scanned_pages": scanned_pages,
        "image_files": image_files,
        "est_seconds_vision": est_seconds_vision,
        "est_seconds_mlx": est_seconds_mlx,
        "est_seconds_off": est_seconds_off,
        "files": file_summaries,
        "hardware": get_hardware_telemetry(),
    }
