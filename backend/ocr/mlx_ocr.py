"""Apple Silicon MLX Vision-Language OCR manager (`mlx-vlm`).

Supports lazy model loading, thread-safe model switching, live background downloads
with progress reporting, and UTF-8 NFC text extraction with full Albanian (ë/ç/Ë/Ç) accuracy.
"""

from __future__ import annotations

import gc
import io
import logging
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pillow_heif
from PIL import Image, ImageOps

from backend.ir import ConversionCancelled, normalize_text

logger = logging.getLogger(__name__)

pillow_heif.register_heif_opener()
# Allow legitimate huge archival scanned pages to be opened and safely downscaled to 1600px.
Image.MAX_IMAGE_PIXELS = None

DEFAULT_MODEL_ID = "mlx-community/GLM-OCR-4bit"
MAX_IMAGE_EDGE = 1600
PER_PAGE_TIMEOUT_SECONDS = 25.0
MAX_PAGE_TOKENS = 1024
GC_EVERY_N_PAGES = 5
THERMAL_BREATHER_SECONDS = 0.12


class MLXRepetitionLoopError(RuntimeError):
    """Raised when an MLX VLM enters a degenerate repetition loop on a noisy/blank page."""


def has_repetition_loop(text: str) -> bool:
    """Detect degenerate VLM repetition loops quickly on the trailing buffer."""
    if len(text) < 80:
        return False
    tail = text[-240:]
    # 1. Exact repeating substring of 8..48 chars occurring 4 times consecutively at tail
    for span in range(8, min(49, len(tail) // 4 + 1)):
        unit = tail[-span:]
        if unit.strip() and tail.endswith(unit * 4):
            return True
    # 2. Same non-empty line repeated 6+ times consecutively
    lines = [ln.strip() for ln in text.splitlines()[-10:] if ln.strip()]
    if len(lines) >= 6 and len(set(lines[-6:])) == 1:
        return True
    return False

MODEL_CATALOG: list[dict[str, Any]] = [
    {
        "id": "mlx-community/GLM-OCR-4bit",
        "name": "GLM-OCR 0.9B (4-bit)",
        "size_mb": 1254,
        "license": "MIT",
        "prompt": "Text Recognition:",
        "description": "Fastest high-accuracy Albanian & English document OCR",
    },
    {
        "id": "mlx-community/GLM-OCR-8bit",
        "name": "GLM-OCR 0.9B (8-bit)",
        "size_mb": 1591,
        "license": "MIT",
        "prompt": "Text Recognition:",
        "description": "Higher precision weights for degraded archival scans",
    },
    {
        "id": "mlx-community/PaddleOCR-VL-1.5-8bit",
        "name": "PaddleOCR-VL 1.5 (8-bit)",
        "size_mb": 1100,
        "license": "Apache 2.0",
        "prompt": "OCR:",
        "description": "Compact Apache-2.0 multilingual document VLM",
    },
]

_CATALOG_BY_ID: dict[str, dict[str, Any]] = {entry["id"]: entry for entry in MODEL_CATALOG}

_OCR_PAGE_NUM_RE = re.compile(
    r"^(?:[-–—•|\[\(]\s*)?(?:\d{1,4}|(?=[ivxlc])(?:c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3}))(?:\s*[-–—•|\]\)])?$",
    re.IGNORECASE,
)
_OCR_H1_RE = re.compile(
    r"^(?:KAPITULLI|CHAPTER|PJESA|PART|PARATHËNIE|PREFACE|PROLOGU?|EPILOGU?)\b.*",
    re.IGNORECASE,
)
_OCR_H2_RE = re.compile(r"^(?:\d+\.\d+\.?)\s+\S+")
_OCR_H3_RE = re.compile(r"^(?:\d+\.\d+\.\d+\.?)\s+\S+")


def postprocess_ocr_book_text(text: str) -> str:
    """Structure scanned-page OCR output into clean Markdown headings while ignoring page numbers.

    Preserves Albanian diacritics (ë, ç, Ë, Ç) and existing Markdown headings verbatim.
    """
    cleaned = normalize_text(text).strip()
    if not cleaned:
        return ""

    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", cleaned) if b.strip()]
    if not raw_blocks:
        return ""

    # Drop lone page numbers at the very top or bottom of a scanned page.
    if len(raw_blocks) >= 2 and "\n" not in raw_blocks[0] and _OCR_PAGE_NUM_RE.match(raw_blocks[0]):
        raw_blocks = raw_blocks[1:]
    if len(raw_blocks) >= 2 and "\n" not in raw_blocks[-1] and _OCR_PAGE_NUM_RE.match(raw_blocks[-1]):
        raw_blocks = raw_blocks[:-1]

    out_blocks: list[str] = []
    for block in raw_blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        if len(lines) == 1:
            line = lines[0]
            if line.startswith("#"):
                out_blocks.append(line)
                continue
            if len(line) <= 90 and _OCR_H1_RE.match(line):
                out_blocks.append(f"# {line}")
                continue
            if len(line) <= 90 and _OCR_H3_RE.match(line) and not line.endswith("."):
                out_blocks.append(f"### {line}")
                continue
            if len(line) <= 90 and _OCR_H2_RE.match(line) and not line.endswith("."):
                out_blocks.append(f"## {line}")
                continue
            letters = [ch for ch in line if ch.isalpha()]
            if (
                4 <= len(letters) <= 64
                and len(line) <= 72
                and all(ch.isupper() for ch in letters)
                and not line.endswith((".", ",", ";", ":"))
            ):
                out_blocks.append(f"## {line}")
                continue
        out_blocks.append("\n".join(lines))

    return normalize_text("\n\n".join(out_blocks)).strip()


def _prepare_image_path(image_input: Path | bytes) -> tuple[Path, bool]:
    """Ensure the image is an upright RGB PNG within MAX_IMAGE_EDGE pixels.

    Returns `(image_path, should_unlink)`.
    """
    is_bytes = isinstance(image_input, (bytes, bytearray))
    if is_bytes:
        raw_stream = io.BytesIO(image_input)
        img = Image.open(raw_stream)
        src_path: Path | None = None
    else:
        src_path = Path(image_input)
        if not src_path.is_file():
            raise FileNotFoundError(f"Image file not found: {src_path}")
        img = Image.open(src_path)

    with img:
        transposed = ImageOps.exif_transpose(img)
        needs_convert = (
            is_bytes
            or src_path is None
            or src_path.suffix.lower() != ".png"
            or transposed.mode != "RGB"
            or max(transposed.size) > MAX_IMAGE_EDGE
            or transposed is not img
        )

        if not needs_convert and src_path is not None:
            return src_path, False

        if transposed.mode in ("RGBA", "LA") or (
            transposed.mode == "P" and "transparency" in transposed.info
        ):
            rgba = transposed.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            rgb = bg
        elif transposed.mode != "RGB":
            rgb = transposed.convert("RGB")
        else:
            rgb = transposed

        width, height = rgb.size
        max_dim = max(width, height)
        if max_dim > MAX_IMAGE_EDGE:
            scale = MAX_IMAGE_EDGE / float(max_dim)
            new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
            rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            out_path = Path(tmp.name)
        rgb.save(out_path, format="PNG")
        return out_path, True


class MLXModelManager:
    """Thread-safe singleton managing local MLX OCR models, downloads, and inference."""

    def __init__(self) -> None:
        self._state_lock = threading.RLock()
        self._infer_lock = threading.Lock()
        self.active_model_id: str = DEFAULT_MODEL_ID
        self._pages_since_gc: int = 0
        self._mlx_available_cache: bool | None = None

        # Cached loaded model state (protected by _infer_lock)
        self._loaded_model_id: str | None = None
        self._model: Any = None
        self._processor: Any = None
        self._config: Any = None

        # Per-model download tracking state (protected by _state_lock)
        self._download_state: dict[str, dict[str, Any]] = {}
        self._download_threads: dict[str, threading.Thread] = {}

    def _validate_model_id(self, model_id: str) -> dict[str, Any]:
        entry = _CATALOG_BY_ID.get(model_id)
        if entry is None:
            valid = ", ".join(_CATALOG_BY_ID.keys())
            raise ValueError(f"Unsupported MLX OCR model '{model_id}'. Valid models: {valid}")
        return entry

    def is_mlx_available(self) -> bool:
        """Return True if Apple MLX (`mlx.core`) and `mlx_vlm` are importable."""
        if self._mlx_available_cache is not None:
            return self._mlx_available_cache
        try:
            import mlx.core  # noqa: F401
            import mlx_vlm  # noqa: F401

            self._mlx_available_cache = True
        except Exception:
            self._mlx_available_cache = False
        return self._mlx_available_cache

    def is_model_downloaded(self, model_id: str) -> bool:
        """Check local HuggingFace cache with zero network calls."""
        try:
            from huggingface_hub import try_to_load_from_cache

            cached_cfg = try_to_load_from_cache(model_id, "config.json")
            if not isinstance(cached_cfg, str):
                return False
            cfg_path = Path(cached_cfg)
            if not cfg_path.is_file():
                return False
            snapshot_dir = cfg_path.parent
            has_weights = any(snapshot_dir.glob("*.safetensors")) or any(
                snapshot_dir.glob("*.npz")
            )
            return has_weights
        except Exception as exc:
            logger.debug("Cache check failed for %s: %s", model_id, exc)
            return False

    def _build_model_info(self, entry: dict[str, Any]) -> dict[str, Any]:
        mid = entry["id"]
        size_mb = int(entry["size_mb"])

        with self._state_lock:
            dl = dict(self._download_state.get(mid, {}))
            is_active = self.active_model_id == mid

        downloading = bool(dl.get("downloading", False))
        error = dl.get("error")
        downloaded = False if downloading else self.is_model_downloaded(mid)

        if downloading:
            status = "downloading"
            progress = float(dl.get("progress", 0.0))
            downloaded_mb = float(dl.get("downloaded_mb", 0.0))
        elif downloaded:
            status = "ready"
            progress = 1.0
            downloaded_mb = float(size_mb)
            error = None
        elif error:
            status = "error"
            progress = float(dl.get("progress", 0.0))
            downloaded_mb = float(dl.get("downloaded_mb", 0.0))
        else:
            status = "not_downloaded"
            progress = 0.0
            downloaded_mb = 0.0

        return {
            "id": mid,
            "name": entry["name"],
            "size_mb": size_mb,
            "license": entry["license"],
            "description": entry["description"],
            "downloaded": downloaded,
            "downloading": downloading,
            "progress": round(progress, 4),
            "downloaded_mb": round(downloaded_mb, 1),
            "status": status,
            "is_active": is_active,
            "error": error,
        }

    def list_models(self) -> list[dict[str, Any]]:
        """Return status metadata for all supported MLX OCR models."""
        return [self._build_model_info(entry) for entry in MODEL_CATALOG]

    def _unload_loaded_model_locked(self) -> None:
        """Release cached MLX weights from memory (must hold `_infer_lock`)."""
        if self._model is not None or self._processor is not None:
            self._loaded_model_id = None
            self._model = None
            self._processor = None
            self._config = None
            gc.collect()
            try:
                import mlx.core as mx

                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
                elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                    mx.metal.clear_cache()
            except Exception:
                pass

    def select_model(self, model_id: str) -> dict[str, Any]:
        """Switch the active MLX OCR model, unloading any previously cached model."""
        entry = self._validate_model_id(model_id)
        with self._state_lock:
            changed = self.active_model_id != model_id
            self.active_model_id = model_id

        if changed:
            with self._infer_lock:
                if self._loaded_model_id != model_id:
                    self._unload_loaded_model_locked()

        return self._build_model_info(entry)

    def get_download_status(self, model_id: str) -> dict[str, Any]:
        """Return live download progress and readiness status for `model_id`."""
        entry = self._validate_model_id(model_id)
        info = self._build_model_info(entry)
        return {
            "id": info["id"],
            "model_id": info["id"],
            "status": info["status"],
            "progress": info["progress"],
            "downloaded_mb": info["downloaded_mb"],
            "total_mb": float(info["size_mb"]),
            "size_mb": info["size_mb"],
            "downloaded": info["downloaded"],
            "downloading": info["downloading"],
            "is_active": info["is_active"],
            "error": info["error"],
        }

    def start_download(self, model_id: str) -> dict[str, Any]:
        """Start a background HuggingFace download with live tqdm progress updates."""
        entry = self._validate_model_id(model_id)
        size_mb = float(entry["size_mb"])

        with self._state_lock:
            existing = self._download_state.get(model_id)
            if existing and existing.get("downloading"):
                return self.get_download_status(model_id)

            if self.is_model_downloaded(model_id):
                self._download_state[model_id] = {
                    "status": "ready",
                    "downloading": False,
                    "progress": 1.0,
                    "downloaded_mb": size_mb,
                    "error": None,
                }
                return self.get_download_status(model_id)

            self._download_state[model_id] = {
                "status": "downloading",
                "downloading": True,
                "progress": 0.0,
                "downloaded_mb": 0.0,
                "error": None,
            }

            thread = threading.Thread(
                target=self._download_worker,
                args=(model_id, size_mb),
                name=f"mlx-download-{model_id.split('/')[-1]}",
                daemon=True,
            )
            self._download_threads[model_id] = thread
            thread.start()

        return self.get_download_status(model_id)

    def _download_worker(self, model_id: str, expected_size_mb: float) -> None:
        manager = self
        expected_bytes = max(expected_size_mb * 1024.0 * 1024.0, 1.0)
        progress_lock = threading.Lock()
        tracker = {"bytes_done": 0.0, "files_done": 0, "files_total": 0}

        try:
            from huggingface_hub import snapshot_download
            from huggingface_hub.utils import tqdm as hf_tqdm

            base_tqdm = getattr(hf_tqdm, "tqdm", hf_tqdm)

            class _ProgressTqdm(base_tqdm):  # type: ignore[misc, valid-type]
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    kwargs.setdefault("disable", False)
                    super().__init__(*args, **kwargs)
                    self._is_byte_bar = (
                        getattr(self, "unit", None) in ("B", "iB")
                        or bool(getattr(self, "unit_scale", False))
                        or (isinstance(self.total, (int, float)) and self.total > 100_000)
                    )
                    if not self._is_byte_bar and isinstance(self.total, (int, float)) and self.total > 0:
                        with progress_lock:
                            tracker["files_total"] = max(tracker["files_total"], int(self.total))

                def update(self, n: float | int = 1) -> bool | None:
                    res = super().update(n)
                    if n and n > 0:
                        with progress_lock:
                            if self._is_byte_bar:
                                tracker["bytes_done"] += float(n)
                                dl_mb = tracker["bytes_done"] / (1024.0 * 1024.0)
                                frac = min(0.99, tracker["bytes_done"] / expected_bytes)
                            else:
                                tracker["files_done"] += int(n)
                                total_f = max(tracker["files_total"], 1)
                                frac = min(0.99, tracker["files_done"] / float(total_f))
                                dl_mb = frac * expected_size_mb

                        with manager._state_lock:
                            cur = manager._download_state.get(model_id, {})
                            prev_prog = float(cur.get("progress", 0.0))
                            prev_mb = float(cur.get("downloaded_mb", 0.0))
                            manager._download_state[model_id] = {
                                "status": "downloading",
                                "downloading": True,
                                "progress": max(prev_prog, round(frac, 4)),
                                "downloaded_mb": max(prev_mb, round(dl_mb, 1)),
                                "error": None,
                            }
                    return res

                def display(self, *args: Any, **kwargs: Any) -> None:
                    return None

            snapshot_download(model_id, tqdm_class=_ProgressTqdm)

            with self._state_lock:
                self._download_state[model_id] = {
                    "status": "ready",
                    "downloading": False,
                    "progress": 1.0,
                    "downloaded_mb": expected_size_mb,
                    "error": None,
                }
        except Exception as exc:
            logger.exception("Failed to download MLX model %s", model_id)
            with self._state_lock:
                cur = self._download_state.get(model_id, {})
                self._download_state[model_id] = {
                    "status": "error",
                    "downloading": False,
                    "progress": float(cur.get("progress", 0.0)),
                    "downloaded_mb": float(cur.get("downloaded_mb", 0.0)),
                    "error": str(exc),
                }

    def _maybe_clear_metal_cache_locked(self, cancel_event: threading.Event | None = None) -> None:
        """Periodically flush MLX Metal cache & Python GC to prevent RAM growth and thermal throttling."""
        self._pages_since_gc += 1
        if self._pages_since_gc < GC_EVERY_N_PAGES:
            return
        self._pages_since_gc = 0
        try:
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass
        gc.collect()
        if THERMAL_BREATHER_SECONDS > 0 and not (cancel_event and cancel_event.is_set()):
            time.sleep(THERMAL_BREATHER_SECONDS)

    def ocr_image(
        self,
        image_input: Path | bytes,
        model_id: str | None = None,
        *,
        timeout_seconds: float = PER_PAGE_TIMEOUT_SECONDS,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Run local Apple MLX VLM OCR with hard per-page timeout, loop guard, and cancel support."""
        if cancel_event is not None and cancel_event.is_set():
            raise ConversionCancelled("Conversion cancelled by user.")

        if not self.is_mlx_available():
            raise RuntimeError("Apple MLX (`mlx` / `mlx-vlm`) is not available in this environment.")

        with self._state_lock:
            target_id = model_id or self.active_model_id

        catalog_entry = _CATALOG_BY_ID.get(target_id)
        prompt_text = catalog_entry["prompt"] if catalog_entry else "Text Recognition:"

        img_path, should_unlink = _prepare_image_path(image_input)
        try:
            with self._infer_lock:
                if cancel_event is not None and cancel_event.is_set():
                    raise ConversionCancelled("Conversion cancelled by user.")

                from mlx_vlm import load, stream_generate
                from mlx_vlm.prompt_utils import apply_chat_template
                from mlx_vlm.utils import load_config

                if self._loaded_model_id != target_id or self._model is None:
                    if self._model is not None:
                        self._unload_loaded_model_locked()
                    logger.info("Loading MLX OCR model: %s", target_id)
                    model, processor = load(target_id)
                    config = load_config(target_id)
                    self._loaded_model_id = target_id
                    self._model = model
                    self._processor = processor
                    self._config = config

                if cancel_event is not None and cancel_event.is_set():
                    raise ConversionCancelled("Conversion cancelled by user.")

                prompt = apply_chat_template(
                    self._processor,
                    self._config,
                    prompt_text,
                    num_images=1,
                )

                t_start = time.perf_counter()
                chunks: list[str] = []
                token_count = 0

                gen_kwargs: dict[str, Any] = {
                    "image": [str(img_path)],
                    "max_tokens": MAX_PAGE_TOKENS,
                    "temperature": 0.0,
                    "repetition_penalty": 1.08,
                }

                for step in stream_generate(self._model, self._processor, prompt, **gen_kwargs):
                    if cancel_event is not None and cancel_event.is_set():
                        raise ConversionCancelled("Conversion cancelled by user.")
                    if timeout_seconds > 0 and (time.perf_counter() - t_start) > timeout_seconds:
                        raise TimeoutError(
                            f"MLX OCR exceeded per-page limit ({timeout_seconds:.0f}s) on model '{target_id}'."
                        )

                    piece = step.text if hasattr(step, "text") else str(step)
                    if piece:
                        chunks.append(piece)
                        token_count += 1
                        if token_count % 16 == 0 and has_repetition_loop("".join(chunks[-120:])):
                            raise MLXRepetitionLoopError(
                                f"MLX repetition loop detected on model '{target_id}' after {token_count} tokens."
                            )

                raw_text = "".join(chunks)
                self._maybe_clear_metal_cache_locked(cancel_event=cancel_event)
                return postprocess_ocr_book_text(raw_text)
        finally:
            if should_unlink:
                img_path.unlink(missing_ok=True)


model_manager = MLXModelManager()
