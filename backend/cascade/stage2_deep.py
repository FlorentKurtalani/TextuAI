"""Stage 2 — Confidence-Gated Selective Deep MLX OCR (Isolated Worker Subprocess).

Computes a per-page uncertainty score from Stage 1 Vision confidences + Albanian OCR noise
heuristics, routes at most 15% of pages in Default mode (or all scanned pages in Custom mode)
to `backend.cascade.mlx_worker` in an isolated child OS process, waits for complete process exit
so macOS reclaims 100% of MLX unified RAM, and writes `stage2_deep_mlx.json`.
"""

from __future__ import annotations

import gc
import json
import os
import re
import selectors
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

from backend.cascade.checkpoints import CheckpointManager, get_free_ram_mb
from backend.cognitive.suspicious import strip_outer_punctuation, suspicious_word_reason
from backend.ir import ConversionCancelled
from backend.ocr.mlx_ocr import model_manager

DEFAULT_CONFIDENCE_THRESHOLD = 0.88

DEFAULT_VISION_CONFIDENCE = 0.72
DEFAULT_MLX_BUDGET_SECONDS = 15.0
_MIN_EXTRACTED_CHARS = 30
_MAX_SUSPICIOUS_RATIO = 0.08

# Guard 1: Common stripped Albanian diacritic forms (flagged even when Vision confidence > 0.90)
STRIPPED_ALBANIAN_RE = re.compile(
    r"\b(?:eshte|cdo|nje|shume|tjeter|njerez\w*|shqiperi\w*|ceshtj\w*)\b",
    re.IGNORECASE,
)


def _has_table(page: dict[str, Any], lines: list[dict[str, Any]]) -> bool:
    if page.get("has_table") or any(
        entry.get("tag") == "TABLE" or entry.get("kind") == "table"
        for entry in [*lines, *page.get("blocks", [])]
    ):
        return True

    # A scan has no PDF table metadata. Look for repeated rows of separately
    # recognized cells with consistent left edges and a visible column gap.
    boxes = sorted(
        (line["bbox"] for line in lines if line.get("bbox")),
        key=lambda box: box[1] + box[3] / 2,
    )
    rows: list[list[list[float]]] = []
    for box in boxes:
        if rows:
            first = rows[-1][0]
            if abs(box[1] + box[3] / 2 - first[1] - first[3] / 2) < min(first[3], box[3]) / 2:
                rows[-1].append(box)
                continue
        rows.append([box])

    column_pairs: list[tuple[float, float, int]] = []
    for row in rows:
        row.sort(key=lambda box: box[0])
        for left, right in zip(row, row[1:]):
            if right[0] - (left[0] + left[2]) < 0.02:
                continue
            for index, (x1, x2, count) in enumerate(column_pairs):
                if abs(left[0] - x1) < 0.025 and abs(right[0] - x2) < 0.025:
                    if count >= 2:
                        return True
                    column_pairs[index] = (x1, x2, count + 1)
                    break
            else:
                column_pairs.append((left[0], right[0], 1))
    return False


def score_page_uncertainty(
    page_data: dict[str, Any],
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    force_all_mlx: bool = False,
    default_mode: bool = True,
) -> dict[str, Any]:
    """Score extraction quality and identify pages eligible for an MLX re-read."""
    lines = page_data.get("lines", [])
    threshold = DEFAULT_VISION_CONFIDENCE if default_mode else confidence_threshold
    confs = [float(line.get("confidence", 1.0)) for line in lines]
    mean_conf = (
        float(page_data["vision_confidence"])
        if "vision_confidence" in page_data else (sum(confs) / len(confs) if confs else 1.0)
    )
    low_conf_ratio = sum(c < threshold for c in confs) / max(1, len(confs))
    joined = "\n".join(str(line.get("text", "")) for line in lines) or str(page_data.get("draft_text") or "")
    stripped_albanian_hits = len(STRIPPED_ALBANIAN_RE.findall(joined))
    words = [strip_outer_punctuation(token)[1] for token in joined.split()]
    words = [word for word in words if word]
    noise_hits = sum(
        bool(suspicious_word_reason(word, after_lowercase_or_comma=True) or STRIPPED_ALBANIAN_RE.fullmatch(word))
        for word in words
    )
    suspicious_ratio = noise_hits / max(1, len(words))
    extracted_chars = len(joined.strip())
    table_detected = _has_table(page_data, lines)

    reasons: list[str] = []
    if page_data.get("is_ocr"):
        if force_all_mlx and not default_mode:
            reasons.append("force_all_mlx")
        if mean_conf < threshold:
            reasons.append(f"mean_conf<{threshold:.2f} ({mean_conf:.2f})")
        if extracted_chars < _MIN_EXTRACTED_CHARS:
            reasons.append(f"extracted_chars={extracted_chars}")
        if suspicious_ratio > _MAX_SUSPICIOUS_RATIO:
            reasons.append(f"suspicious_words={suspicious_ratio:.0%}")
        if table_detected:
            reasons.append("table")
        if not default_mode and low_conf_ratio >= 0.25:
            reasons.append(f"low_conf_lines={low_conf_ratio:.0%}")

    # Rank by severity across different signals, independent of PDF order.
    severity = (
        max(0.0, threshold - mean_conf) / threshold
        + max(0, _MIN_EXTRACTED_CHARS - extracted_chars) / _MIN_EXTRACTED_CHARS
        + max(0.0, suspicious_ratio - _MAX_SUSPICIOUS_RATIO)
        + (0.25 if table_detected else 0.0)
    )
    return {
        "page": page_data.get("page"),
        "mean_confidence": round(mean_conf, 4),
        "low_conf_ratio": round(low_conf_ratio, 4),
        "noise_hits": noise_hits,
        "extracted_chars": extracted_chars,
        "suspicious_word_ratio": suspicious_ratio,
        "table_detected": table_detected,
        "stripped_albanian_hits": stripped_albanian_hits,
        "needs_diacritic_verify": stripped_albanian_hits > 0,
        "route_to_mlx": bool(reasons),
        "severity": severity,
        "reasons": reasons,
    }


def run_stage2_deep_mlx(
    pdf_path: Path,
    stage1_data: dict[str, Any],
    checkpoint: CheckpointManager,
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    force_all_mlx: bool = False,
    enable_mlx: bool = True,
    default_mode: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run Stage 2 in an isolated child subprocess and confirm RAM reclamation before returning."""
    t0 = time.perf_counter()
    ram_before_mb = get_free_ram_mb()

    pages = stage1_data.get("pages", [])
    scores = [
        score_page_uncertainty(
            page,
            confidence_threshold=confidence_threshold,
            force_all_mlx=force_all_mlx,
            default_mode=default_mode,
        )
        for page in pages
    ]
    eligible = [(score, page) for score, page in zip(scores, pages) if score["route_to_mlx"]]
    selected = eligible
    if default_mode:
        selected = sorted(eligible, key=lambda entry: entry[0]["severity"], reverse=True)[:len(pages) * 15 // 100]
    flagged_targets = [
        {"logical_page": int(page["page"]), "pdf_page_index": int(page["pdf_page_index"]), "half": page.get("half") or "full"}
        for _, page in selected
    ]
    routed = {target["logical_page"] for target in flagged_targets}
    for score in scores:
        score["selected_for_mlx"] = score["page"] in routed

    mlx_ready = bool(
        flagged_targets
        and enable_mlx
        and model_manager.is_mlx_available()
        and any(m.get("downloaded") for m in model_manager.list_models())
    )
    mlx_pages: dict[str, dict[str, Any]] = {}
    worker_pid: int | None = None
    worker_exit_code: int | None = None
    skipped_reason = ""

    if not flagged_targets:
        skipped_reason = "default_page_cap" if eligible else "all_pages_high_confidence"
    elif not mlx_ready:
        skipped_reason = "mlx_model_not_downloaded"
    else:
        tmp_manifest_fd, tmp_manifest_str = tempfile.mkstemp(prefix="textuai_s2_in_", suffix=".json")
        tmp_out_fd, tmp_out_str = tempfile.mkstemp(prefix="textuai_s2_out_", suffix=".json")
        os.close(tmp_manifest_fd)
        os.close(tmp_out_fd)
        tmp_manifest = Path(tmp_manifest_str)
        tmp_out = Path(tmp_out_str)

        try:
            tmp_manifest.write_text(
                json.dumps(
                    {
                        "pdf_path": str(pdf_path),
                        "model_id": model_manager.active_model_id,
                        "pages": flagged_targets,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            env = os.environ.copy()
            repo_root = str(Path(__file__).resolve().parents[2])
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else repo_root

            if progress_callback is not None:
                progress_callback(0, len(flagged_targets), "stage2_mlx")

            deadline = t0 + DEFAULT_MLX_BUDGET_SECONDS if default_mode else float("inf")
            with subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "backend.cascade.mlx_worker",
                    "--manifest",
                    str(tmp_manifest),
                    "--output",
                    str(tmp_out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
            ) as proc:
                worker_pid = proc.pid
                assert proc.stdout is not None
                pending = b""
                try:
                    with selectors.DefaultSelector() as selector:
                        selector.register(proc.stdout, selectors.EVENT_READ)
                        while proc.poll() is None:
                            if cancel_event is not None and cancel_event.is_set():
                                raise ConversionCancelled("Conversion cancelled during Stage 2 MLX OCR.")
                            remaining = deadline - time.perf_counter()
                            if remaining <= 0:
                                skipped_reason = "mlx_stage_timeout"
                                break
                            if not selector.select(timeout=min(0.1, remaining)):
                                continue
                            chunk = os.read(proc.stdout.fileno(), 4096)
                            if not chunk:
                                selector.unregister(proc.stdout)
                                continue
                            *chunks, pending = (pending + chunk).split(b"\n")
                            for line in chunks:
                                match = re.search(rb"PROGRESS\s+(\d+)/(\d+)", line)
                                if match and progress_callback is not None:
                                    progress_callback(int(match[1]), len(flagged_targets), "stage2_mlx")
                finally:
                    if proc.poll() is None:
                        proc.kill()
                    worker_exit_code = proc.wait()

            # The worker publishes complete OCR pages atomically, including before a timeout.
            if tmp_out.stat().st_size:
                mlx_pages = json.loads(tmp_out.read_text(encoding="utf-8")).get("pages", {})
            if worker_exit_code and not skipped_reason:
                skipped_reason = f"mlx_worker_exit_{worker_exit_code}"
        finally:
            tmp_manifest.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)
            tmp_out.with_suffix(".tmp").unlink(missing_ok=True)
            gc.collect()

    ram_after_mb = get_free_ram_mb()
    routed_pct = round((len(flagged_targets) / max(1, len(pages))) * 100.0, 1)

    payload: dict[str, Any] = {
        "stage": 2,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        "confidence_threshold": DEFAULT_VISION_CONFIDENCE if default_mode else confidence_threshold,
        "force_all_mlx": force_all_mlx and not default_mode,
        "total_pages": len(pages),
        "routed_pages": [t["logical_page"] for t in flagged_targets],
        "routed_count": len(flagged_targets),
        "routed_percent": routed_pct,
        "skipped_reason": skipped_reason,
        "worker_pid": worker_pid,
        "worker_exit_code": worker_exit_code,
        "ram_before_mb": ram_before_mb,
        "ram_after_exit_mb": ram_after_mb,
        "page_scores": scores,
        "pages": mlx_pages,
    }
    checkpoint.save_json(checkpoint.stage2_mlx_path, payload)
    checkpoint.update_manifest(stage2_completed=True, mlx_routed_count=len(flagged_targets))
    return payload


__all__ = [
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "run_stage2_deep_mlx",
    "score_page_uncertainty",
]
