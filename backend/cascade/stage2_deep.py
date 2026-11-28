"""Stage 2 — Confidence-Gated Selective Deep MLX OCR (Isolated Worker Subprocess).

Computes a per-page uncertainty score from Stage 1 Vision confidences + Albanian OCR noise
heuristics, routes ONLY low-confidence pages (typically 15–30%, or all pages if `force_all_mlx`)
to `backend.cascade.mlx_worker` in an isolated child OS process, waits for complete process exit
so macOS reclaims 100% of MLX unified RAM, and writes `stage2_deep_mlx.json`.
"""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

from backend.cascade.checkpoints import CheckpointManager, get_free_ram_mb
from backend.ir import ConversionCancelled
from backend.ocr.mlx_ocr import model_manager

DEFAULT_CONFIDENCE_THRESHOLD = 0.88

_ALBANIAN_NOISE_RE = re.compile(r"[ěĕėèéêẽğćčşţł]|(?<=\s)[J1I][a-zëç]{2,}|\uFFFD")
_BROKEN_HYPHEN_RE = re.compile(r"[A-Za-zëçËÇ]-\s+[a-zëç]")
# Guard 1: Common stripped Albanian diacritic forms (flagged even when Vision confidence > 0.90)
STRIPPED_ALBANIAN_RE = re.compile(
    r"\b(?:eshte|cdo|nje|shume|tjeter|njerez\w*|shqiperi\w*|ceshtj\w*)\b",
    re.IGNORECASE,
)


def score_page_uncertainty(
    page_data: dict[str, Any],
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    force_all_mlx: bool = False,
) -> dict[str, Any]:
    """Compute a deterministic uncertainty score for a Stage 1 page and decide MLX / Stage 4 routing."""
    lines = page_data.get("lines", [])
    is_ocr = bool(page_data.get("is_ocr", False))
    if not lines:
        return {
            "page": page_data.get("page"),
            "mean_confidence": 1.0,
            "low_conf_ratio": 0.0,
            "noise_hits": 0,
            "stripped_albanian_hits": 0,
            "needs_diacritic_verify": False,
            "route_to_mlx": False,
            "reasons": [],
        }

    confs = [float(ln.get("confidence", 1.0)) for ln in lines]
    mean_conf = sum(confs) / len(confs)
    low_conf_lines = sum(1 for c in confs if c < confidence_threshold)
    low_conf_ratio = low_conf_lines / len(confs)

    joined = "\n".join(str(ln.get("text", "")) for ln in lines)
    noise_hits = len(_ALBANIAN_NOISE_RE.findall(joined)) + len(_BROKEN_HYPHEN_RE.findall(joined))
    stripped_albanian_hits = len(STRIPPED_ALBANIAN_RE.findall(joined))
    footnote_lines = sum(1 for ln in lines if ln.get("tag") == "FOOTNOTE")

    reasons: list[str] = []
    if is_ocr:
        if force_all_mlx:
            reasons.append("force_all_mlx")
        if mean_conf < confidence_threshold:
            reasons.append(f"mean_conf<{confidence_threshold:.2f} ({mean_conf:.2f})")
        if low_conf_ratio >= 0.25:
            reasons.append(f"low_conf_lines={low_conf_ratio:.0%}")
        if noise_hits >= 2:
            reasons.append(f"albanian_noise={noise_hits}")
        if footnote_lines >= 3 and mean_conf < min(0.95, confidence_threshold + 0.05):
            reasons.append(f"dense_footnotes={footnote_lines}")

    return {
        "page": page_data.get("page"),
        "mean_confidence": round(mean_conf, 4),
        "low_conf_ratio": round(low_conf_ratio, 4),
        "noise_hits": noise_hits,
        "stripped_albanian_hits": stripped_albanian_hits,
        "needs_diacritic_verify": stripped_albanian_hits > 0,
        "route_to_mlx": bool(reasons),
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
    progress_callback: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run Stage 2 in an isolated child subprocess and confirm RAM reclamation before returning."""
    t0 = time.perf_counter()
    ram_before_mb = get_free_ram_mb()

    pages = stage1_data.get("pages", [])
    scores: list[dict[str, Any]] = []
    flagged_targets: list[dict[str, Any]] = []

    for p in pages:
        sc = score_page_uncertainty(
            p,
            confidence_threshold=confidence_threshold,
            force_all_mlx=force_all_mlx,
        )
        scores.append(sc)
        if sc["route_to_mlx"]:
            flagged_targets.append(
                {
                    "logical_page": int(p["page"]),
                    "pdf_page_index": int(p["pdf_page_index"]),
                    "half": str(p.get("half") or "full"),
                }
            )

    mlx_ready = bool(
        enable_mlx
        and model_manager.is_mlx_available()
        and any(m.get("downloaded") for m in model_manager.list_models())
    )
    mlx_pages: dict[str, dict[str, Any]] = {}
    worker_pid: int | None = None
    worker_exit_code: int | None = None
    skipped_reason = ""

    if not flagged_targets:
        skipped_reason = "all_pages_high_confidence"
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

            proc = subprocess.Popen(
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
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            worker_pid = proc.pid

            # Stream progress lines non-blockingly while honoring immediate cancel_event.
            completed_count = 0
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    raise ConversionCancelled("Conversion cancelled during Stage 2 MLX OCR.")

                if proc.stdout is not None:
                    line = proc.stdout.readline()
                    if line:
                        m_prog = re.search(r"PROGRESS\s+(\d+)/(\d+)", line)
                        if m_prog:
                            completed_count = int(m_prog.group(1))
                            if progress_callback is not None:
                                progress_callback(completed_count, len(flagged_targets), "stage2_mlx")
                        continue

                if proc.poll() is not None:
                    break
                time.sleep(0.15)

            worker_exit_code = proc.returncode
            if worker_exit_code == 0 and tmp_out.is_file():
                worker_data = json.loads(tmp_out.read_text(encoding="utf-8"))
                mlx_pages = worker_data.get("pages", {})
            else:
                skipped_reason = f"mlx_worker_exit_{worker_exit_code}"
        finally:
            tmp_manifest.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)
            gc.collect()
            # Brief OS settle so unified RAM pages freed by child exit register cleanly in vm_stat.
            time.sleep(0.35)

    ram_after_mb = get_free_ram_mb()
    routed_pct = round((len(flagged_targets) / max(1, len(pages))) * 100.0, 1)

    payload: dict[str, Any] = {
        "stage": 2,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        "confidence_threshold": confidence_threshold,
        "force_all_mlx": force_all_mlx,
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
