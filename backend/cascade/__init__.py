"""TextuAI 5-Stage Cascaded OCR & Book Reconstruction Pipeline (`backend.cascade`)."""

from __future__ import annotations

from backend.cascade.checkpoints import (
    CheckpointManager,
    compute_book_hash,
    get_free_ram_mb,
    get_work_root,
)
from backend.cascade.layout_cluster import analyze_geometric_layout, kmeans_1d, run_stage1_vision_layout
from backend.cascade.pipeline import run_five_stage_cascade
from backend.cascade.rover_align import align_rover_sequences, run_stage4_rover_fusion
from backend.cascade.stage2_deep import DEFAULT_CONFIDENCE_THRESHOLD, run_stage2_deep_mlx, score_page_uncertainty
from backend.cascade.stage3_dna import run_stage3_book_dna

__all__ = [
    "CheckpointManager",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "align_rover_sequences",
    "analyze_geometric_layout",
    "compute_book_hash",
    "get_free_ram_mb",
    "get_work_root",
    "kmeans_1d",
    "run_five_stage_cascade",
    "run_stage1_vision_layout",
    "run_stage2_deep_mlx",
    "run_stage3_book_dna",
    "run_stage4_rover_fusion",
    "score_page_uncertainty",
]
