"""Tests verifying all 7 real-world OCR hardening guards across the 5-stage cascade."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf

from backend.cascade import (
    CheckpointManager,
    align_rover_sequences,
    analyze_geometric_layout,
    run_stage4_rover_fusion,
    score_page_uncertainty,
)
from backend.cascade.rover_align import _ROVER_SYSTEM_PROMPT, passes_word_diff_guard
from backend.cognitive.ollama_client import OllamaClient
from backend.formats.pdf_ingest import find_adaptive_spine_split_ratio


def test_guard1_albanian_diacritic_trigger_even_when_vision_confidence_high(tmp_path: Path):
    high_conf_stripped_page = {
        "page": 1,
        "is_ocr": True,
        "lines": [
            {
                "text": "Kjo eshte nje ceshtje shume e rendesishme per cdo njerez ne Shqiperi dhe tjeter vend.",
                "confidence": 0.96,
                "tag": "BODY",
            }
        ],
    }
    sc = score_page_uncertainty(high_conf_stripped_page, confidence_threshold=0.88)
    assert sc["mean_confidence"] >= 0.90
    assert sc["stripped_albanian_hits"] >= 6
    assert sc["needs_diacritic_verify"] is True

    # Verify Stage 4 routes this high-confidence page for diacritic repair even without MLX!
    ckpt = CheckpointManager("guard1test", work_root=tmp_path)
    stage1 = {
        "pages": [
            {
                "page": 1,
                "draft_text": "Kjo eshte nje ceshtje shume e qarte per cdo tjeter njerez ne Shqiperi.",
                "blocks": [],
            }
        ]
    }
    res = run_stage4_rover_fusion(
        stage1,
        {"pages": {}},
        {"metadata": {"language": "sq"}, "author_lexicon": {}},
        ckpt,
        use_ollama=False,
    )
    assert res["conflicts_total"] >= 1
    assert "është" in res["fused_md"]
    assert "një" in res["fused_md"]
    assert "çështje" in res["fused_md"]
    assert "shumë" in res["fused_md"]
    assert "çdo" in res["fused_md"]
    assert "tjetër" in res["fused_md"]
    assert "njerëz" in res["fused_md"]
    assert "Shqipëri" in res["fused_md"]


def test_guard2_and_guard7_five_percent_word_diff_guard_and_foreign_quote_prompt(tmp_path: Path):
    base_25_words = " ".join(f"fjala{i}" for i in range(1, 26))
    # 1 word changed out of 25 -> 4% <= 5% PASS
    ok_cand = " ".join(f"fjala{i}" for i in range(1, 25))
    assert passes_word_diff_guard(ok_cand, base_25_words) is True
    # 4 words added/rewritten -> 16% > 5% REJECTED
    hallucinated = base_25_words + " shtese e paautorizuar proze"
    assert passes_word_diff_guard(hallucinated, base_25_words) is False

    # Verify Stage 4 vetoes a hallucinated Gemma rewrite (>5% word diff) and falls back to OCR consensus
    class _HallucinatingOllama(OllamaClient):
        def resolve_model(self, model: str | None = None) -> str | None:
            return "gemma4:31b"

        def chat_json(self, prompt: str, system: str = "", **kwargs: Any) -> dict[str, Any]:
            # Guard 7: Verify system prompt preserves Latin/English/French/German foreign quotes
            assert "Latin, English, French, or German" in system
            return {
                "resolutions": {
                    "p1_c1": "Ky eshte nje rishkrim krejtesisht i shpikur me shume fjale shtese qe kalon kufirin prej pese perqind."
                }
            }

    ckpt = CheckpointManager("guard2test", work_root=tmp_path)
    stage1 = {"pages": [{"page": 1, "draft_text": "Kultura e veğantë e autenticitetit.", "blocks": []}]}
    stage2 = {"pages": {"1": {"page": 1, "text": "Kultura e veçantë e autenticitetit."}}}
    res = run_stage4_rover_fusion(
        stage1,
        stage2,
        {"metadata": {"language": "sq"}, "author_lexicon": {}},
        ckpt,
        ollama_client=_HallucinatingOllama(),
        use_ollama=True,
    )
    assert res["vetoed_word_diff"] == 1
    assert "veçantë" in res["fused_md"]
    assert "shpikur" not in res["fused_md"]
    assert "Latin, English, French, or German" in _ROVER_SYSTEM_PROMPT


def test_guard3_per_page_font_normalization_handles_perspective_tilt():
    # Page 1 photographed closer (body height 0.028); Page 2 photographed further (body height 0.015).
    # Global clustering would misclassify Page 1's 0.028 body lines as H1/H2; per-page normalization must keep them BODY!
    pages = [
        {
            "page": 1,
            "is_ocr": True,
            "lines": [
                {"page": 1, "text": "Paragrafi i parë në faqen e fotografuar më afër.", "confidence": 0.95, "bbox": [0.1, 0.15, 0.8, 0.028]},
                {"page": 1, "text": "Rreshti i dytë i të njëjtit paragraf me të njëjtën madhësi.", "confidence": 0.95, "bbox": [0.1, 0.19, 0.8, 0.028]},
                {"page": 1, "text": "Rreshti i tretë vazhdon normalisht pa u bërë titull.", "confidence": 0.95, "bbox": [0.1, 0.23, 0.8, 0.028]},
            ],
        },
        {
            "page": 2,
            "is_ocr": True,
            "lines": [
                {"page": 2, "text": "Paragrafi në faqen e dytë të fotografuar më larg.", "confidence": 0.95, "bbox": [0.1, 0.15, 0.8, 0.015]},
                {"page": 2, "text": "Rreshti i dytë në faqen e dytë me lartësi më të vogël.", "confidence": 0.95, "bbox": [0.1, 0.18, 0.8, 0.015]},
                {"page": 2, "text": "Rreshti i tretë në faqen e dytë gjithashtu tekst normal.", "confidence": 0.95, "bbox": [0.1, 0.21, 0.8, 0.015]},
            ],
        },
    ]
    annotated, stats = analyze_geometric_layout(pages)
    assert stats["per_page_normalized"] is True
    assert all(ln["tag"] == "BODY" for ln in annotated[0]["lines"])
    assert all(ln["tag"] == "BODY" for ln in annotated[1]["lines"])


def test_guard4_adaptive_spine_split_finds_off_center_gutter():
    # Create a landscape 2-page spread (1000 x 600) where the white spine gutter is at x=440 (44%),
    # while dark ink sits right on x=500 (50% blind center!).
    doc = pymupdf.open()
    page = doc.new_page(width=1000, height=600)
    # Left page ink: x in [50..410]
    page.draw_rect(pymupdf.Rect(50, 80, 410, 520), color=(0, 0, 0), fill=(0, 0, 0))
    # Right page ink starts at x=470 (covering x=500!) up to x=950
    page.draw_rect(pymupdf.Rect(470, 80, 950, 520), color=(0, 0, 0), fill=(0, 0, 0))

    ratio = find_adaptive_spine_split_ratio(page)
    doc.close()
    # Must land inside the white gutter valley [0.41, 0.47], NOT blind 0.50!
    assert 0.41 <= ratio <= 0.47


def test_guard5_footnote_isolation_before_cross_page_dehyphenation():
    pages = [
        {
            "page": 1,
            "is_ocr": True,
            "lines": [
                {"page": 1, "text": "Kultura bashkëkohore e autenti-", "confidence": 0.95, "bbox": [0.1, 0.60, 0.8, 0.018]},
                {"page": 1, "text": "¹) Shih Charles Taylor, 1991.", "confidence": 0.92, "bbox": [0.1, 0.82, 0.7, 0.013]},
            ],
        },
        {
            "page": 2,
            "is_ocr": True,
            "lines": [
                {"page": 2, "text": "citetit lind nga një ideal moral.", "confidence": 0.95, "bbox": [0.1, 0.14, 0.8, 0.018]},
            ],
        },
    ]
    annotated, stats = analyze_geometric_layout(pages)
    assert stats["cross_page_dehyphenated"] == 1
    assert "autenticitetit" in annotated[0]["draft_text"]
    assert "[^1]: Shih Charles Taylor, 1991." in annotated[0]["draft_text"]


def test_guard6_word_level_rover_alignment_resists_skipped_header_line():
    # Vision has an extra noise header line at the top; MLX omits it.
    # Word-level ROVER must still align the entire body as consensus without desynchronizing!
    vision = "NOISE HEADER\nKultura moderne e autenticitetit lind nga një ideal moral i fuqishëm."
    mlx = "Kultura moderne e autenticitetit lind nga një ideal moral i fuqishëm."
    aligned = align_rover_sequences(vision, mlx)
    assert aligned["consensus_words"] == 11
    assert aligned["conflict_spans"] == 1
