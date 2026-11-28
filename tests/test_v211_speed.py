"""Regression coverage for the bounded local OCR cascade."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import main
from backend.cascade import rover_align, stage2_deep, stage3_dna
from backend.cascade.checkpoints import CheckpointManager
from backend.cognitive.ollama_client import OllamaClient

_SQ = {"metadata": {"language": "sq"}}
_UNTOUCHED = "Teksti mbetet i qartë. Çdo fjali ruan kuptimin e saj."
_ERROR_SENTENCE = "{} shkruhet këtu brenda fjalisë dhe ruhet pikësimi pa ndryshim."


def test_stage4_deduplicates_60000_words_and_preserves_untouched_sentences(tmp_path, monkeypatch):
    # Create 200 unique OCR confusions, each repeated three times. ROVER flags
    # them even though none are on the built-in list of common OCR misreads.
    tokens = {
        f"tektikë{chr(97 + i // 26)}{chr(97 + i % 26)}":
        f"lektikë{chr(97 + i // 26)}{chr(97 + i % 26)}"
        for i in range(200)
    }
    pages, mlx_pages, expected = [], {}, []
    for page, (typo, correction) in enumerate(tokens.items(), 1):
        def paragraph(word):
            variants = [word, word.capitalize(), word.upper()]
            return "\n\n".join([_UNTOUCHED] * 27 + [_ERROR_SENTENCE.format(w) for w in variants])

        pages.append({"page": page, "draft_text": paragraph(typo)})
        mlx_pages[str(page)] = {"text": paragraph(correction)}
        expected.append(paragraph(correction))

    assert sum(len(p["draft_text"].split()) for p in pages) == 60_000
    calls, checked, telemetry = [], [], []
    actual_veto = rover_align.veto_word_replacement

    def track_veto(original, corrected, **kwargs):
        checked.append((original, corrected))
        return actual_veto(original, corrected, **kwargs)

    class PatchClient(OllamaClient):
        def chat_json(self, prompt, **kwargs):
            batch = json.loads(prompt)
            calls.append(batch)
            assert len(batch) <= 60 and len(prompt) < 7200
            assert kwargs["timeout"] <= 30 and kwargs["num_predict"] == 512
            assert kwargs["temperature"] == 0 and kwargs["max_retries"] == 0
            assert all(len(item["ctx"].split()) <= 10 and item["word"] in item["ctx"] for item in batch.values())
            return {idx: tokens[item["word"]] for idx, item in batch.items()}

    monkeypatch.setattr(rover_align, "veto_word_replacement", track_veto)
    start = time.perf_counter()
    result = rover_align.run_stage4_rover_fusion(
        {"pages": pages}, {"pages": mlx_pages}, _SQ, CheckpointManager("speed", tmp_path),
        ollama_client=PatchClient(), progress_callback=lambda _, __, detail: telemetry.append(detail),
    )
    assert time.perf_counter() - start < 4
    assert len(calls) == 4
    assert [item["word"] for batch in calls for item in batch.values()] == list(tokens)
    assert checked == list(tokens.items())
    assert result["fused_md"] == "\n\n".join(expected)
    assert result["fused_md"].count(_UNTOUCHED) == 27 * 200
    assert telemetry[0] == "Stage 4 · Patch batch 1/4 (0 words fixed)"
    assert telemetry[-1] == "Stage 4 · Patch batch 4/4 (200 words fixed)"


def test_stage4_cleans_first_and_protects_quotes_and_glossary(tmp_path):
    class PatchClient(OllamaClient):
        def chat_json(self, prompt, **_kwargs):
            batch = json.loads(prompt)
            assert [item["word"] for item in batch.values()] == ["realifet", "afëherë", "diatektikë"]
            assert "étranger" not in prompt and "raison" not in prompt
            return {"1": "gabimet", "2": "atëherë tani", "3": "dialektikë", "999": "shtesë"}

    source = (
        "# Titulli\n\nNjě kohĕ për Jloj gjërash të veğanta. Kishte ban–\nnorë. गाडर\n\n"
        "«Un étranger me diatektikë» dhe *raison d’être* mbeten. [kênë] dhe kênë gjithashtu.\n\n"
        "Ky është realifet, afëherë flasim për diatektikë dhe diatektikës.\n\n> Shënim."
    )
    result = rover_align.run_stage4_rover_fusion(
        {"pages": [{"page": 1, "draft_text": source}]}, {},
        {**_SQ, "author_lexicon": {"domain_terms": ["diatektikës"]}},
        CheckpointManager("guards", tmp_path), ollama_client=PatchClient(),
    )
    assert result["fused_md"] == (
        "# Titulli\n\nNjë kohë për lloj gjërash të veçanta. Kishte banorë.\n\n"
        "«Un étranger me diatektikë» dhe *raison d’être* mbeten. [kênë] dhe kênë gjithashtu.\n\n"
        "Ky është realifet, afëherë flasim për dialektikë dhe diatektikës.\n\n> Shënim."
    )
    assert result["vetoed_word_diff"] == 1
    assert result["vetoed_edits"] == 1


def _page(page_num, confidence, text="Paragraf me shkronja të qarta dhe tekst normal.", **kwargs):
    return {
        "page": page_num, "pdf_page_index": page_num - 1, "is_ocr": True,
        "lines": [{"text": text, "confidence": confidence}], **kwargs,
    }


def test_stage2_default_ranks_degraded_pages_and_honors_cap(tmp_path):
    pages = [_page(i, 0.99) for i in range(1, 251)]
    pages[:60] = [_page(i, 0.70 - i / 100, f"Paragraf me tekst të mjaftueshëm dhe numër {i}.") for i in range(1, 61)]
    pages[60] = _page(61, 0.99, "Pak")
    pages[61] = _page(62, 0.99, "Diatektikë dhe një diatektikë e tillë duket fort e dëmtuar.")
    pages[62] = _page(63, 0.99, has_table=True)
    pages[63] = _page(64, 0.72)
    result = stage2_deep.run_stage2_deep_mlx(
        Path("test.pdf"), {"pages": pages}, CheckpointManager("cap", tmp_path),
        enable_mlx=False, force_all_mlx=True,
    )
    assert result["routed_count"] == 37
    assert result["routed_percent"] <= 15
    assert result["routed_pages"][:3] == [61, 60, 59]
    assert all(score["route_to_mlx"] for score in result["page_scores"][60:63])
    assert all(not score["route_to_mlx"] for score in result["page_scores"][63:])
    short = stage2_deep.run_stage2_deep_mlx(
        Path("test.pdf"), {"pages": pages[:5]}, CheckpointManager("small", tmp_path), enable_mlx=False,
    )
    assert short["routed_count"] == 0
    custom = stage2_deep.run_stage2_deep_mlx(
        Path("test.pdf"), {"pages": pages}, CheckpointManager("custom", tmp_path),
        enable_mlx=False, default_mode=False, force_all_mlx=True,
    )
    assert custom["routed_count"] == 250


def test_stage2_times_out_silent_worker_and_recovers_completed_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(stage2_deep.model_manager, "is_mlx_available", lambda: True)
    monkeypatch.setattr(stage2_deep.model_manager, "list_models", lambda: [{"downloaded": True}])
    monkeypatch.setattr(stage2_deep, "DEFAULT_MLX_BUDGET_SECONDS", 0.4)
    real_popen = subprocess.Popen

    def spawn_worker(cmd, **kwargs):
        code = (
            "import json, sys, time; "
            "open(sys.argv[1], 'w').write(json.dumps({'pages': {'1': {'text': 'Tekst'}}})); "
            "print('PROGRESS 1/1', flush=True); time.sleep(90)"
        )
        return real_popen([sys.executable, "-c", code, cmd[-1]], **kwargs)

    monkeypatch.setattr(stage2_deep.subprocess, "Popen", spawn_worker)
    events = []
    start = time.perf_counter()
    result = stage2_deep.run_stage2_deep_mlx(
        Path("test.pdf"), {"pages": [_page(i, 0.5) for i in range(1, 8)]},
        CheckpointManager("worker", tmp_path), progress_callback=lambda *event: events.append(event),
    )
    assert time.perf_counter() - start < 2
    assert result["skipped_reason"] == "mlx_stage_timeout"
    assert result["worker_exit_code"] < 0
    assert result["pages"] == {"1": {"text": "Tekst"}}
    assert events[-1][:2] == (1, 1)


def test_stage2_detects_columns_of_table_cells_in_vision_lines():
    lines = [
        {"text": "Të dhënat vjetore", "confidence": 0.99, "bbox": [x, y, 0.18, 0.02]}
        for y in (0.25, 0.3, 0.35)
        for x in (0.1, 0.5)
    ]
    result = stage2_deep.score_page_uncertainty({"is_ocr": True, "lines": lines})
    assert result["table_detected"] and result["reasons"] == ["table"]


def test_api_routes_custom_force_all_to_the_uncapped_cascade(monkeypatch):
    options = []

    def capture(*_args, **kwargs):
        options.append(kwargs)
        raise ValueError("cascade settings captured")

    monkeypatch.setattr(main, "run_five_stage_cascade", capture)
    client = TestClient(main.app)
    for mode in ("default", "custom"):
        response = client.post(
            "/api/convert",
            files={"file": ("scan.pdf", b"%PDF", "application/pdf")},
            data={"ui_mode": mode, "ocr_mode": "auto", "force_all_mlx": "true"},
        )
        assert response.status_code == 400
    assert [(config["default_mode"], config["force_all_mlx"]) for config in options] == [
        (True, False), (False, True),
    ]


def test_stage3_makes_one_bounded_json_request_even_on_malformed_response(tmp_path, monkeypatch):
    calls = []

    def capture(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout=b'{"message":{"content":"invalid"}}', stderr=b"")

    monkeypatch.setattr(stage3_dna, "get_free_ram_mb", lambda: 0)
    monkeypatch.setattr(subprocess, "run", capture)
    result = stage3_dna.run_stage3_book_dna(
        {"pages": [{"page": 1, "draft_text": "Teksti i librit."}]},
        CheckpointManager("dna", tmp_path), ollama_client=OllamaClient(model="gemma4:31b"),
    )
    assert len(calls) == 1
    cmd, kwargs = calls[0]
    request = json.loads(kwargs["input"])
    assert cmd[-1].endswith("/api/chat")
    assert 0 < kwargs["timeout"] <= 35
    assert request["format"] == "json" and request["think"] is False
    assert request["options"]["num_predict"] == 512
    assert result["engine"] == "heuristics"


def test_stage4_never_exceeds_six_batches_or_remaining_wall_clock_budget(monkeypatch):
    candidates = {str(i): {"word": str(i), "ctx": str(i)} for i in range(500)}
    elapsed = 0.0
    timeouts = []

    class PatchClient(OllamaClient):
        def chat_json(self, prompt, **kwargs):
            nonlocal elapsed
            timeouts.append(kwargs["timeout"])
            elapsed += min(20, kwargs["timeout"])
            return {}

    monkeypatch.setattr(rover_align.time, "perf_counter", lambda: elapsed)
    arguments = (candidates, frozenset(), PatchClient())
    result = rover_align._resolve_patches(*arguments, 90, None, None)
    assert timeouts == [30, 30, 30, 29, 9]
    assert elapsed < 90 and result[1] == 5
    timeouts.clear()
    elapsed = 0.0
    assert rover_align._resolve_patches(*arguments, 200, None, None)[1] == 6


def test_live_albanian_scan_benchmark(tmp_path):
    """Opt in with TEXTUAI_BENCHMARK_PDF and, for spreads, TEXTUAI_BENCHMARK_PDF_PAGES."""
    source = os.environ.get("TEXTUAI_BENCHMARK_PDF")
    if not source:
        pytest.skip("Set TEXTUAI_BENCHMARK_PDF to a scanned Albanian book")
    pdf_pages = os.environ.get("TEXTUAI_BENCHMARK_PDF_PAGES", "50")
    script = """
from pathlib import Path
import sys

from backend.api.main import _run_conversion_sync
from backend.cognitive.ollama_client import detect_ollama_status
from backend.ocr.mlx_ocr import model_manager

source = Path(sys.argv[1])
assert detect_ollama_status().get("model"), "A local Ollama model is required for the live benchmark"
assert model_manager.is_mlx_available(), "MLX is required for the live benchmark"
record = _run_conversion_sync(
    source.read_bytes(), source.name, "md", True, "auto", True, False,
    ui_mode="default", max_pages=int(sys.argv[2]), resume=False,
)
assert record.stats["ocr_pages"] >= 50
assert record.output_path.is_file()
"""
    env = {
        **os.environ,
        "TEXTUAI_OLLAMA_URL": "http://127.0.0.1:11434",
        "TEXTUAI_OUTPUT_DIR": str(tmp_path / "output"),
        "TEXTUAI_WORK_DIR": str(tmp_path / "work"),
    }
    subprocess.run([sys.executable, "-c", script, source, pdf_pages], env=env, check=True, timeout=90)
