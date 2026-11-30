"""TextuAI v3.0 Phase 3 AI Plugins tests (`tests/test_v30_ai_plugins.py`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from core.api import app
from core.ir import Block, DocumentIR
from plugins._ai_common import passes_word_diff_guard
from plugins.anthropic_claude import ANTHROPIC_API_URL, AnthropicClaudePlugin
from plugins.google_gemini import GoogleGeminiPlugin
from plugins.mlx_ocr import MlxOcrPlugin
from plugins.ollama_ai import OllamaAiPlugin, select_ollama_model
from plugins.openai_gpt import OPENAI_API_URL, OpenAIGptPlugin
from plugins.registry import get_module_catalog


def _sample_doc() -> DocumentIR:
    doc = DocumentIR()
    doc.metadata.language = "sq"
    doc.blocks = [
        Block(
            kind="paragraph",
            text="Kjo eshte nje fjali e gjate me gabime te vogla ne Shqiperi per cdo lexues te librit modern.",
            page=1,
            is_ocr=True,
            confidence=0.82,
        ),
        Block(
            kind="paragraph",
            text="Njerezit kerkojne shume qartesi ne tekstin e skanuar te ketyre faqeve historike.",
            page=2,
            is_ocr=True,
            confidence=0.95,
        ),
    ]
    return doc


def test_registry_exposes_all_8_installed_plugins() -> None:
    catalog = get_module_catalog()
    by_id = {m["id"]: m for m in catalog}
    expected = {
        "auto_cover",
        "smart_rename",
        "kdp_validator",
        "mlx_ocr",
        "ollama_ai",
        "openai_gpt",
        "anthropic_claude",
        "google_gemini",
    }
    assert expected.issubset(by_id.keys())
    for pid in expected:
        assert by_id[pid]["installed"] is True
        assert by_id[pid]["enabled"] is False
    for cloud_id in ("openai_gpt", "anthropic_claude", "google_gemini"):
        assert by_id[cloud_id]["requires_api_key"] is True
        assert by_id[cloud_id]["default_model"]


def test_select_ollama_model_excludes_custom_domain_models() -> None:
    models = ["gemma4-1564:latest", "my-screenplay:7b", "qwen-coder:32b", "nomic-embed-text", "gemma4:31b"]
    assert select_ollama_model(models) == "gemma4:31b"
    assert select_ollama_model(["gemma4-1564:latest", "nomic-embed-text"]) is None


def test_word_diff_guard_blocks_hallucinations() -> None:
    orig = "Kjo eshte nje fjali e gjate per testimin e librit ne gjuhen shqipe me mjaft fjale brenda."
    good = "Kjo është një fjali e gjatë për testimin e librit në gjuhën shqipe me mjaft fjalë brenda."
    hallucinated = orig + " Shtohen shume fjale te tjera qe nuk ekzistonin fare ne origjinal."
    assert passes_word_diff_guard(orig, good) is True
    assert passes_word_diff_guard(orig, hallucinated) is False


def test_mlx_ocr_flags_low_confidence_pages_without_loading_mlx() -> None:
    doc = _sample_doc()
    out = MlxOcrPlugin().transform(doc, {"enabled": True, "confidence_threshold": 0.88})
    ext = out.extensions["mlx_ocr"]
    assert ext["flagged_pages"] == [1]
    assert ext["isolated_subprocess"] is True


def test_ollama_ai_enforces_think_false_and_repairs_diacritics(monkeypatch) -> None:
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, payload: dict[str, Any], headers=None, timeout=45.0):
        captured.append({"url": url, "payload": payload})
        return {
            "message": {
                "content": json.dumps(
                    {
                        "blocks": {
                            "0": "Kjo është një fjali e gjatë me gabime të vogla në Shqipëri për çdo lexues të librit modern.",
                            "1": "Ky paragraf ka shtuar dhjetëra fjalë të shpikura që duhet të refuzohen nga vetoja 5%.",
                        }
                    }
                )
            }
        }

    monkeypatch.setattr("plugins.ollama_ai.http_post_json", fake_post)
    doc = _sample_doc()
    out = OllamaAiPlugin().transform(doc, {"enabled": True, "model": "gemma4:31b"})
    assert captured and captured[0]["url"].endswith("/api/chat")
    assert captured[0]["payload"]["think"] is False
    assert captured[0]["payload"]["options"]["num_ctx"] == 8192
    assert "është një" in out.blocks[0].text
    assert out.extensions["ollama_ai"]["blocks_repaired"] == 1
    assert out.extensions["ollama_ai"]["vetoed"] == 1


def test_openai_gpt_claude_gemini_endpoints_headers_and_fallback(monkeypatch) -> None:
    # 1. Missing API key gracefully skips without crashing
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert OpenAIGptPlugin().transform(_sample_doc(), {"enabled": True}).extensions["openai_gpt"]["skipped"] == "missing_api_key"
    assert AnthropicClaudePlugin().transform(_sample_doc(), {"enabled": True}).extensions["anthropic_claude"]["skipped"] == "missing_api_key"
    assert GoogleGeminiPlugin().transform(_sample_doc(), {"enabled": True}).extensions["google_gemini"]["skipped"] == "missing_api_key"

    # 2. OpenAI GPT
    gpt_calls: list[dict[str, Any]] = []

    def fake_gpt(url: str, payload: dict[str, Any], headers=None, timeout=45.0):
        gpt_calls.append({"url": url, "headers": headers or {}, "payload": payload})
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"blocks": {"0": "Kjo është një fjali e gjatë me gabime të vogla në Shqipëri për çdo lexues të librit modern."}}
                        )
                    }
                }
            ]
        }

    monkeypatch.setattr("plugins.openai_gpt.http_post_json", fake_gpt)
    gpt_doc = OpenAIGptPlugin().transform(_sample_doc(), {"enabled": True, "api_key": "sk-test-123", "model": "gpt-4o"})
    assert gpt_calls[0]["url"] == OPENAI_API_URL
    assert gpt_calls[0]["headers"]["Authorization"] == "Bearer sk-test-123"
    assert gpt_calls[0]["payload"]["model"] == "gpt-4o"
    assert gpt_doc.extensions["openai_gpt"]["blocks_repaired"] == 1

    # 3. Anthropic Claude
    claude_calls: list[dict[str, Any]] = []

    def fake_claude(url: str, payload: dict[str, Any], headers=None, timeout=45.0):
        claude_calls.append({"url": url, "headers": headers or {}, "payload": payload})
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {"blocks": {"0": "Kjo është një fjali e gjatë me gabime të vogla në Shqipëri për çdo lexues të librit modern."}}
                    ),
                }
            ]
        }

    monkeypatch.setattr("plugins.anthropic_claude.http_post_json", fake_claude)
    claude_doc = AnthropicClaudePlugin().transform(_sample_doc(), {"enabled": True, "api_key": "sk-ant-test"})
    assert claude_calls[0]["url"] == ANTHROPIC_API_URL
    assert claude_calls[0]["headers"]["x-api-key"] == "sk-ant-test"
    assert claude_calls[0]["headers"]["anthropic-version"] == "2023-06-01"
    assert claude_doc.extensions["anthropic_claude"]["blocks_repaired"] == 1

    # 4. Google Gemini
    gemini_calls: list[dict[str, Any]] = []

    def fake_gemini(url: str, payload: dict[str, Any], headers=None, timeout=45.0):
        gemini_calls.append({"url": url, "payload": payload})
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {"blocks": {"0": "Kjo është një fjali e gjatë me gabime të vogla në Shqipëri për çdo lexues të librit modern."}}
                                )
                            }
                        ]
                    }
                }
            ]
        }

    monkeypatch.setattr("plugins.google_gemini.http_post_json", fake_gemini)
    gem_doc = GoogleGeminiPlugin().transform(_sample_doc(), {"enabled": True, "api_key": "AIza-test", "model": "gemini-2.5-flash"})
    assert "gemini-2.5-flash:generateContent?key=AIza-test" in gemini_calls[0]["url"]
    assert gem_doc.extensions["google_gemini"]["blocks_repaired"] == 1


def test_api_convert_accepts_plugin_configs_and_never_leaks_api_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TEXTUAI_OUTPUT_DIR", str(tmp_path))

    def fake_gpt(url: str, payload: dict[str, Any], headers=None, timeout=45.0):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"blocks": {"0": "Kjo është një fjali e gjatë me gabime të vogla në Shqipëri për çdo lexues të librit modern."}}
                        )
                    }
                }
            ]
        }

    monkeypatch.setattr("plugins.openai_gpt.http_post_json", fake_gpt)
    client = TestClient(app)
    secret_key = "sk-super-secret-never-echo"
    resp = client.post(
        "/api/convert",
        files={"file": ("test.txt", b"Kjo eshte nje fjali e gjate me gabime te vogla ne Shqiperi per cdo lexues te librit modern.", "text/plain")},
        data={
            "output_format": "md",
            "enabled_plugins": json.dumps(["openai_gpt"]),
            "plugin_configs": json.dumps({"openai_gpt": {"api_key": secret_key, "model": "gpt-4o-mini"}}),
        },
    )
    assert resp.status_code == 200
    assert secret_key not in resp.text
    body = resp.json()
    assert body["plugin_results"]["openai_gpt"]["blocks_repaired"] == 1
    assert "është një" in body["after_text"]
