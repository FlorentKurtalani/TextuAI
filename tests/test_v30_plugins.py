"""Tests for TextuAI v3.0 Phase 2 Independent Utility Plugins (`auto_cover`, `smart_rename`, `kdp_validator`)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from core import Block, DocumentIR, Metadata, convert_file
from core.api import app
from plugins import AutoCoverPlugin, KdpValidatorPlugin, SmartRenamePlugin


def test_auto_cover_plugin_generates_png_and_embeds_in_epub(tmp_path: Path):
    md_path = tmp_path / "77-Etika e Autenticitetit - Charles Taylor.md"
    md_path.write_text("# Etika e Autenticitetit\n\nKjo është një provë shqip me ë dhe ç.\n", encoding="utf-8")
    out_epub = tmp_path / "out.epub"

    res = convert_file(
        md_path,
        output_format="epub",
        output_path=out_epub,
        plugins=[SmartRenamePlugin(), AutoCoverPlugin(), KdpValidatorPlugin()],
    )
    assert out_epub.is_file()
    assert res.doc.extensions["auto_cover"]["thumbnail_data_url"].startswith("data:image/png;base64,")
    assert res.doc.extensions["smart_rename"]["suggested_stem"] == "Charles Taylor - Etika e Autenticitetit"
    assert res.doc.extensions["kdp_validator"]["valid"] is True
    assert "mimetype" in res.doc.extensions["kdp_validator"]["checks"]
    assert "TOC" in res.doc.extensions["kdp_validator"]["checks"]

    with zipfile.ZipFile(out_epub, "r") as zf:
        assert any("cover" in name.lower() for name in zf.namelist())


def test_smart_rename_plugin_handles_albanian_diacritics():
    doc = DocumentIR(
        metadata=Metadata(source_filename="52-Kritika e arsyes instrumentale - Max Horkheimer.pdf"),
        blocks=[Block(kind="heading", level=1, text="Kritika e arsyes instrumentale")],
    )
    out = SmartRenamePlugin().transform(doc.clone(), {"mode": "kindle"})
    assert out.extensions["smart_rename"]["suggested_stem"] == "Max Horkheimer - Kritika e arsyes instrumentale"


def test_api_convert_with_phase2_plugins_enabled(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TEXTUAI_OUTPUT_DIR", str(tmp_path))
    client = TestClient(app)

    mods = client.get("/api/modules").json()["modules"]
    installed_ids = {m["id"] for m in mods if m.get("installed")}
    assert {"auto_cover", "smart_rename", "kdp_validator"}.issubset(installed_ids)

    raw = "# Etika e Autenticitetit\n\nKjo eshte nje prove e shpejte.\n".encode("utf-8")
    resp = client.post(
        "/api/convert",
        files={"file": ("77-Etika e Autenticitetit - Charles Taylor.md", raw, "text/markdown")},
        data={
            "output_format": "epub",
            "enabled_plugins": json.dumps(["auto_cover", "smart_rename", "kdp_validator"]),
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["output_filename"] == "Charles Taylor - Etika e Autenticitetit.epub"
    assert body["plugin_results"]["kdp_validator"]["valid"] is True
    assert body["plugin_results"]["auto_cover"]["thumbnail_data_url"].startswith("data:image/png;base64,")
