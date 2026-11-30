"""Unit & invariant test suite for TextuAI v3.0 Untouchable Core (`core/` + `plugins/base.py`)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from core import (
    Block,
    DocumentIR,
    Metadata,
    SUPPORTED_OUTPUT_FORMATS,
    clean_document,
    convert_file,
)
from core.clean.albanian import dehyphenate_text, fix_albanian_diacritics
from core.ingest.pdf import is_rotated_portrait_scan
from plugins.base import run_plugins

FORBIDDEN_CORE_IMPORTS = frozenset({"mlx", "mlx_vlm", "torch", "transformers", "huggingface_hub", "ollama"})
FIXTURES = Path(__file__).parent / "fixtures"


def test_core_has_zero_ai_dependencies():
    core_root = Path(__file__).resolve().parents[1] / "core"
    py_files = sorted(core_root.rglob("*.py"))
    module_files = [f for f in py_files if f.name != "__init__.py"]
    assert len(module_files) <= 15, f"Core must stay <= 15 module files, got {len(module_files)}"
    for f in py_files:
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_CORE_IMPORTS, f"Forbidden AI import '{top}' in {f}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_CORE_IMPORTS, f"Forbidden AI import '{top}' in {f}"


def test_rotated_270_portrait_scan_not_sliced_in_half(tmp_path: Path):
    # Create a real portrait PDF page (413x589) stored with rotation=270 (just like real Albanian scans!)
    src = pymupdf.open()
    p = src.new_page(width=413, height=589)
    p.insert_text((40, 100), "KAPITULLI I", fontsize=18)
    p.insert_text((40, 150), "Kultura moderne e autenticitetit ne Shqiperi eshte shume e qarte.", fontsize=12)
    pix = p.get_pixmap(dpi=150, alpha=False)
    src.close()

    rot_doc = pymupdf.open()
    rp = rot_doc.new_page(width=413, height=589)
    rp.insert_image(rp.rect, stream=pix.tobytes("png"))
    rp.set_rotation(270)
    assert is_rotated_portrait_scan(rp) is True
    pdf_path = tmp_path / "rotated_270_scan.pdf"
    rot_doc.save(str(pdf_path))
    rot_doc.close()

    res = convert_file(pdf_path, output_format="md", ocr_enabled=True, clean_book_text=True, albanian_fix=True)
    # Must remain 1 upright logical page (NEVER chopped into 2 halves!)
    assert res.doc.metadata.page_count == 1
    assert res.doc.stats.rotated_pages_fixed >= 1
    assert "Kultura moderne" in res.after_text
    assert "Shqipëri" in res.after_text
    assert "është" in res.after_text
    assert "shumë" in res.after_text


def test_inline_and_cross_line_dehyphenation_preserves_dialogue():
    sample = (
        "Mbi botë derdhet drita e njerë- zit dhe megji - thatë laboratorët janë në gjendje "
        "të he - dhin planetin me tole - rances dhe autenti-\ncitetit.\n"
        "- Çfarë?- përsërit Hajnrihu,- i them unë.- Jo, s'ka gjë!"
    )
    cleaned, n = dehyphenate_text(sample)
    assert n >= 5
    assert "njerëzit" in cleaned
    assert "megjithatë" in cleaned
    assert "hedhin" in cleaned
    assert "tolerances" in cleaned
    assert "autenticitetit" in cleaned
    # Dialogue dashes untouched
    assert "- Çfarë?" in cleaned
    assert ",- i them unë.-" in cleaned


def test_margins_footnotes_colophon_heading_guard_and_albanian_diacritics():
    doc = DocumentIR(
        metadata=Metadata(source_format="pdf", source_filename="book.pdf", language="sq", page_count=2),
        blocks=[
            Block(text="OBELISKU I ZI", page=1, bbox=(0.2, 0.03, 0.8, 0.05), is_ocr=True),
            Block(text="Përktheu nga originali Robert Shvarc", page=1, bbox=(0.1, 0.20, 0.8, 0.24), is_ocr=True),
            Block(text="Camc", page=1, bbox=(0.4, 0.30, 0.5, 0.34), is_ocr=True),
            Block(text="Kjo eshte nje kohě e veğantë autenti-", page=1, bbox=(0.1, 0.60, 0.9, 0.62), is_ocr=True),
            Block(text="¹) Shih Charles Taylor, 1991.", page=1, bbox=(0.1, 0.80, 0.8, 0.815), is_ocr=True),
            Block(text="15", page=1, bbox=(0.48, 0.94, 0.52, 0.96), is_ocr=True),
            Block(text="OBELISKU I ZI", page=2, bbox=(0.2, 0.03, 0.8, 0.05), is_ocr=True),
            Block(text="citetit për cdo njerez.", page=2, bbox=(0.1, 0.16, 0.9, 0.18), is_ocr=True),
            Block(text="16", page=2, bbox=(0.48, 0.94, 0.52, 0.96), is_ocr=True),
        ],
    )
    cleaned = clean_document(doc)
    md = cleaned.to_markdown(preserve_structure=True)
    assert cleaned.stats.headers_removed == 2
    assert cleaned.stats.page_numbers_removed == 2
    assert cleaned.stats.footnotes_isolated == 1
    assert "# Përktheu" not in md and "## Përktheu" not in md
    assert "# Camc" not in md and "## Camc" not in md
    assert "është" in md and "një" in md and "kohë" in md and "veçantë" in md and "çdo" in md and "njerëz" in md
    assert "[^1]: Shih Charles Taylor, 1991." in md


@pytest.mark.parametrize("fmt", SUPPORTED_OUTPUT_FORMATS)
def test_core_exports_all_five_formats(tmp_path: Path, fmt: str):
    src_md = tmp_path / "sample.md"
    src_md.write_text("# Kapitulli I\n\nKjo është një provë me shkronjat ë, ç, Ë, Ç.\n", encoding="utf-8")
    out_file = tmp_path / f"out.{fmt}"
    res = convert_file(src_md, output_format=fmt, output_path=out_file)
    assert res.output_path == out_file
    assert out_file.is_file() and out_file.stat().st_size > 20


def test_plugin_fault_isolation():
    class _BrokenPlugin:
        id = "broken_test"
        name = "Broken Plugin"
        hook = "post_clean"

        def is_available(self) -> bool:
            return True

        def transform(self, doc: DocumentIR, config: dict[str, Any]) -> DocumentIR:
            doc.blocks.clear()  # mutates its own clone
            raise RuntimeError("boom")

    doc = DocumentIR(blocks=[Block(text="Teksti origjinal mbetet i paprekur.")])
    out = run_plugins(doc, "post_clean", [_BrokenPlugin()])
    assert len(out.blocks) == 1
    assert out.blocks[0].text == "Teksti origjinal mbetet i paprekur."
    assert out.extensions["_plugin_warnings"][0]["plugin"] == "broken_test"
