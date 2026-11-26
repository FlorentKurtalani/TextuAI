# TextuAI — Agent Architecture & Rules

Local Apple Silicon macOS app: Python 3.12 FastAPI backend + Vanilla HTML/CSS/JS SPA + Native Swift WKWebView `.app`.
Languages: First-class Albanian (`ë`, `ç`, `Ë`, `Ç` strictly preserved) & English.

## Module Ownership (Strict Boundaries)
- `backend/ir.py`: Shared Intermediate Representation (`DocumentIR`, `Block`, `PageLayout`, `CleanStats`).
- `backend/formats/`: Input parsers (`.pdf`, `.epub`, `.mobi`/`.azw3`, `.rtf`, `.txt`, `.md`, `.fdx`, images) & 5 exporters (`.txt`, `.md`, `.pdf`, `.epub`, `.rtf`).
- `backend/cleaner/`: Pass 1 spatial/frequency book cleaner (`spatial.py`) & Pass 2 optional MLX polish (`polish.py`).
- `backend/ocr/`: Unified OCR (`engine.py`), Apple MLX VLM (`mlx_ocr.py`), Apple Vision wrapper (`vision_ocr.py`).
- `backend/api/`: FastAPI endpoints & static SPA mount (`main.py`, `jobs.py`).
- `frontend/`: Obsidian-dark / porcelain-light SPA (`index.html`, `styles.css`, `i18n.js`, `app.js`). Zero npm/bundler bloat.
- `native/`: Swift `vision_ocr.swift`, Cocoa `WKWebView` `TextuAIApp.swift`, icon generator, `build_app.sh`.
- `tests/`: Bilingual fixtures (`tests/fixtures/`) and pytest suites.

## Coding Conventions
- Python 3.12 with `from __future__ import annotations`, strict UTF-8 NFC normalization (`unicodedata.normalize("NFC", ...)`).
- Always use `import pymupdf` (never deprecated `fitz`). Use `/usr/bin/textutil` for `.rtf` read/write.
- Never hardcode absolute user home paths inside Python modules; resolve repo/resource paths dynamically.
- Never modify files outside your assigned module boundary.

## Verification Commands
- All tests: `.venv/bin/pytest -q`
- Format tests: `.venv/bin/pytest tests/test_formats.py -q`
- Cleaner tests: `.venv/bin/pytest tests/test_cleaner.py -q`
- OCR tests: `.venv/bin/pytest tests/test_ocr.py -q`
- API tests: `.venv/bin/pytest tests/test_api.py -q`
- Build native app: `bash native/build_app.sh`
