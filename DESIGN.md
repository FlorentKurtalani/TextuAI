# TextuAI — System Architecture & Design Specification

## 1. Philosophy & Stack (Zero Bloat, 100% Local Apple Silicon)
- **Target Hardware:** Apple Silicon MacBook Pro (verified on Apple M6, 32 GB Unified Memory, macOS 27.2.1).
- **Zero-Bloat Architecture:**
  - **Backend:** Python 3.12 (`uv`-managed `.venv`) running FastAPI + Uvicorn on `127.0.0.1` (ephemeral or configured local port).
  - **Frontend:** Vanilla HTML5 / CSS3 / ES2022 SPA served directly by FastAPI — zero Node/npm build toolchain, instant load, crisp 180ms transitions.
  - **Native macOS Shell (`/Applications/TextuAI.app`):** Compiled Swift 6 Cocoa + `WKWebView` binary (~100 KB) that boots the local FastAPI backend silently (zero Terminal window), waits for `/api/health` (< 1.5s), renders the studio UI with unified dark obsidian titlebar, handles native file dialogs (`⌘O`), `Reveal in Finder`, drag-and-drop, and cleanly terminates the backend on quit.
  - **1-Click Workspace Launcher:** `~/Desktop/TextuAI/TextuAI.app` alias/launcher symlink pointing to `/Applications/TextuAI.app`.

## 2. Local AI OCR Engine (Apple MLX + Apple Vision)
- **Primary Deep AI Model:** `mlx-community/GLM-OCR-4bit` (0.9B parameters, MIT License, ~1.25 GB on disk, native `glm_ocr` architecture in `mlx-vlm>=0.8.1`). Optional upgrade/alternate preset: `mlx-community/PaddleOCR-VL-1.5-8bit` (0.9B, Apache 2.0, ~1.10 GB).
- **Zero-Latency Fallback & Instant Mode:** Native compiled Swift CLI (`native/bin/vision_ocr`) invoking macOS `VNRecognizeTextRequest` (`.accurate` recognition level with language correction + `CGImageSource` supporting PNG, JPEG, HEIC, TIFF, WebP).
- **Smart PDF Page Routing (`backend/formats/pdf_ingest.py`):**
  - Digital pages: extract text blocks + `(x0, y0, x1, y1)` bounding boxes, font size, bold flags via `pymupdf`.
  - Scanned pages (very low extractable text density with raster coverage): render at 220 DPI and send to OCR engine.
  - Hybrid pages (digital text + embedded raster images >= 120×60 px): extract digital text AND extract embedded images in vertical reading order, routing each embedded image through the OCR engine.

## 3. Shared Intermediate Representation (`backend/ir.py`)
All text is strictly UTF-8 NFC normalized (`unicodedata.normalize("NFC", text)`) to guarantee lossless preservation of Albanian diacritics (`ë`, `ç`, `Ë`, `Ç`) and English prose.
- `DocumentIR`: `metadata: DocumentMetadata`, `blocks: list[TextBlock]`, `raw_markdown: str`, `clean_stats: CleanStats`.
- `TextBlock`: `kind` (`heading`, `paragraph`, `list_item`, `blockquote`, `code`, `hr`, `scene_heading`, `action`, `character`, `parenthetical`, `dialogue`, `transition`), `text`, `level`, `page`, `bbox`, `page_width`, `page_height`, `font_size`, `is_bold`, `is_ocr`.
- Renderers: `to_markdown()`, `to_plain_text()`, `to_html_body()`.

## 4. Format Pipeline (`backend/formats/`)
- **Inputs (7 document families + images):**
  - `.pdf` (`pymupdf` Smart Page Router)
  - `.epub` (`ebooklib` + `beautifulsoup4`)
  - `.mobi`, `.azw3` (`mobi.extract` + `beautifulsoup4`)
  - `.rtf` (macOS `/usr/bin/textutil -convert html -stdout`)
  - `.fdx` (Final Draft XML parser preserving Scene Heading, Action, Character, Parenthetical, Dialogue, Transition)
  - `.txt`, `.md` (direct UTF-8 NFC ingestion; `.md` parses headings, lists, blockquotes, code blocks)
  - Images: `.png`, `.jpg`, `.jpeg`, `.heic`, `.tiff`, `.webp` (`pillow` + `pillow-heif` → OCR engine)
- **Outputs (strictly 5):**
  - `.txt`: clean UTF-8 NFC text with screenplay indentation when applicable.
  - `.md`: clean structured GitHub-Flavored Markdown.
  - `.pdf`: clean typographic layout via `pymupdf.Story` embedding macOS native `NewYork.ttf` / `SFNS.ttf` / `Arial.ttf` (full Unicode `ë`/`ç` support).
  - `.epub`: valid EPUB3 package via `ebooklib` with clean stylesheet, TOC, and UTF-8 chapters.
  - `.rtf`: native macOS `/usr/bin/textutil -convert rtf` from semantic UTF-8 HTML.

## 5. Book & PDF Body-Text Cleaner (`backend/cleaner/`)
- **Pass 1 (`spatial.py` — Deterministic Spatial + Frequency Filter):**
  - Top margin band (`y1 <= 0.11 * page_height`) & bottom margin band (`y0 >= 0.89 * page_height`).
  - Frequency analysis across pages (with digit normalization): removes repeating running headers/footers appearing on >= 40% of pages (minimum 2 pages for multi-page documents).
  - Standalone Arabic (`1`, `47`, `- 12 -`, `Page 4`) and Roman (`ii`, `iv`, `xii`, `XIV`) page numbers in top/bottom margin bands.
  - Cross-line hyphenation de-splitting (`arki-\ntekturën` → `arkitekturën`, `documen-\ntation` → `documentation`, `përpun-\nimit` → `përpunimit`), respecting true compound words and preserving Albanian `ë`/`ç`.
  - Records exact counts in `CleanStats`: `headers_removed`, `footers_removed`, `page_numbers_removed`, `hyphens_joined`, `paragraphs_repaired`.
- **Pass 2 (`polish.py` — Optional Local MLX Polish):**
  - Joins soft-wrapped broken paragraphs while preserving headings, screenplay cues, and list items.
  - When MLX polish is explicitly requested and model is ready, runs conservative local cleanup that strictly verifies Albanian diacritics (`ë`, `ç`, `Ë`, `Ç`) are never stripped.

## 6. REST API Contract (`backend/api/main.py`)
- `GET /api/health` → `{ status: "ok", version, chip, memory_gb, mlx_available, vision_available, active_model, model_downloaded }`
- `GET /api/models` → list of supported MLX OCR models with `{ id, name, size_mb, license, downloaded, downloading, progress, status, is_active }`
- `POST /api/models/download` `{ model_id }` → starts background download with live progress tracking.
- `GET /api/models/status/{model_id:path}` → live download progress `{ status, progress, downloaded_mb, total_mb, error }`.
- `POST /api/models/select` `{ model_id }` → switches active MLX model.
- `POST /api/convert` (multipart form: `file`, `output_format` in `txt|md|pdf|epub|rtf`, `clean_book_text` bool, `ocr_mode` in `mlx|vision|auto|off`, `preserve_structure` bool, `mlx_polish` bool, `output_dir` optional) → returns `{ job_id, filename, output_filename, output_path, output_format, before_text, after_text, stats, metadata, duration_ms }`.
- `POST /api/batch` (multipart form: `files[]`, same options) → converts all files, returns `{ batch_id, results: [...], total_duration_ms }`.
- `GET /api/download/{job_id}` → streams converted output file with proper MIME type & `Content-Disposition`.
- `POST /api/reveal` `{ path }` → opens macOS Finder selecting the file (`open -R <path>`), validated against allowed output directory.

## 7. Visual Design Tokens ("Steve Jobs in 2030" — Inspired by 1564)
- **Typography:** `-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", sans-serif`; Mono: `"SF Mono", "Menlo", monospace`.
- **Dark Mode (Default — Obsidian Studio):**
  - `--bg-canvas: #0A0A0C`
  - `--bg-surface: #121216`
  - `--bg-elevated: #19191F`
  - `--border-hairline: rgba(255, 255, 255, 0.08)`
  - `--border-strong: rgba(255, 255, 255, 0.16)`
  - `--text-primary: #F5F5F7`
  - `--text-secondary: #9898A3`
  - `--text-muted: #5E5E6A`
  - `--accent: #EAEAF0` (monochrome titanium primary button with crisp dark ink)
  - `--accent-ink: #0A0A0C`
  - `--status-ok: #34D399`
  - `--diff-del-bg: rgba(239, 68, 68, 0.13)`, `--diff-add-bg: rgba(52, 211, 153, 0.13)`
- **Light Mode (Porcelain Studio):**
  - `--bg-canvas: #F9F9F7`
  - `--bg-surface: #FFFFFF`
  - `--bg-elevated: #F2F2EE`
  - `--border-hairline: rgba(15, 15, 18, 0.08)`
  - `--border-strong: rgba(15, 15, 18, 0.18)`
  - `--text-primary: #111114`
  - `--text-secondary: #5A5A65`
  - `--text-muted: #8E8E99`
  - `--accent: #111114`
  - `--accent-ink: #FAFAFA`
- **Motion:** `180ms cubic-bezier(0.22, 1, 0.36, 1)`.
- **Keyboard Shortcuts:** `⌘O` (open files), `⌘Enter` (convert), `⌘S` (save/download current output).
- **Instant i18n (`EN / SQ`):** Every label, status pill, button, counter, and tooltip translates cleanly between native English and natural Albanian (`ë`/`ç`).
