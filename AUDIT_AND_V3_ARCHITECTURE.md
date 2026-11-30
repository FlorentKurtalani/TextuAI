# TextuAI Forensic Audit & v3.0 Architecture Blueprint (Core-First + Independent Plugins)

> **Audit Mode:** Strictly READ-ONLY inspection of `~/Desktop/TextuAI` (`HEAD = bccae5d`, tag `v2.1.1`) + live read-only diagnostics against real scanned Albanian PDF books in `~/Desktop/Converted books/`. Zero source files, tests, configs, or `/Applications/TextuAI.app` were modified.

---

## 1. Executive Verdict

TextuAI grew from a fast, predictable, ~4,000-LOC local document converter (`v1.0–v1.2`) into a **67-file, 33,679-LOC, 1.1 GB bundle** (`91` installed Python distributions) containing **three competing conversion pipelines**, **three separate metadata/title extractors**, **two competing layout/margin cleaners**, and a **4,220-LOC monolithic `frontend/app.js`**.

Most critically, **100% of the `tests/` suite (`4,685` LOC) tests synthetic computer-generated PDFs**. When tested honestly on real scanned Albanian PDF books (`52-Kritika e arsyes instrumentale.pdf` and `254-Obelisku i zi - Remark.pdf`), the current `v2.1.1` Default 5-Stage Cascade:
- Runs **20.5× to 76.2× slower** than pure Vision + deterministic cleaning (`147.47 s` vs `1.93 s` on 10 logical pages of *Kritika e arsyes instrumentale*; `26.92 s` vs `1.32 s` on *Obelisku i zi*).
- **Slices single portrait pages in half** when a real scanned PDF carries `rotation=270` (`mediabox=413×589`, `rect=589×413`), misclassifying a rotated single page as a 2-page landscape spread.
- **Scrambles dialogue and embeds page numbers (`15`, `16`) into body prose** because `vision_ocr.swift` groups sideways vertical text observations (`h ≈ 0.80`) with `tolerance = max(avgHeight, frag.height) * 0.55 = 0.44` (44% of page height!).
- **Drops paragraphs** (missing the opening paragraph `"Mos më qortoni..."` on *Obelisku i zi*) and promotes colophon lines (`"Përktheu nga originali Robert Shvarc"`, `"Të drejtën ekskluzive të ribotimit..."`) into `#` H1 headings.

**Recommendation:** **GO for Phase 1 (Clean Core v3.0 Rebuild)** — freeze a tiny, untouchable Core (`<= 15` files, `< 3,500` LOC backend, `< 1,500` LOC frontend, `~120 MB` bundle with zero MLX/LLM dependencies) validated against real Albanian & English scanned books BEFORE re-introducing any AI/editorial add-ons as strictly isolated sidecar plugins.

---

## 2. Forensic Codebase & Complexity Audit

### 2.1 Measured Size & Dependency Bloat (`v2.1.1`)

| Subsystem | Files | LOC | Share | Honest Diagnosis |
|---|---:|---:|---:|---|
| `frontend/` (`app.js`, `styles.css`, `index.html`, `i18n.js`) | 4 | **8,985** | 26.7% | `app.js` alone is **4,220 LOC** in one IIFE; couples UI state to 3 backend pipelines & 18+ toggles. |
| `tests/` (all synthetic fixtures & suites) | 17 | **4,685** | 13.9% | 100% synthetic PDFs/strings; zero real-world scanned/rotated Albanian book checks. |
| `backend/formats/` | 6 | **4,095** | 12.2% | `pdf_ingest.py` (1,433 LOC) + `export.py` (1,169 LOC) + `epub_validator.py` (604 LOC) mix Core I/O with KDP/figure/OCR logic. |
| `backend/cognitive/` | 7 | **3,427** | 10.2% | **Legacy v2.0 pipeline** — overlaps heavily with `cascade/` and `metadata/rename.py`. |
| `backend/cleaner/` | 5 | **2,822** | 8.4% | Proven deterministic cleaning (`spatial.py`, `albanian.py`, `footnotes.py`) diluted by `polish.py` (462 LOC MLX). |
| `backend/cascade/` | 8 | **2,503** | 7.4% | **v2.1 pipeline** — duplicates `spatial.py` (`layout_cluster.py` 625 LOC) and `cognitive/` (`stage3_dna.py`, `rover_align.py`). |
| `backend/api/` + `estimator.py` + `prefs.py` + `updater.py` | 6 | **2,267** | 6.7% | `main.py` (1,158 LOC) acts as a giant router juggling `default` vs `custom`, `cascade` vs `cognitive` vs `fast`, checkpoints, metadata drawers, covers, and updaters. |
| `backend/metadata/` | 3 | **1,664** | 4.9% | `rename.py` (**1,270 LOC**) duplicates title/author extraction already implemented in `comprehension.py` (1,054 LOC) and `stage3_dna.py` (331 LOC). |
| `native/` | 6 | **1,571** | 4.7% | Clean native Swift shell (`TextuAIApp.swift` 682 LOC), `vision_ocr.swift` (194 LOC), and packaging scripts. |
| `backend/ocr/` | 4 | **897** | 2.7% | `vision_ocr.py` (152 LOC) is tiny and clean; `mlx_ocr.py` (588 LOC) pulls `mlx-vlm` + `transformers` + `huggingface-hub`. |
| `backend/ir.py` | 1 | **763** | 2.3% | Bloated with `AIAuditReport`, `BookIntelligence`, `Figure`, `Footnote`, and pipeline-specific fields. |
| **TOTAL** | **67** | **33,679** | **100%** | `.venv` = **1.0 GB** (`91` Python packages); `/Applications/TextuAI.app` = **1.1 GB**. |

### 2.2 Competing / Overlapping Execution Paths Exposed

From a single click on **Convert** in `frontend/app.js` -> `POST /api/convert` (`backend/api/main.py:259–425`), a PDF can silently enter **three completely different pipelines**:

1. **Path 1 — 5-Stage Cascade (`backend/cascade/pipeline.py`):** Triggered when `ui_mode == "default"` OR `pipeline_mode == "cascade"` OR (`ui_mode == "custom"` and `force_all_mlx=True`) on `.pdf`.
   - Uses `cascade/layout_cluster.py` (ignores `cleaner/spatial.py` and `cleaner/footnotes.py` completely!).
   - Uses `cascade/stage2_deep.py` -> `mlx_worker.py` subprocess.
   - Uses `cascade/stage3_dna.py` -> calls `cognitive/comprehension.py` fallback + Ollama.
   - Uses `cascade/rover_align.py` -> calls `cleaner/albanian.py` + Ollama.
2. **Path 2 — v2.0 Cognitive 90/9/1 (`backend/cognitive/pipeline.py`):** Triggered when `ui_mode == "custom"` and `pipeline_mode == "cognitive"`.
   - Uses `formats/pdf_ingest.py` (`use_vision_boxes=True`) -> `cleaner/spatial.py` -> `cognitive/comprehension.py` + `suspicious.py` + `edit_veto.py` + `structure_audit.py` -> `cleaner/albanian.py`.
3. **Path 3 — Classic Fast (`formats/ingest.py` + `cleaner/spatial.py`):** Triggered when `ui_mode == "custom"` and `pipeline_mode == "fast"` (or ANY non-PDF file: `.epub`, `.mobi`, `.rtf`, `.txt`, `.md`, `.fdx`, images).
   - Uses `formats/ingest.py` -> `cleaner/spatial.py` + `cleaner/footnotes.py` + `cleaner/albanian.py`.

**Duplication Inventory:**
- **Header/Footer/Page-Number Stripping:** Implemented TWICE (`backend/cleaner/spatial.py` AND `backend/cascade/layout_cluster.py:82–180`).
- **Title/Author/Colophon Extraction:** Implemented THREE TIMES (`backend/metadata/rename.py` 1,270 LOC, `backend/cognitive/comprehension.py` 1,054 LOC, `backend/cascade/stage3_dna.py` 331 LOC).
- **OCR Post-Processing / Heading Classification:** Implemented FOUR TIMES (`formats/pdf_ingest.py:_classify_headings`, `cleaner/spatial.py:_classify_editorial_heading`, `ocr/mlx_ocr.py:postprocess_ocr_book_text`, `cascade/layout_cluster.py:analyze_geometric_layout`).
- **Frontend Mode Confusion:** `frontend/index.html` + `frontend/app.js` expose `Default | Custom`, inside `Custom` expose `Fast (Vision) | Cognitive AI (99.9%)`, AND inside `AI OCR (MLX)` expose `Deep AI (MLX) | Instant (Vision)` + `Force All Pages (MLX)` + `Confidence Threshold` + `Pass 2 Polish (MLX)` + `OCR Proofread`. Users cannot tell which engine actually runs.

---

## 3. Real-Book Failure Evidence (Zero Synthetic Sugarcoating)

Live read-only diagnostics were executed against 2 real scanned Albanian PDF books in `~/Desktop/Converted books/`:
1. **`52-Kritika e arsyes instrumentale.pdf`** (Max Horkheimer — 168 PDF pages, `mediabox=413×589`, `rotation=270`, `rect=589×413`, 0 embedded text, 100% scanned images).
2. **`254-Obelisku i zi - Remark.pdf`** (Erich Maria Remarque — 410 PDF pages, `mediabox=391×589`, `rotation=270`, `rect=589×391`, 0 embedded text, 100% scanned images).

### 3.1 Measured Head-to-Head Timings & Outputs (PDF Pages 1–5)

| Metric | Book 1: *Kritika e arsyes instrumentale* (Path A: v2.1.1 Default) | Book 1 (Path B: Pure Core Vision + Clean) | Book 2: *Obelisku i zi* (Path A: v2.1.1 Default) | Book 2 (Path B: Pure Core Vision + Clean) |
|---|---:|---:|---:|---:|
| **Wall-Clock Time** | **147.47 s** (`S1=114.7s, S2=5.8s, S3=25.0s, S4=1.9s`) | **1.93 s** (**76.2× faster**) | **26.92 s** (`S1=1.1s, S2=3.1s, S3=21.2s, S4=1.5s`) | **1.32 s** (**20.5× faster**) |
| **Free RAM Drop** | `19.7 GB` -> `5.0 GB` (Ollama `gemma4:31b` loaded) | `< 0.3 GB` | `24.9 GB` -> `4.9 GB` (Ollama `gemma4:31b` loaded) | `< 0.3 GB` |
| **Detected `body_line_height`** | **`0.7264`** (broken! should be `~0.018`) | N/A | **`0.5298`** (broken! should be `~0.018`) | N/A |
| **Headers / Page # Stripped** | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` |
| **Broken Hyphens Left** | `0` | `0` | **6** (`va- venë`, `njerë- zit`, `te- tedhjetë`, `për- gindjet`, `vetm- ja`, `konku- tori`) | **6** (same) |
| **Stripped Albanian (`nje`/`shume`)** | `1` (`nje`) | `5` (`nje`) | `0` | `10` |
| **Garbage Headings Promoted** | `## SHTËPIA BOTUESE «"FAN NOLI TIRANË` | `0` | `# Përktheu nga originali Robert Shvarc`, `# Të drejtën ekskluzive të ribotimit...` | `0` |
| **Data Loss / Scrambled Prose** | Minor colophon join | None | **Dropped opening paragraph** (`"Mos më qortoni..."`) | Preserved opening paragraph |

### 3.2 Concrete Root Causes Found (Exact File + Line)

1. **Defect #1 (CRITICAL) — Rotated Single-Page Scans Misclassified as 2-Page Landscape Spreads**
   - **Where:** `backend/formats/pdf_ingest.py:427–429` (`_is_landscape_spread`) and `pdf_ingest.py:512–530` (`_render_page_halves_for_ocr`).
   - **Evidence:** Both *Kritika* and *Obelisku* have `rotation=270` with `mediabox=413×589` (single portrait page!). PyMuPDF exposes `page.rect = 589×413`, so `width > height * 1.15` triggers **blindly**, slicing a single sideways page in half horizontally and producing sideways half-images.
   - **Root Cause:** `_is_landscape_spread()` never checks `page.rotation` (nor compares rendered aspect ratio vs true text orientation).

2. **Defect #2 (CRITICAL) — Sideways Text Causes `vision_ocr.swift` to Merge 44% of Page Height & Scramble Dialogue**
   - **Where:** `native/vision_ocr.swift:42–66` (`groupAndSortLinesDetailed`).
   - **Evidence:** On body pages 11–15 of *Obelisku i zi*, Vision returned vertical text observations with `bbox = [0.5449, 0.1292, 0.3305, 0.8000]` (`h = 0.80`!). Line 46 computed `tolerance = max(avgHeight, frag.box.height) * 0.55 = 0.44`, merging lines across 44% of the page. Output scrambled dialogue (`"- Të madhin,- ma pret Hajnrihu ... - Qysh? A të prej graniti suedez..."`) and buried page numbers `15` and `16` inside body paragraphs.
   - **Root Cause:** Neither `pdf_ingest.py` nor `vision_ocr.swift` detects/normalizes 90°/270° rotated scan orientation before line grouping, AND `groupAndSortLinesDetailed` assumes every fragment's `height` is a single horizontal line height without clamping.

3. **Defect #3 (HIGH) — Inline Broken Hyphens (`njerë- zit`, `tole - rances`, `megji - thatë`) Survive Cleaning**
   - **Where:** `backend/cleaner/albanian.py` (`dehyphenate_text`) and `backend/cascade/layout_cluster.py` (`_join_reflowed_lines`).
   - **Evidence:** 6 broken hyphens survived on pages 1–5 of *Obelisku i zi* (`va- venë`, `njerë- zit`, `te- tedhjetë`, `për- gindjet`, `vetm- ja`, `konku- tori`, plus `tole - rances`, `megji - thatë`, `he - dhin`).
   - **Root Cause:** OCR emits spaces around soft hyphens *inside* joined lines (`word- next` and `word - next`), while de-hyphenation predominantly targets `word-\nnext` across explicit newlines.

4. **Defect #4 (HIGH) — 114.7-Second Stage 1 Hang/Spike & 21–25s Ollama Overhead for Preview**
   - **Where:** `backend/cascade/stage3_dna.py` & `backend/cascade/layout_cluster.py`.
   - **Evidence:** Loading Ollama `gemma4:31b` consumed ~15–20 GB RAM (`24.9 GB` -> `4.9 GB` free) and added **21–25 seconds** of latency even on a 5-page Preview, while producing dirty metadata (`translator='nga germanishtja: Gago Karakashi'`, `publisher='«"FAN NOLI TIRANË'`, `translator='nga originali Robert Shvarc'`) and still failing to beat pure Vision on prose integrity.

5. **Defect #5 (HIGH) — False Confidence from 100% Synthetic Pytest Suite**
   - **Where:** `tests/` (17 files, 4,685 LOC).
   - **Evidence:** All 92+ tests pass while real rotated Albanian scans get sliced in half, scrambled, and drop paragraphs.

---

## 4. Keep / Simplify / Move-to-Plugin Triage Table

| Existing File / Module | LOC | Bucket | Rationale & v3.0 Destination |
|---|---:|---|---|
| `native/TextuAIApp.swift` | 682 | **KEEP AS-IS** | Rock-solid native arm64 Cocoa + `WKWebView` shell, draggable topbar, `NSSavePanel`, zero Terminal window. |
| `native/vision_ocr.swift` | 194 | **EXTRACT & SIMPLIFY FOR CORE** | Proven 0.13s/page native Apple Vision OCR; add 90°/270° orientation auto-fix + clamped line-height tolerance. |
| `native/make_icon.py`, `frontend/assets/*.svg` | ~150 | **KEEP AS-IS** | Official 5-color open-book Braun/Apple 2030 icon & brand assets. |
| `native/build_app.sh`, `native/make_dmg.sh` | 515 | **KEEP AS-IS (TRIM DEPS)** | Portable relocatable `.app` + UDZO DMG packager; removing `mlx-vlm` shrinks `.app` from **1.1 GB -> ~150 MB**. |
| `backend/ir.py` | 763 | **EXTRACT & SIMPLIFY FOR CORE** | Slim down to immutable `DocumentIR`, `Block`, `Metadata`, `CleanStats` (~180 LOC); plugin payloads live in `ir.extensions: dict[str, Any]`. |
| `backend/formats/ingest.py` | 603 | **EXTRACT & SIMPLIFY FOR CORE** | Clean parsers for `.epub`, `.mobi`/`.azw3`, `.rtf`, `.txt`, `.md`, `.fdx`, and images. |
| `backend/formats/pdf_ingest.py` | 1,433 | **EXTRACT & SIMPLIFY FOR CORE** | Split into crisp `core/ingest/pdf.py` (~350 LOC): digital text + orientation-aware Vision OCR + adaptive spread split ONLY when genuinely unrotated 2-page spread. |
| `backend/formats/export.py` | 1,169 | **EXTRACT & SIMPLIFY FOR CORE** | Clean 5-format exporter (`TXT`, `MD`, `PDF`, `EPUB`, `RTF`) reading `DocumentIR` (~550 LOC). |
| `backend/cleaner/spatial.py` | 870 | **EXTRACT & SIMPLIFY FOR CORE** | Single authoritative deterministic cleaner (margin headers/footers, page numbers, reflow, headings, cross-page stitch). |
| `backend/cleaner/albanian.py` | 845 | **EXTRACT & SIMPLIFY FOR CORE** | Deterministic Albanian `ë/ç` hygiene, inline + cross-line Unicode de-hyphenation (`word- next`, `word - next`, `word-\nnext`), stray non-Latin ornament strip. |
| `backend/cleaner/footnotes.py` | 610 | **EXTRACT & SIMPLIFY FOR CORE** | Deterministic bottom-band footnote isolation & Markdown `[^n]` / EPUB3 pop-up footnotes. |
| `backend/ocr/vision_ocr.py` | 152 | **EXTRACT & SIMPLIFY FOR CORE** | Thin subprocess wrapper around `native/bin/vision_ocr`. |
| `backend/api/main.py` & `jobs.py` | 1,557 | **EXTRACT & SIMPLIFY FOR CORE** | Slim FastAPI server (~300 LOC) with ONE linear pipeline + clean plugin hook runner. |
| `frontend/index.html`, `app.js`, `styles.css`, `i18n.js` | 8,985 | **EXTRACT & SIMPLIFY FOR CORE** | Rebuild lean Braun/Apple 2030 SPA (< 1,800 LOC total): calm Core Converter main screen + collapsible `Modules` drawer for plugins. |
| `backend/ocr/mlx_ocr.py` | 588 | **MOVE TO PLUGIN (`plugins/mlx_ocr/`)** | Heavy optional Deep AI OCR (isolated subprocess, optional download, zero Core dependency). |
| `backend/cognitive/ollama_client.py`, `comprehension.py`, `edit_veto.py` | 2,098 | **MOVE TO PLUGIN (`plugins/ollama_ai/`)** | Optional local LLM Book DNA + constrained EditVeto proofreader (disabled by default; never slows Core). |
| `backend/metadata/cover.py` | 355 | **MOVE TO PLUGIN (`plugins/auto_cover/`)** | Clean, decoupled Swiss/Braun EPUB/PDF cover generator. |
| `backend/metadata/rename.py` | 1,270 | **MOVE TO PLUGIN (`plugins/smart_rename/`)** | Simplify to ~250 LOC Kindle/Custom filename formatter reading `doc.metadata`. |
| `backend/formats/epub_validator.py` | 604 | **MOVE TO PLUGIN (`plugins/kdp_validator/`)** | Post-export Kindle KDP EPUB3 validator plugin. |
| `backend/updater.py` | 375 | **MOVE TO PLUGIN (`plugins/updater/`)** | Independent zero-account GitHub Releases update checker. |
| `backend/cascade/*` (all 8 files) | 2,503 | **RETIRE / ARCHIVE** | Redundant 5-stage orchestrator that duplicated `spatial.py` and caused the v2.1 regressions. Keep only `checkpoints.py` idea if MLX plugin needs resumability. |
| `backend/cognitive/pipeline.py`, `suspicious.py`, `structure_audit.py` | 1,283 | **RETIRE / ARCHIVE** | Over-engineered 90/9/1 orchestration; replace with simple opt-in `plugins/ollama_ai/`. |
| `backend/cleaner/polish.py` | 462 | **RETIRE / ARCHIVE** | Superseded by opt-in `plugins/ollama_ai/`. |
| `backend/estimator.py` | 222 | **RETIRE / ARCHIVE** | Unnecessary UI clutter once Core Vision runs at ~0.15s/page. |

---

## 5. TextuAI v3.0 Clean Architecture Blueprint (Core-First + Plugins)

### 5.1 Untouchable Core Tree (`<= 14` Python files, zero AI dependencies)

```text
core/
├── ir.py                  # Immutable DocumentIR, Block, Metadata, CleanStats, extensions dict (~180 LOC)
├── pipeline.py            # ONE linear pipeline: Ingest -> Clean -> [Plugins] -> Export (~140 LOC)
├── vision_ocr.py          # Native Apple Vision OCR wrapper + orientation auto-detection (~140 LOC)
├── ingest/
│   ├── __init__.py        # Format dispatcher by extension (~60 LOC)
│   ├── pdf.py             # Digital + Vision OCR + rotation-safe spread split (~350 LOC)
│   ├── ebooks.py          # EPUB + MOBI/AZW3 (~220 LOC)
│   ├── text_docs.py       # RTF (textutil), TXT, MD, FDX (~220 LOC)
│   └── images.py          # PNG, JPG, HEIC, TIFF, WEBP via Vision OCR (~90 LOC)
├── clean/
│   ├── __init__.py        # Single clean_document() entrypoint (~60 LOC)
│   ├── margins.py         # Repeating header/footer & page-number removal (~220 LOC)
│   ├── reflow.py          # Paragraph reflow, headings, footnote isolation (~280 LOC)
│   └── albanian.py        # UTF-8 NFC, inline + cross-line de-hyphenation, ë/ç hygiene (~250 LOC)
└── export/
    ├── __init__.py        # Format dispatcher (TXT, MD, PDF, EPUB, RTF) (~60 LOC)
    └── exporters.py       # Clean 5-format writers reading DocumentIR (~520 LOC)
```

**Core Invariants (Enforced by Architecture):**
1. **Zero AI Imports:** `core/` NEVER imports `mlx`, `mlx_vlm`, `torch`, `transformers`, `huggingface_hub`, or `ollama`. Core boots in `< 0.3s` and converts 10 scanned pages in `< 2.5s` using `< 300 MB` RAM.
2. **Single Linear Flow:** Every file type follows the exact same 3-step Core pipeline: `ingest(path) -> DocumentIR` -> `clean(doc) -> DocumentIR` -> `export(doc, fmt, out_path)`.
3. **Orientation-First Scanning:** Before any spread check or Vision call, `core/ingest/pdf.py` resolves `page.rotation` + checks Vision observation orientation (`median(w) < median(h)` detects 90°/270° rotated scans automatically and rotates the rendered image upright BEFORE OCR!).

### 5.2 Strict Independent Sidecar Plugin Contract (`plugins/`)

```text
plugins/
├── base.py                # Immutable Plugin protocol & safe isolated runner (~90 LOC)
├── auto_cover/            # Swiss/Braun minimalist cover generator (EPUB/PDF)
├── smart_rename/          # Kindle & Custom filename formatter
├── kdp_validator/         # Post-export Kindle KDP EPUB3 validator
├── mlx_ocr/               # Optional isolated-subprocess Apple MLX Deep OCR
├── ollama_ai/             # Optional local Ollama Book DNA & EditVeto proofreader
└── updater/               # Zero-account GitHub Releases update checker
```

**Plugin Contract (`plugins/base.py`):**
```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Literal, Protocol
from core.ir import DocumentIR

PluginHook = Literal["pre_clean", "post_clean", "post_export"]

class TextuPlugin(Protocol):
    id: str                      # e.g. "auto_cover", "mlx_ocr", "ollama_ai"
    name: str
    hook: PluginHook             # Exact lifecycle slot

    def is_available(self) -> bool: ...
    def transform(self, doc: DocumentIR, config: dict[str, Any]) -> DocumentIR: ...
```
- **Hard Isolation Rules:**
  - Plugins receive a **deep-copied / immutable `DocumentIR`** and return a new `DocumentIR` (writing plugin telemetry ONLY into `doc.extensions[plugin.id]`).
  - Every plugin call runs inside a **fault-isolating wrapper** (`try/except` + timeout): if a plugin crashes, times out, or is uninstalled, the Core conversion **still succeeds 100%** and logs a non-fatal warning in `doc.extensions["_warnings"]`.
  - When a plugin is OFF (the default), it is **never imported** and adds **0 ms** and **0 MB RAM**.

### 5.3 Simplified Monochrome Braun / Apple 2030 UI

- **Main Screen (Radical Simplicity — Core Only):**
  - Topbar: Logo + `TextuAI` (draggable), `EN | SQ`, Theme toggle, **`Modules`** pill button (opens the optional Plugin Drawer).
  - Left Sidebar (Core Converter):
    1. File Queue (`Drop / Add / Clear`)
    2. `Output Format` (5 pills: `TXT · MD · PDF · EPUB · RTF`)
    3. `Pages` (optional range for PDFs)
    4. Two clean Core toggles ONLY: `Clean Book Text` (ON) and `Apple Vision OCR` (ON)
    5. Primary CTA: **`Convert`** + **`Preview 1–3`** + **`Stop`**
  - Right Pane: `Split Diff` | `After` | `Before` + `Copy` / `Download` / `Reveal in Finder`.
- **Optional `Modules / Extensions` Drawer (Completely Separate):**
  - Clean slide-over drawer listing independent plugins with simple ON/OFF switches (`Auto Cover`, `Smart Rename`, `Kindle KDP Validator`, `Deep MLX OCR`, `Local Ollama AI`, `Check for Updates`).
  - Turning all plugins OFF leaves the main workspace 100% clean, calm, and identical to v1.0's speed and clarity.

### 5.4 Real-Book Golden Regression Strategy (Outside Git)

Never trust synthetic tests alone again. Introduce a two-tier test gate:
1. **Public CI Suite (`tests/core/`):** Fast deterministic unit tests for every Core invariant (including **real-world rotated `rotation=270` PDFs**, inline `word- next` / `word - next` hyphens, Albanian `ë/ç`, headers/page numbers, footnotes, all 5 exports).
2. **Local Private Real-Book Golden Harness (`scripts/verify_real_books.py`, reading local books outside git from `~/Desktop/Converted books/`):**
   - Runs Core v3.0 on pages 1–15 of 2–3 real Albanian scanned books and asserts hard quality gates:
     * Wall-clock time `<= 3.0 s` per 10 scanned pages (`<= 0.30 s/page`).
     * `0` sliced single pages on `rotation=270` scans; `median_line_height` in `[0.010, 0.040]`.
     * `0` standalone page numbers leaked into body text on body pages 10–15.
     * `<= 1` broken inline hyphen per 10 pages.
     * `0` dropped opening paragraphs vs raw Vision text.
   - Must pass **before** any `.app` / `.dmg` build is tagged or released.

---

## 6. Phased Build Plan (Zero-Regression Execution)

| Phase | Scope | Exit Gate (Must Pass Before Moving On) |
|---|---|---|
| **Phase 1 — Untouchable Core v3.0** | Build `core/` (`<= 14` files), fix `rotation=270` orientation in `pdf.py` & `vision_ocr.swift`, fix inline broken hyphens (`njerë- zit`, `megji - thatë`), build lean Core UI + `Modules` shell, archive legacy `cognitive/` + `cascade/`. | All Core unit tests pass + **Real-Book Golden Harness passes on *Kritika* & *Obelisku*** (`< 2.5s` / 10 pages, upright text, clean headers/page numbers, zero dropped paragraphs, zero scrambled dialogue). |
| **Phase 2 — Zero-AI Utility Plugins** | Port `auto_cover`, `smart_rename`, `kdp_validator`, and `updater` into `plugins/` behind `TextuPlugin` protocol. | Core works identically with all plugins deleted; each plugin passes isolated unit tests. |
| **Phase 3 — Optional Local AI Plugins** | Port `mlx_ocr` (isolated subprocess) and `ollama_ai` (`think: false`, 45s timeout, 5% word-diff veto) as opt-in sidecar plugins. | Zero RAM collision verified via `vm_stat`; disabling AI plugins restores `< 2.5s` Core speed instantaneously. |
| **Phase 4 — Native v3.0 Packaging** | Rebuild `/Applications/TextuAI.app` + `TextuAI-AppleSilicon.dmg` (slim Core bundle) + publish v3.0.0. | Live macOS app QA on real Albanian books + privacy audit (`0` personal paths/emails). |
