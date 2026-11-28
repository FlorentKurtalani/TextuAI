# TextuAI — Build & End-to-End Verification Report

**Date:** 2026-11-26  
**Host Hardware:** Apple M6 (arm64), 32 GB Unified Memory, macOS 27.2.1  
**Workspace:** `~/Desktop/TextuAI`  
**Installed App:** `/Applications/TextuAI.app` (plus 1-click launcher `~/Desktop/TextuAI/TextuAI.app`)

---

## 1. App Boot, Health & Native macOS Verification

| Check | Status | Measured Result |
| --- | --- | --- |
| 1-click launch (`/Applications/TextuAI.app`) | **PASS** | Warm boot **0.86s** (cold post-rebuild **3.44s**); zero Terminal windows (`TERMINAL_OPENED=0`) |
| Health check (`GET /api/health`) | **PASS** | HTTP 200: `{"status":"ok","chip":"Apple M6","memory_gb":32,"mlx_available":true,"vision_available":true,"active_model":"mlx-community/GLM-OCR-4bit","model_downloaded":true,"native":true}` |
| Clean shutdown (`⌘Q` / Quit) | **PASS** | Child `uvicorn` process terminates cleanly; zero orphan processes |
| EN / SQ instant UI toggle | **PASS** | Verified in live Apple `WKWebView`; 88/88 EN & SQ keys active (`ë`/`ç` rendered cleanly) |
| Obsidian Dark / Porcelain Light toggle | **PASS** | `#0A0A0C` Obsidian ↔ `#F9F9F7` Porcelain verified via live WebKit snapshots |
| Console / JS runtime errors | **PASS** | `0` console errors, `0` uncaught exceptions, `0` unhandled rejections |
| Code signature & `Info.plist` | **PASS** | `plutil -lint` OK; ad-hoc signed native binaries (`TextuAI` 152K, `vision_ocr` 96K, `TextuAI.icns` 320K) |

---

## 2. Full Format Conversion Matrix (7 Document Inputs + Embedded-Image PDF OCR → 5 Outputs)

Every cell below was verified end-to-end by converting the synthetic bilingual fixture (Albanian `ë, ç, Ë, Ç` + English), checking non-empty output size, re-opening the generated artifact (`pymupdf`, `ebooklib`, `/usr/bin/textutil`, UTF-8), and verifying 100% diacritic preservation:

| Input Format | `TXT` | `MD` | `PDF` | `EPUB` | `RTF` | Albanian `ë/ç/Ë/Ç` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PDF (digital book)** | PASS | PASS | PASS | PASS | PASS | 100% intact |
| **EPUB** | PASS | PASS | PASS | PASS | PASS | 100% intact |
| **MOBI** | PASS | PASS | PASS | PASS | PASS | 100% intact |
| **RTF** | PASS | PASS | PASS | PASS | PASS | 100% intact |
| **TXT** | PASS | PASS | PASS | PASS | PASS | 100% intact |
| **MD** | PASS | PASS | PASS | PASS | PASS | 100% intact |
| **FDX (Final Draft XML)** | PASS | PASS | PASS | PASS | PASS | 100% intact |
| **PDF + Embedded Image (MLX OCR)** | PASS | PASS | PASS | PASS | PASS | 100% intact |

Standalone image ingestion (`.png`, `.jpg`, `.webp`, `.tiff`, `.heic`) was also verified end-to-end via `pillow-heif` + OCR.

---

## 3. Book & PDF Body-Text Cleaner Verification (`book_bilingual.pdf`)

Tested on a 5-page bilingual Albanian/English book PDF with repeating top title headers (`KRONIKA E GURIT — CHRONICLE IN STONE`), repeating bottom footers (`BOTIM AKADEMIK • TIRANË`), Roman (`ii`, `iii`) & Arabic (`1`, `2`, `3`) page numbers, and 9 hyphenated line breaks (`arki-tekturën`, `documen-tation`, `përpun-imit`, `distrac-ting`, `ndri-çonin`, `manu-scripts`, `Për-ndryshe`, `diacri-tics`, `trans-cription`):

- **Running headers removed:** `5 / 5`
- **Running footers removed:** `5 / 5`
- **Roman & Arabic page numbers removed:** `5 / 5`
- **Hyphenated line splits rejoined:** `9 / 9`
- **Wrapped paragraphs repaired:** `10` (separate Albanian and English paragraphs strictly preserved)
- **Before / After preview:** `raw_markdown` retains original headers/footers/page numbers while cleaned `after_text` removes all of them and displays exact stat chips in both EN and SQ.

---

## 4. Apple MLX Local OCR & Apple Vision Fallback

- **Active MLX Model:** `mlx-community/GLM-OCR-4bit` (0.9B parameters, MIT license)
- **Local Disk Size:** `1,196.0 MB` (~1.17 GB in `~/.cache/huggingface/hub`)
- **Additional In-App Catalog Models:** `mlx-community/GLM-OCR-8bit` (~1.55 GB, MIT) and `mlx-community/PaddleOCR-VL-1.5-8bit` (~1.07 GB, Apache 2.0) — downloadable in 1 click via the in-app Model Manager with live progress bar.
- **Measured Speed (Apple M6, Metal GPU):**
  - Single blurred Albanian+English scan (`scan_sample.png`): **2.39s** (`100%` character accuracy on `Çështja`, `Është`, `ë`, `ç`, `Ë`, `Ç`, and English prose).
  - 2-page hybrid PDF (`scanned_blurred.pdf`: Page 1 full blurred scan + Page 2 digital text with embedded blurred image): **6.82s** cold load + inference (`ocr_pages=1`, `ocr_embedded_images=1`), **100% exact recovery** of both the scanned page and embedded figure (`Shënim i Skanuar`, `përpikmëri`, `Çdo`, `Embedded PDF figure text`).
- **Apple Vision Fallback (`native/bin/vision_ocr`):**
  - Runs `VNRecognizeTextRequest` (`.accurate` + language correction) natively in **531 ms** for the entire 2-page hybrid PDF, automatically engaged in `Instant (Vision)` mode or whenever MLX weights are absent/disabled.

---

## 5. Automated Test Suite & Bugs Fixed During Verification

- **Full Pytest Suite:** `.venv/bin/pytest -q` → **49 passed, 0 failed** (`7.71s`) across `test_formats.py`, `test_cleaner.py`, `test_kindle_reflow.py`, `test_ocr.py`, and `test_api.py`.
- **Real Bugs Caught & Fixed During Verification:**
  1. **macOS Desktop TCC stall when launching `/Applications/TextuAI.app`:** Launching `.venv/bin/python` directly from `~/Desktop/TextuAI` triggered macOS TCC folder gating. Fixed by making `/Applications/TextuAI.app` self-contained (`Contents/Resources/runtime/` using APFS copy-on-write `cp -cR` for `.venv` + bundled `backend/` and `frontend/`) and routing default outputs to `~/Library/Application Support/TextuAI/Outputs`. Result: zero TCC prompts and **0.86s** warm boot.
  2. **Multi-line paragraph merging in `backend/cleaner/spatial.py`:** For multi-line `pymupdf` paragraph blocks, `box_h = py1 - py0` spanned the full block height rather than a single line height, causing adjacent paragraphs separated by a 22pt gap to merge. Fixed by bounding `line_h = min(box_h, font_size * 1.35)` when `font_size` is known. Verified distinct Albanian & English paragraphs stay separated while wrapped lines rejoin cleanly.
  3. **PDF Unicode CMap fidelity (`backend/formats/export.py`):** Verified macOS system fonts (`Georgia.ttf`, `HelveticaNeue.ttc`, `Menlo.ttc`) via `pymupdf.Story` so `ë`, `ç`, `Ë`, `Ç` round-trip identically when extracted back from exported PDFs.

---

## 6. Kindle-Grade Reflowable Book, Heading/TOC & Footnote Pipeline

Verified on the 4-page bilingual synthetic book fixture [`tests/fixtures/kindle_book_test.pdf`](tests/fixtures/kindle_book_test.pdf) (wide 96pt PDF margins, 2× H1 chapters, 2× H2 subheadings, 1× H3 section, repeating headers/footers, Roman `iv` + Arabic `1–3` page numbers, 3 sentences broken across pages including cross-page hyphenation and proper-noun continuation, and 4 bottom-of-page footnotes under horizontal separator rules with raised superscripts, `[3]`, and `*` markers + Albanian `ë/ç/Ë/Ç`):

| Target Format | Status | Verified Capabilities |
| --- | :---: | --- |
| **EPUB3 (Kindle-ready)** | **PASS** | Zero fixed PDF margins (`margin: 0; padding: 0; width: auto`), H1 chapter splitting (`chap_01.xhtml`, `chap_02.xhtml`), nested clickable TOC (`nav.xhtml` + `toc.ncx` with H1/H2/H3 anchors), Kindle pop-up footnotes (`epub:type="noteref"` → `<aside epub:type="footnote">` + backlinks), zero footnotes inside body prose, 100% `ë/ç/Ë/Ç` |
| **Markdown (`.md`)** | **PASS** | `#` / `##` / `###` hierarchy preserved, seamless cross-page reflow, standard `[^1]`..`[^4]` inline + `[^1]:`..`[^4]:` definitions, 100% `ë/ç/Ë/Ç` |
| **Plain Text (`.txt`)** | **PASS** | Continuous reflowed paragraphs, `[1]`..`[4]` references, dedicated `--- Shënime / Notes ---` section, zero footnotes inline, 100% `ë/ç/Ë/Ç` |
| **RTF (`.rtf`)** | **PASS** | Valid native `textutil` RTF with dedicated Notes section, stitched prose, 100% `ë/ç/Ë/Ç` |
| **PDF (`.pdf`)** | **PASS** | Clean typographic reflowed PDF with dedicated Notes section, zero original headers/footers, 100% `ë/ç/Ë/Ç` |

- **Exact Cleaner & Reflow Counters (`kindle_book_test.pdf`):** `4 headers`, `4 footers`, `4 page numbers`, `2 hyphen splits`, `5 headings (H1/H2/H3)`, `4 footnotes isolated`, `3 cross-page joins`, `9 paragraphs repaired` (all surfaced cleanly as EN/SQ chips in the Before/After UI preview).
- **Live `/Applications/TextuAI.app` Verification:** Rebuilt via `native/build_app.sh`, booted silently (`TERMINAL_OPENED=0`), passed `/api/health` HTTP 200, converted `kindle_book_test.pdf → EPUB` in **16 ms**, and shut down with zero orphan processes.

---

## 7. Brand Identity (Braun / Apple 2030), Portable Runtime & Shareable DMG

- **Official Vector Logo Assets (5-Color Open-Book Mark, Zero Top Bar):**
  - [`frontend/assets/logo-textuai-on-dark.svg`](frontend/assets/logo-textuai-on-dark.svg) (`#F5F5F7` squircle, `#0B0B0D` blank left page, 5 curved right-page format lines in `#EA7600`, `#E53935`, `#10B981`, `#3B82F6`, `#8E8E93`)
  - [`frontend/assets/logo-textuai-on-light.svg`](frontend/assets/logo-textuai-on-light.svg) (`#0B0B0D` squircle, `#F5F5F7` blank left page, 5 curved right-page format lines)
  - Embedded into `/Applications/TextuAI.app/Contents/Resources/AppIcon.icns` (`288 KB`, 16px–1024px via `iconutil`) and auto-swapped in the studio top bar on Dark / Light toggle.
- **Design System & Author Credit:** Applied `#0B0B0D` / `#141417` / `#F5F5F7` / `#FFFFFF` / `#8E8E93` monochrome hairline system with restrained `#EA7600` (Blender Orange) primary CTA & switch accent, 5 format dots (`TXT`, `MD`, `PDF`, `EPUB`, `RTF`), `-0.02em` heading tracking, tabular numerals, and understated 11px bottom signature + macOS About / `Info.plist` credit (`"Vibe coded by Florent Kurtalani · Built with Antigravity"`).
- **Portability Audit (Apple Silicon M1–M6):**
  - Bundled standalone relocatable arm64 Python 3.12 (`Contents/Resources/runtime/python`) + sanitized `site-packages` + relative symlinks + portable `Info.plist`.
  - Fixed `rsync` exclude anchoring so `numpy._pytesttester` remains intact and `mlx-vlm` reports `mlx_available: true` in the portable bundle.
  - Verified via `grep -rnI "$HOME"` and symlink audit across `/Applications/TextuAI.app/Contents/Resources/runtime` and `Contents/Info.plist`: **`TEXT_MATCHES=0`**, **`SYMLINK_MATCHES=0`**.
- **Shareable Disk Image:** Built via [`native/make_dmg.sh`](native/make_dmg.sh) → `dist/TextuAI-AppleSilicon.dmg` (`484 MB`), containing `TextuAI.app`, `/Applications` symlink, and bilingual EN/SQ `README_SHARE.txt`.
- **Visual & Automated QA:** Live `WKWebView` screenshots verified in Dark (EN) and Light (SQ) with `0` console errors, `MLX Ready` / `MLX Gati` green dot, and **49/49 pytest passing** (`7.53s`).

---

## 8. Final Release Audit (`v1.0.0`) & Clean-Room "Friend's Mac" Verification

- **Release Verdict:** **READY TO SHARE** (`git tag v1.0.0`)
- **Mach-O & Binary Integrity Audit:**
  - All native binaries (`TextuAI`, `vision_ocr`, `python3.12`) link exclusively against standard macOS system frameworks & `/usr/lib/` (zero Homebrew or `/usr/local` assumptions).
  - Patched `libpython3.12.dylib` install_name to `@rpath/libpython3.12.dylib` and re-signed; verified **0 hardcoded user home paths** across `Contents/Resources/runtime`, symlinks, Mach-O install names, and `Info.plist`.
  - Hardened `backend/ocr/vision_ocr.py` timeout (`30s → 90s`) to guarantee zero cold CoreML ANE cache timeout on brand-new Apple Silicon user accounts, and honored `env["HOME"]` in `native/TextuAIApp.swift`.
- **Clean-Room "Friend's Mac" Test (from mounted `TextuAI 1.0` DMG, isolated `HOME=/tmp/TextuAI_CleanHome`, empty `HF_HOME`, minimal `PATH=/usr/bin:/bin:/usr/sbin:/sbin`):**
  - Boot & Health: **PASS** — HTTP 200 on `/api/health`, `TERMINAL_OPENED=0`, `mlx_available: true`, `vision_available: true`, `model_downloaded: false`.
  - Model Manager: **PASS** — cleanly reports `GLM-OCR 0.9B (4-bit)` (`status=not_downloaded`) ready for 1-click download.
  - Out-of-the-box Conversions: **PASS** — `PDF → EPUB` (`23 ms`, `5 headings`, `4 footnotes isolated`, `3 cross-page joins`), `EPUB → MD` (`4 ms`), `FDX → RTF` (`309 ms`), and `Scanned PDF → TXT` auto-fallback to Apple Vision (`342 ms`, `ocr_pages=1`, `ocr_embedded_images=1`).
  - Teardown: **PASS** — clean shutdown, unmounted DMG, all `/tmp/TextuAI_Clean*` cleaned.
- **Final Shareable Installer Package (`v1.0.1`):**
  - **Local Path:** `dist/TextuAI-AppleSilicon.dmg`
  - **Google Drive Sync:** `My Drive/vibe-apps/TextuAI-AppleSilicon.dmg` (exact byte match: `506,849,222` bytes)
  - **Volume:** `TextuAI 1.0` (`TextuAI.app`, `Applications` symlink, `LEXO_PARA_INSTALIMIT.txt` SQ+EN)
  - **Size:** `483 MB`
  - **SHA-256:** `d015bb70508b1b056e4f4cf9b9df4de5bcfea03a9e00de59dd622a9d22a7b619`
  - **UI & About Polish (`v1.0.1`):** Removed bottom footer credit from main web UI; placed Ogilvy description in `Contents/Resources/Credits.rtf` and single-occurrence credit (`Vibe coded by Florent Kurtalani · Built with Antigravity`) in `Info.plist` `NSHumanReadableCopyright`.

---

## 9. TextuAI v1.1.0 Release (`feat/v1.1.0` → `main`, tag `v1.1.0`)

- **5 New High-Utility Features (Zero Bloat):**
  1. **AI Smart Rename (`backend/metadata/rename.py`):** Deterministic metadata + opening-page Author/Title detection (with optional local MLX fallback for messy filenames like `scan_042.pdf`), `Rename for Kindle` (`Author Name - Book Title` + EPUB OPF `dc:creator`/`file-as`/`dc:title`), `Custom Rename` tokens (`{Author} - {Title}`, `{Title} ({Author})`), and inline per-file queue rename preserving `ë/ç/Ë/Ç`.
  2. **Minimalist Swiss/Braun Auto-Cover (`backend/metadata/cover.py`):** Generates `1600×2560` editorial Obsidian (`#0B0B0D`) / Porcelain (`#F5F5F7`) covers with a single 5-color brand accent bar, uppercase tracked author, centered Georgia Bold title (verified Albanian `ë/ç/Ë/Ç` glyphs), EPUB3 `cover-image` + OPF metadata embedding, optional PDF cover page, and live studio thumbnail preview.
  3. **Unlimited Streaming Batch Queue + Live Estimator (`backend/estimator.py`, `backend/api/main.py`):** Streams arbitrarily large queues (verified 16-file batch) with adaptive worker concurrency (`recommended_workers`: 1 for MLX GPU, up to 4 for digital/Vision based on cores & free RAM) and live tabular monospace estimator strip (`/api/estimate`) recalculating instantly on Vision ↔ MLX toggle.
  4. **Skippable 3-Step Quick Guide (`frontend/` + macOS `Help → Quick Guide`):** First-launch persisted (`localStorage`), prominent `Skip` on every card, re-openable via `?` icon or native macOS Help menu.
  5. **Zero-Account Check for Updates (`backend/updater.py` + `native/generate_update_manifest.sh` + macOS `TextuAI → Check for Updates…`):** Fetches configurable `latest.json`, verifies semantic version & SHA-256 checksum, atomically installs `.dmg`/`.zip` with rollback protection, strips quarantine (`xattr -cr`), and relaunches.
- **Automated & Visual Verification:**
  - Full `pytest` suite: **58 passed, 0 failed** (`8.95s`) including `tests/test_v110.py` (9 tests covering Smart Rename, 1600×2560 covers, 16-file streaming batch + estimator, and local mock HTTP update server + SHA-256 tamper rejection).
  - Live `WKWebView` visual QA (EN Dark + SQ Light): verified Quick Guide + Skip persistence, Live Estimator strip, Kindle rename from `scan_042.pdf`, cover thumbnail preview, crisp updated copy, `0` console errors, zero footer credit, and updated `Credits.rtf`.
- **Final `v1.1.0` Artifacts & Google Drive Sync:**
  - **DMG Path:** `dist/TextuAI-AppleSilicon.dmg` (`487 MB`, `510,575,081` bytes, Volume `TextuAI 1.1`, mount-verified)
  - **DMG SHA-256:** `6b44c3a4a18034b740479b0c219a1e77b4bdb7cb81424b3d49cd410abfe4e3b0`
  - **Update Manifest:** `dist/latest.json`
  - **Google Drive Sync:** Copied byte-for-byte (`510,575,081` bytes) to `My Drive/vibe-apps/TextuAI-AppleSilicon.dmg`.

---

## 10. TextuAI v1.1.1 Hotfix (`main`, tag `v1.1.1`) — Live Progress, Stop/Cancel & MLX Anti-Hang Guardrails

- **Root Causes Diagnosed from Live Logs & Benchmarks:**
  1. **245 MP Archival PDF Rendering Crash & Thermal Load:** Archival scanned PDF books with oversized MediaBoxes (`4000×6000 pt`) rendered ~245 megapixel (~735 MB RGB) bitmaps at uncapped `220 DPI`, triggering PIL `DecompressionBombError` in MLX and forcing `vision_ocr` to chew through giant uncompressed PNGs while overheating the Mac.
  2. **Blocking Multi-Book Batch Request:** `frontend/app.js` sent all queued books in one blocking `POST /api/batch` call, so completed books were saved on disk silently while the UI displayed zero page progress, no Stop button, and blank Before/After + Split Diff until the entire 20-book queue completed.
  3. **Unbounded MLX Generation & Metal Cache Growth:** Previously `mlx_ocr.py` called blocking `mlx_vlm.generate(..., max_tokens=1536)` with no per-page timeout, no repetition-loop abort, no blank-page skip, and no periodic `mx.clear_cache()` / `gc.collect()`.
- **Fixes Implemented:**
  - **Bounded OCR Rendering & Blank-Page Skip (`backend/formats/pdf_ingest.py`, `backend/formats/ingest.py`):** Capped OCR rendering to `165 DPI` and `1600 px` long edge in grayscale (`csGRAY`), lifted `PIL.Image.MAX_IMAGE_PIXELS` safely with explicit downscaling, and skipped blank flyleaf pages automatically.
  - **MLX Streaming Guardrails (`backend/ocr/mlx_ocr.py`, `backend/ocr/engine.py`):** Switched to `mlx_vlm.stream_generate` (`max_tokens=1024`, `repetition_penalty=1.08`), hard **25s per-page timeout**, live repetition-loop detection, immediate `cancel_event` check per token, automatic single-page **Apple Vision fallback** (`ocr_fallback_pages`), and periodic `mx.clear_cache()` + `gc.collect()` + thermal breather every 5 pages.
  - **Live Page Progress, Stop/Cancel & Per-Book Instant Save (`backend/api/jobs.py`, `backend/api/main.py`, `frontend/`):** Added `GET /api/progress/{run_id}`, `POST /api/cancel/{run_id}`, `max_pages` (`Preview 1–3`), sequential per-book streaming conversion with instant per-book save & inline Finder reveal icon, live `#liveProgressWrap` strip (`400 ms` polling), crimson hairline **Stop** buttons, non-empty scanned Before/After + Split Diff (capped at 1,500 initial rows with on-demand expand), and fallback warning chips.
- **10-Page Scanned Albanian + English Stress Test (includes 1 oversized `4000×6000 pt` archival page + 1 blank flyleaf):**
  | Engine / Model | Total (10 pages) | Overall Avg | Warm Avg / OCR Page | OCR Calls (blank skipped) | Fallbacks | `ë / ç / Ë / Ç` |
  | --- | ---: | ---: | ---: | ---: | ---: | :---: |
  | `GLM-OCR-4bit` (MLX) | `22.12 s` | `2.21 s/p` | `2.27 s/p` | `9 / 10` | `0` | 100% |
  | `GLM-OCR-8bit` (MLX) | `24.40 s` | `2.44 s/p` | `2.56 s/p` | `9 / 10` | `0` | 100% |
  | `PaddleOCR-VL-1.5-8bit` (MLX) | `15.23 s` | `1.52 s/p` | `1.56 s/p` | `9 / 10` | `0` | 100% |
  | `Apple Vision` (ANE) | `35.63 s` (incl. `34.41 s` cold ANE compile) | `3.56 s/p` | **`0.13 s/p`** | `9 / 10` | `0` | 100% |
  - Mid-batch cancellation test (`GLM-OCR-4bit`): cleanly aborted immediately after page 2 (`was_cancelled=true`, `5.61 s`).
- **Automated & Live `WKWebView` Verification:**
  - Full `pytest` suite: **63 passed, 0 failed** (`8.66 s`), including `tests/test_v111_hotfix.py` (5 new regression tests).
  - Live `/Applications/TextuAI.app` (`v1.1.1`) + `WKWebView` QA: verified `/api/health` (`version: "1.1.1"`, `mlx_available: true`, `vision_available: true`), zero Terminal window, live progress bar (`Book 1 / 1 · Page 2 / 3 · Avg 3.2s/p · ETA 6.5s · MLX · 30% · Stop`), `Preview 1–3`, non-empty **Split Diff / Before / After** with intact `ë/ç/Ë/Ç`, inline Finder button, Dark EN + Light SQ, and **0 console errors**.
- **Final `v1.1.1` Artifacts & Google Drive Sync:**
  - **DMG Path:** `dist/TextuAI-AppleSilicon.dmg` (`508 MB`, `532,170,511` bytes, Volume `TextuAI 1.1.1`, mount-verified)
  - **DMG SHA-256:** `7bc2efdecb0499b7f384949fefc679ed215dca324bf0124f608743fd40bdfb18`
  - **Update Manifest:** `dist/latest.json`
  - **Google Drive Sync:** Copied byte-for-byte (`532,170,511` bytes) to `My Drive/vibe-apps/TextuAI-AppleSilicon.dmg`.

---

## 11. TextuAI v1.2.0 Release (`feat/v1.2.0` → `main`, tag `v1.2.0`) — Publisher-Grade Albanian OCR & Amazon KDP EPUB3

- **Key Editorial & KDP Upgrades:**
  1. **Albanian Diacritic Normalizer, Deduplicator & Punctuation Cleanup (`backend/cleaner/albanian.py`):** Auto-detects Albanian text, normalizes OCR-confused `è/é/ê/ẽ/ē/ė/ę` → `ë` (uppercase → `Ë`) while protecting IPA brackets (`/.../`, `[...]`) and 49 foreign loanwords (`café`, `résumé`, `cliché`, `naïve`, `attaché`, etc.), deduplicates consecutive identical/near-identical OCR lines & wrapped sentences, and fixes stray OCR spacing (`( i cili` → `(i cili`, `« fjala` → `«fjala`, `fjalë ,` → `fjalë,`).
  2. **Universal Right/Left-Margin Unicode De-Hyphenation (`backend/cleaner/spatial.py`):** Matches all Unicode dash/hyphen variants (`-`, `‐`, `‑`, `‒`, `–`, `—`, `−`, `\u00ad`, `¬`) across right-margin splits (`Lin–\ndjes` → `Lindjes`, `at–\nherë` → `atëherë`, `Herakli–\ntit` → `Heraklitit`), left-margin splits (`ban\n-orë` → `banorë`), and OCR doubled-consonant splits (`ban–\nnorë` → `banorë`), while preserving dialogue (`— Mirëdita`), numeric ranges (`1990–1999`), and legitimate compounds.
  3. **Amazon KDP Bi-Directional Pop-Up Footnotes (`backend/cleaner/footnotes.py`, `backend/ir.py`, `backend/formats/export.py`):** Extracts `¹)`, `²)`, `1)`, `[1]`, `¹`, `1.`, and `*` footnotes before paragraph stitching and emits chapter-scoped KDP anchors (`<sup><a id="ref-cX-nY" href="#fn-cX-nY" epub:type="noteref" role="doc-noteref">Y</a></sup>` ↔ `<aside id="fn-cX-nY" epub:type="footnote" role="doc-footnote">` + `<a href="#ref-cX-nY" class="fn-back">↩</a>`) with zero broken links.
  4. **KDP Reflowable CSS & Editorial Structure:** Zero forced `font-size`, `line-height`, `font-family`, or `color` on `body`, zero horizontal body margins, `1.25em` body paragraph indent with `0` on `p.first` / post-heading paragraphs, `break-after: avoid` on headings, automatic `KREU I` / `KAPITULLI 1` / `PJESA E PARË` heading promotion, and 3-level clickable `nav.xhtml` + `toc.ncx`.
  5. **Book Metadata Editor (`Strip All` / `AI Regenerate` / `Apply / Save`), Page Range Trimmer, Optional `OCR Proofread` & Built-in `Kindle-Ready ✓` Validator (`backend/formats/epub_validator.py`, `backend/metadata/rename.py`, `backend/api/main.py`):** Collapsible studio drawer with Dublin Core / EPUB3 fields (`Title`, `Author`, `Author Sort / file-as`, `Language`, `Publisher`, `Year`, `Series`, `Description`), pre-OCR PDF page range selection (`5–312`), opt-in constrained OCR proofreader (`diatektikë` → `dialektikë`, `afëherë` → `atëherë`, `realifet` → `realitet`), and 7-point automated EPUB3 validator badge (`Kindle-Ready ✓`).
  6. **Non-Intrusive `?` Quick Guide (`backend/prefs.py`):** Persists `quick_guide_dismissed` in both `localStorage` and `~/Library/Application Support/TextuAI/prefs.json` so `"Don't show this again"` survives rebuilds/updates while `?` remains permanently accessible.
- **Automated & Live `WKWebView` Verification:**
  - Full `pytest` suite: **68 passed, 0 failed** (`9.27 s`), including `tests/test_v120_editorial.py` (5 comprehensive editorial, KDP EPUB3, validator, Page Range, Metadata API, and `prefs.json` tests).
  - Live `/Applications/TextuAI.app` (`v1.2.0`) + `WKWebView` QA: verified `/api/health` (`version: "1.2.0"`, `mlx_available: true`, `vision_available: true`), zero Terminal window, `prefs.json` persistence, `Kindle-Ready ✓` / `Gati për Kindle ✓` badge, collapsible Metadata drawer, Page Range input, Dark EN + Light SQ, and **0 console errors**.
- **Final `v1.2.0` Artifacts & Google Drive Sync:**
  - **DMG Path:** `dist/TextuAI-AppleSilicon.dmg` (`498 MB`, `521,920,832` bytes, Volume `TextuAI 1.2.0`, mount-verified)
  - **DMG SHA-256:** `49e0d75a97387ba9c1a418a00ffd5f03c26b85638d55f3e469252fd670bda23d`
  - **Update Manifest:** `dist/latest.json`
  - **Google Drive Sync:** Copied byte-for-byte (`521,920,832` bytes) to `My Drive/vibe-apps/TextuAI-AppleSilicon.dmg`.

---

## 12. TextuAI v2.0.0 Release (`feat/v2.0.0` → `main`, tag `v2.0.0`) — 90/9/1 Cognitive Book Engine & EditVeto Anti-Hallucination Architecture

- **4-Layer `90/9/1` Cognitive Architecture (`backend/cognitive/`):**
  1. **Layer 0 — Evidence-Quoted Book Comprehension & Unified Colophon (`comprehension.py`, `ollama_client.py`):** Inspects pages 1–10 (local Ollama auto-detecting `gemma4` / `gemma4-1564` with `think: false`, `temperature: 0.0` + deterministic bilingual fallback) extracting `Title`, `Subtitle`, `Author`, `Translator` (`Përkthyesi`), `Editor` (`Redaktori`), `Lektor` (`Lektori`), `Publisher`, `Year`, `Special Notes` (`Parathënie`, `Kushtim`), and `expected_toc`. Rejects every field lacking verified verbatim text evidence in pages 1–10 (zero memory hallucination) and generates a clean publisher-grade `colophon.xhtml` front-matter page.
  2. **Layer 1 — Fast Vision Base + XY-Cut Layout + Suspicious-Span Detector (`layout.py`, `suspicious.py`, `vision_ocr.swift --json`):** Segments 2-column pages strictly Column 1 top-to-bottom → Column 2 top-to-bottom, flags non-Albanian OCR glyphs (`ě/ĕ/ė/è/é/ê/ẽ/ğ/ć/č/ş/ţ/ł`), mid-sentence `J`/`I`/`1` glitches (`Jloj`), low-confidence OCR lines, and builds a per-book Protected Glossary (proper nouns, repeated clean words, Albanian Geg dialect words `asht`/`qishtu`/`shkue`, foreign loanwords, IPA brackets).
  3. **Layer 2 — Selective Deep AI MLX Crop Re-Read (`suspicious.py`):** Re-reads ONLY flagged suspicious lines via local Apple MLX with visual consensus voting, 25s timeout, and `mx.clear_cache()` every 5 crops.
  4. **Layer 3 — Constrained Local LLM Repair + Mandatory `EditVeto` Gate (`edit_veto.py`):** Enforces Word-Count Lock (±2 words), ≥92% Alignment Lock, and 4 per-word gates (not in Protected Glossary, flagged suspicious, Levenshtein ≤ 2/3, and Empirical OCR Visual Confusion Matrix). Accepts `kohě → kohë`, `tillě → tillë`, `pěr → për`, `idetě → idetë`, `Jloj → lloj`, `veğantë → veçantë`, `diatektikë → dialektikë`, `realifet → realitet` while strictly VETOING Geg dialect modernization (`asht`, `për me shkue`, `qishtu`) and paraphrases.
- **Visual, Structural & KDP EPUB3 Upgrades (`structure_audit.py`, `pdf_ingest.py`, `export.py`, `epub_validator.py`, `frontend/`):**
  - **3-Filter Structural Sequence Auditor:** Recovers subtle missed Roman/Arabic headings (`I. Hyrja` .. `IV. Kthesa` before `V. Përfundimi`) in strictly monotonic page order, wiring 100% verified clickable hyperlinks across `nav.xhtml`, `toc.ncx`, and inline `toc_page.xhtml`.
  - **Tables, Lists, Multi-Page Footnotes & Clickable B&W Figure Appendix:** Preserves `≤4`-col tables as semantic `<table>` / GFM tables, rasterizes `>4`-col wide tables to crisp B&W figures, preserves `<ul>`/`<ol>` lists, stitches multi-page footnotes cleanly, and offers `Figures: B&W Appendix` (default, with bi-directional `figures.xhtml#fig-N` ↔ `↩` links) vs `Inline B&W`.
  - **Studio v2.0.0 UI:** Adds `Fast (Vision)` vs `Cognitive AI (99.9%)` pills, live Ollama/MLX status badge, `Figures` mode pill, and a transparent **`AI Audit` / `Auditim AI`** tab (EN + SQ parity, zero footer credit).
- **Measured Speed (`tests/fixtures/v200_cognitive_book.pdf`, 8 pages):**
  - **Digital 8-page book:** Fast `341 ms` (`0.04 s/page`) vs. Cognitive AI `243 ms` (`0.03 s/page`, `8` accepted edits, `4` recovered headings, `10/10` TOC links verified, `1` figure linked, `kindle_ready: true`).
  - **Scanned 8-page rasterized book:** Fast (Vision) `1.24 s` (`0.15 s/page`) vs. Cognitive AI `90/9/1` **`5.43 s` (`0.68 s/page`)** including cold MLX load + `8` Vision base pages + `17` selective MLX crop re-reads across `6` flagged pages + `11` accepted EditVeto edits (`~3.3×` faster than full-page MLX, `kindle_ready: true`).
- **Automated & Live `WKWebView` Verification:**
  - Full `pytest` suite: **73 passed, 0 failed** (`11.26 s`), including `tests/test_v200_cognitive.py` covering all 10 guardrails.
  - Live `/Applications/TextuAI.app` (`v2.0.0`) + `WKWebView` QA: verified `/api/health` (`version: "2.0.0"`, `mlx_available: true`, `vision_available: true`), zero Terminal window, `AI Audit` / `Auditim AI` tab, `Kindle-Ready ✓` / `Gati për Kindle ✓`, Dark EN + Light SQ, and **0 console errors**.
- **Final `v2.0.0` Artifacts & Google Drive Sync:**
  - **DMG Path:** `dist/TextuAI-AppleSilicon.dmg` (`511 MB`, `536,267,566` bytes, Volume `TextuAI 2.0.0`, mount-verified)
  - **DMG SHA-256:** `78d58e10bc92915091f008adee1ca00bf4ce5927bf06e0509da75c014011ca0d`
  - **Update Manifest:** `dist/latest.json`
  - **Google Drive Sync:** Copied byte-for-byte (`536,267,566` bytes) to `My Drive/vibe-apps/TextuAI-AppleSilicon.dmg`.

---

## 13. TextuAI v2.0.1 Hotfix (`main`, tag `v2.0.1`) — Real-World Scanned-Book Fixes

- **3 Real-World Scanned-Book Fixes:**
  1. **Non-Latin Logo/Ornament OCR Hallucination Filter (`backend/cleaner/albanian.py`, `backend/cognitive/suspicious.py`):** Detects predominantly Latin-script books and strips stray Devanagari (`गाडर`), CJK, Arabic, Hebrew, Thai, and Cyrillic tokens hallucinated by OCR on publisher logos/ornaments while preserving IPA brackets (`[...]`, `/.../`); flags them as `stray_non_latin_ornament` and excludes them from the Protected Glossary.
  2. **Front-Matter Cross-Page Stitch Guard (`backend/cleaner/spatial.py`):** Prevents cross-page paragraph stitching across front-matter pages (`1–5` when containing publisher/colophon cues such as `Botues`, `Përkthyer`, `Drejtues`, `Kolana`, `ISBN`, `©`, `Shtëpia Botuese`, sparse title/blurb pages, or ALL-CAPS title blocks) while keeping body chapter cross-page stitching intact.
  3. **Landscape 2-Page Spread Auto-Split & Gutter-Aware Vision Sorting (`backend/formats/pdf_ingest.py`, `native/vision_ocr.swift`):** Automatically detects landscape 2-page book spreads (`width > height * 1.15`) and splits vertically down the center gutter into Left Page then Right Page BEFORE OCR, and enforces gutter-aware strict top-to-bottom (`y0`) line sorting in `vision_ocr`.
- **Verification & Artifacts:**
  - Full `pytest` suite: **76 passed, 0 failed** (including 3 new regression tests in `tests/test_v201_hotfix.py`).
  - **DMG Path:** `dist/TextuAI-AppleSilicon.dmg` (`486 MB`, `509,230,938` bytes, Volume `TextuAI 2.0.1`, mount-verified)
  - **DMG SHA-256:** `6a98a9ae0dc67842b840f340144cae1c65fb726a58fabfbaa5c160a498dc2879`
  - **Google Drive Sync:** Copied byte-for-byte (`509,230,938` bytes) to `My Drive/vibe-apps/TextuAI-AppleSilicon.dmg`.

---

## 14. TextuAI v2.0.2 Hotfix (`main`, tag `v2.0.2`) — Ollama Model Selection, Colophon Role Separation, Native Topbar Drag & 4-Step AI Audit

- **4 Real-World Fixes:**
  1. **Clean Ollama Model Selection & True Book Comprehension (`backend/cognitive/ollama_client.py`, `backend/cognitive/comprehension.py`, `backend/ir.py`):** Excludes domain-specific custom Modelfiles (`1564`, `screenplay`, `coder`, `embed`) during auto-selection, preferring general instruction models (`gemma4:31b`, `qwen3.8:27b`, `gemma4`, `qwen3`, `qwen2.5`, `llama3`). Always sends `"format": "json"`, `"options": {"temperature": 0.0}`, `"think": false` with `/api/generate` fallback, logs `comprehension_engine` explicitly in `AI Audit`, enforces strict colophon role separation (`Kolana/Series`, `Translator`, `Editor`, `Lektor`, `Publisher`), uses source filename only as a disambiguation hint while strictly enforcing `verify_verbatim_evidence()`, and generates a grounded 2–3 sentence `description`.
  2. **Native macOS Draggable Top Header Bar (`native/TextuAIApp.swift`, `frontend/app.js`, `frontend/styles.css`):** Enables native window dragging across the entire `.topbar` (excluding interactive controls) via `isMovableByWindowBackground = true` + `WKScriptMessageHandler` (`windowDrag` → `performDrag(with:)`, `windowZoom` on double-click).
  3. **Garbage Short-Token Heading Filter (`backend/cleaner/spatial.py`, `backend/formats/pdf_ingest.py`):** Prevents isolated 1-word 3–5 character OCR logo artifacts (e.g., `Camc`) from being promoted to `##` headings.
  4. **4-Step Cognitive Pipeline Checklist in `AI Audit` (`backend/cognitive/pipeline.py`, `frontend/app.js`, `frontend/styles.css`, `frontend/i18n.js`):** Displays a live 4-step pipeline checklist (`Layer 0` → `Layer 1` → `Layer 2` → `Layer 3`) plus `Series` and grounded `Description` in both EN and SQ (`267` EN/SQ keys in 100% parity).
- **Verification & Artifacts:**
  - Full `pytest` suite: **79 passed, 0 failed** (including 3 new regression tests in `tests/test_v202_comprehension.py`).
  - **DMG Path:** `dist/TextuAI-AppleSilicon.dmg` (`473 MB`, `495,488,401` bytes, Volume `TextuAI 2.0.2`, mount-verified)
  - **DMG SHA-256:** `592f8d1eb6be38ff238953992e87002182a8ed839e0a656b9a62351e2fb025ad`
  - **Google Drive Sync:** Copied byte-for-byte (`495,488,401` bytes) to `My Drive/vibe-apps/TextuAI-AppleSilicon.dmg`.

---

## 15. TextuAI v2.1.0 Release (`main`, tag `v2.1.0`) — 5-Stage Cascaded OCR & Book Reconstruction Pipeline

- **5-Stage Cascaded Architecture (`backend/cascade/`):**
  1. **Stage 1 — Instant Vision + 1D K-Means Geometric Layout (`layout_cluster.py`):** Captures per-line Vision `{page, text, confidence, bbox}`, strips repeating top/bottom 7% running headers and page numbers, clusters line height `h` and vertical gap `Δy` (`H1`, `H2`, `BODY`, `FOOTNOTE`), and writes `stage1_vision.json` + immediately readable `stage1_draft.txt` (`~0.5s` for Preview 1–3).
  2. **Stage 2 — Confidence-Gated Selective Deep MLX in Isolated Subprocess (`stage2_deep.py`, `mlx_worker.py`):** Routes only uncertain/noisy pages (`< 0.88` confidence or Albanian OCR noise) to an isolated child OS process (`python -m backend.cascade.mlx_worker`) that exits completely before Stage 3 so macOS reclaims 100% of MLX unified RAM (`zero RAM collision` with Ollama `gemma4:31b`).
  3. **Stage 3 — Book DNA & Author Lexicon (`stage3_dna.py`):** Reads lightweight excerpts + filename hint via Ollama `gemma4:31b` (`think: false`, `num_ctx: 8192`, `temperature: 0.15`, 45s timeout, max 1 retry, excluding `1564`/`screenplay`/`coder`/`embed`) with strict colophon role separation (`Kolana/Series`, `Translator`, `Editor`, `Lektor`, `Publisher`) and grounded 2–3 sentence `description`.
  4. **Stage 4 — ROVER Sequence Alignment + Noisy-Channel Bayesian Conflict Resolution (`rover_align.py`):** Matching Vision/MLX spans pass through with **0 LLM tokens**; disagreements and uncertain Albanian `ë/ç` candidates resolve in bounded ≤800-word batches with graceful 45s timeout fallback to OCR consensus.
  5. **Stage 5 — Resumable Checkpoints, Hierarchy Assembly & Export (`pipeline.py`, `checkpoints.py`):** Atomic per-book checkpoints in `work/<book_hash>/` with full Stop/Resume, `Split Diff`, `AI Audit`, and all 5 export formats (`TXT`, `MD`, `PDF`, `EPUB`, `RTF`).
- **Studio UI & Polish:**
  - Clean **`Default` | `Custom`** mode switch in left sidebar (`Default` shows calm 5-stage summary card; `Custom` reveals all granular toggles + `Confidence Threshold` slider + `Force All Pages (MLX)`), live 5-stage progress stepper, instant Stage 1 draft display, live Stage 3 metadata auto-fill, native macOS draggable topbar, and `289` EN/SQ i18n keys in 100% parity (zero horizontal overflow, zero footer credit).
- **Verification & Artifacts:**
  - Full `pytest` suite: **86 passed, 0 failed** (including `tests/test_v210_cascade.py` and `tests/test_v210_polish.py`).
  - **DMG Path:** `dist/TextuAI-AppleSilicon.dmg` (`484 MB`, `507,560,462` bytes, Volume `TextuAI 2.1.0`, mount-verified)
  - **DMG SHA-256:** `d311575eb5eb17da86fa40703a9cf52ebe1a04a00ca0adfa20661c23459a13ee`
  - **Google Drive Sync:** Copied byte-for-byte (`507,560,462` bytes) to `My Drive/vibe-apps/TextuAI-AppleSilicon.dmg`.










