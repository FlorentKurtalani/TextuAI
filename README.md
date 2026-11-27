<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="frontend/assets/logo-textuai-on-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="frontend/assets/logo-textuai-on-light.svg" />
    <img src="frontend/assets/logo-textuai-on-light.svg" alt="TextuAI" width="84" height="84" />
  </picture>
</p>

<h1 align="center">TextuAI</h1>

<p align="center">
  Local document conversion, Kindle reflow, and on-device OCR for Apple Silicon.
</p>

<p align="center">
  <a href="https://github.com/FlorentKurtalani/TextuAI/releases/download/v1.1.0/TextuAI-AppleSilicon.dmg"><strong>Download v1.1.0 for Apple Silicon (.dmg)</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/FlorentKurtalani/TextuAI/releases/tag/v1.1.0">Release Notes</a>
  &nbsp;·&nbsp;
  <a href="DESIGN.md">Architecture</a>
</p>

---

TextuAI strips running headers, page numbers, broken line wraps, and fixed PDF margins—turning stubborn books, scans, ebooks, and screenplays into clean, reflowable text and Kindle-ready EPUBs. Everything runs locally on your Mac (Apple Silicon M1–M6) via **Apple MLX** and **Apple Vision**. Nothing ever leaves your device.

### Formats

- **Inputs (7 document types + images):** `.pdf` (digital, scanned, and hybrid with embedded images), `.epub`, `.mobi` / `.azw3`, `.rtf`, `.txt`, `.md`, `.fdx` (Final Draft), plus `.png`, `.jpg`, `.heic`, `.tiff`, `.webp`.
- **Outputs (5 formats):** `TXT`, `MD`, `PDF`, `EPUB` (EPUB3), `RTF`.
- **Languages:** First-class **Albanian** (`ë`, `ç`, `Ë`, `Ç` strictly preserved in UTF-8 NFC) and **English**, with instant `EN / SQ` UI switching.

### Core Capabilities

- **Kindle-Grade Reflow & Footnotes:** Removes repeating headers/footers and Arabic/Roman page numbers via spatial + frequency analysis, isolates bottom-of-page footnotes before stitching cross-page sentences, preserves `H1`/`H2`/`H3` hierarchy with a clickable EPUB3 Table of Contents, and links pop-up EPUB3 footnotes (`epub:type="noteref"`) and Markdown `[^n]` notes.
- **Dual On-Device OCR:** Instant zero-download **Apple Vision** (`VNRecognizeTextRequest`) plus optional 1-click **Deep AI (Apple MLX)** running `GLM-OCR 0.9B` natively on Metal GPU for degraded scans and embedded PDF figures.
- **AI Smart Rename & Minimal Covers:** Detects Author and Title from metadata or opening pages for `Author Name - Book Title` Kindle naming (`dc:creator`, `file-as`, `dc:title`), custom templates, and optional `1600×2560` Swiss/Braun typographic covers.
- **Unlimited Streaming Batch Queue:** Processes large folders with adaptive Apple Silicon concurrency and a live page/time/RAM estimator.
- **Zero-Account Updates:** Built-in `TextuAI → Check for Updates…` backed by GitHub Releases `latest.json` with SHA-256 verification.

### Install (macOS Apple Silicon, macOS 14+)

1. Download [**TextuAI-AppleSilicon.dmg**](https://github.com/FlorentKurtalani/TextuAI/releases/download/v1.1.0/TextuAI-AppleSilicon.dmg) and drag `TextuAI.app` into `Applications`.
2. On first launch (unsigned local distribution), **Right-Click → Open** on `TextuAI.app`, or run once in Terminal:
   ```bash
   xattr -cr /Applications/TextuAI.app
   ```
3. Launch normally thereafter. Instant Apple Vision OCR works immediately; download the optional Apple MLX model (~1.2 GB) in 1 click from the top-right status pill.

### Build From Source

```bash
git clone https://github.com/FlorentKurtalani/TextuAI.git
cd TextuAI
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e . pytest httpx
.venv/bin/pytest -q
bash native/build_app.sh
```

### Privacy

100% local execution. No accounts, no telemetry, no cloud APIs, and no network calls except explicit user-triggered MLX model downloads from Hugging Face or update checks against GitHub Releases.

### License

Released under the [MIT License](LICENSE).

---

### Support

TextuAI is free, open source, and built independently. If it saves you or your team hours of document cleanup, consider supporting ongoing development via the **Sponsor** button above (or sharing it with someone who still fights messy PDFs).
