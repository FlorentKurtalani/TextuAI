#!/usr/bin/env bash
set -euo pipefail

# Build the final shareable Apple Silicon macOS disk image:
# ~/Desktop/TextuAI/dist/TextuAI-AppleSilicon.dmg

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
APP_BUNDLE="${TEXTUAI_APP_BUNDLE:-/Applications/TextuAI.app}"
DIST_DIR="${REPO_DIR}/dist"
DMG_PATH="${DIST_DIR}/TextuAI-AppleSilicon.dmg"

if [ ! -d "${APP_BUNDLE}" ]; then
    echo "==> ${APP_BUNDLE} not found; building first..."
    bash "${SCRIPT_DIR}/build_app.sh"
fi

mkdir -p "${DIST_DIR}"
STAGE_DIR="$(mktemp -d /tmp/textuai_dmg_stage.XXXXXX)"
TEMP_DMG="${STAGE_DIR}.dmg"
trap 'rm -rf "${STAGE_DIR}"; rm -f "${TEMP_DMG}"' EXIT

echo "==> Staging TextuAI-AppleSilicon.dmg (Volume: TextuAI 3.0.0)..."
cp -a "${APP_BUNDLE}" "${STAGE_DIR}/TextuAI.app"
ln -s /Applications "${STAGE_DIR}/Applications"

cat > "${STAGE_DIR}/LEXO_PARA_INSTALIMIT.txt" <<'EOF'
======================================================================
TextuAI 3.0.0 — Studio Lokale e Dokumenteve & AI OCR për Apple Silicon
Vibe coded by Florent Kurtalani · Built with Antigravity
======================================================================

SHQIP — Udhëzues i Shpejtë (4 Hapa)
----------------------------------------------------------------------
1. INSTALIMI:
   Zvarrit "TextuAI.app" brenda dosjes "Applications" në këtë dritare.

2. HAPJA E PARË (macOS Gatekeeper):
   Meqë kjo paketë shpërndahet drejtpërdrejt jashtë App Store, herën e parë:
   - Kliko me TASTIN E DJATHTË (Right-Click) mbi TextuAI.app në Applications
     dhe zgjidh "Open" -> "Open".
   - Nëse macOS shfaq paralajmërim sigurie, hap Terminal dhe ekzekuto një
     herë të vetme:
       xattr -cr /Applications/TextuAI.app
   Pas këtij hapi të vetëm, TextuAI hapet normalisht me 1 klik të dyfishtë.

3. CORE LOKAL & MODULE OPSIONALE (Apple Silicon M1–M6):
   - Core punon 100% lokalisht (Apple Vision OCR + pastrim librash), pa cloud.
   - Modulet AI (MLX, Ollama, GPT, Claude, Gemini) janë të FIKURA si parazgjedhje.
     Aktivizoji te butoni "Modulet" lart djathtas. GPT/Claude/Gemini dërgojnë
     tekst në cloud vetëm nëse i aktivizon dhe vendos çelësin tënd API.

4. AUTORI:
   Vibe coded by Florent Kurtalani · Built with Antigravity

======================================================================

ENGLISH — Quick Install Guide (4 Steps)
----------------------------------------------------------------------
1. INSTALL:
   Drag "TextuAI.app" into the "Applications" folder inside this window.

2. FIRST LAUNCH (macOS Gatekeeper):
   Because this local build is shared directly outside the App Store:
   - RIGHT-CLICK (Control-click) TextuAI.app in Applications and select
     "Open" -> "Open".
   - If macOS still shows a Gatekeeper warning, run this one-time command
     in Terminal:
       xattr -cr /Applications/TextuAI.app
   After that one-time step, TextuAI launches with a normal double-click.

3. LOCAL CORE & OPTIONAL MODULES (Apple Silicon M1–M6):
   - The Core runs 100% locally (Apple Vision OCR + book cleaning), no cloud.
   - AI modules (MLX, Ollama, GPT, Claude, Gemini) are OFF by default.
     Enable them from "Modules" (top right). GPT/Claude/Gemini send text to
     the cloud only if you enable them and enter your own API key.

4. CREDIT:
   Vibe coded by Florent Kurtalani · Built with Antigravity
EOF

echo "==> Creating compressed UDZO disk image ${DMG_PATH}..."
/usr/bin/hdiutil create \
    -volname "TextuAI 3.0.0" \
    -srcfolder "${STAGE_DIR}" \
    -ov \
    -format UDZO \
    -imagekey zlib-level=6 \
    "${TEMP_DMG}"

mv -f "${TEMP_DMG}" "${DMG_PATH}"
DMG_SIZE="$(du -sh "${DMG_PATH}" | awk '{print $1}')"
DMG_SHA256="$(shasum -a 256 "${DMG_PATH}" | awk '{print $1}')"
echo ""
echo "============================================"
echo "  Shareable DMG ready (TextuAI 3.0.0)"
echo "============================================"
echo "  Path    : ${DMG_PATH}"
echo "  Size    : ${DMG_SIZE}"
echo "  SHA-256 : ${DMG_SHA256}"
echo "============================================"
