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

echo "==> Staging TextuAI-AppleSilicon.dmg (Volume: TextuAI 2.1.1)..."
cp -a "${APP_BUNDLE}" "${STAGE_DIR}/TextuAI.app"
ln -s /Applications "${STAGE_DIR}/Applications"

cat > "${STAGE_DIR}/LEXO_PARA_INSTALIMIT.txt" <<'EOF'
======================================================================
TextuAI 2.1.1 — Studio Lokale e Dokumenteve & AI OCR për Apple Silicon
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

3. 100% OFFLINE & PRIVAT (Apple Silicon M1–M6):
   - Punon 100% lokalisht në Mac-un tënd (asnjë skedar nuk dërgohet në cloud).
   - Apple Vision OCR funksionon menjëherë pa shkarkim.
   - Për Deep AI OCR (Apple MLX GLM-OCR 0.9B, ~1.2 GB), kliko butonin e
     statusit lart djathtas brenda aplikacionit për shkarkim me 1 klik.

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

3. 100% OFFLINE & PRIVATE (Apple Silicon M1–M6):
   - Runs 100% locally on your Mac with zero cloud uploads.
   - Instant Apple Vision OCR works immediately out of the box.
   - Optional Deep AI OCR (Apple MLX GLM-OCR 0.9B, ~1.2 GB) can be
     downloaded in 1 click from the top-right status pill inside TextuAI.

4. CREDIT:
   Vibe coded by Florent Kurtalani · Built with Antigravity
EOF

echo "==> Creating compressed UDZO disk image ${DMG_PATH}..."
/usr/bin/hdiutil create \
    -volname "TextuAI 2.1.1" \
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
echo "  Shareable DMG ready (TextuAI 2.1.1)"
echo "============================================"
echo "  Path    : ${DMG_PATH}"
echo "  Size    : ${DMG_SIZE}"
echo "  SHA-256 : ${DMG_SHA256}"
echo "============================================"
