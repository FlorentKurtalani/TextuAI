#!/usr/bin/env bash
set -euo pipefail

# Build a clean shareable Apple Silicon macOS disk image:
# ~/Desktop/TextuAI/dist/TextuAI-AppleSilicon.dmg

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
APP_BUNDLE="/Applications/TextuAI.app"
DIST_DIR="${REPO_DIR}/dist"
DMG_PATH="${DIST_DIR}/TextuAI-AppleSilicon.dmg"

if [ ! -d "${APP_BUNDLE}" ]; then
    echo "==> ${APP_BUNDLE} not found; building first..."
    bash "${SCRIPT_DIR}/build_app.sh"
fi

mkdir -p "${DIST_DIR}"
STAGE_DIR="$(mktemp -d /tmp/textuai_dmg_stage.XXXXXX)"
trap 'rm -rf "${STAGE_DIR}"' EXIT

echo "==> Staging TextuAI-AppleSilicon.dmg..."
cp -a "${APP_BUNDLE}" "${STAGE_DIR}/TextuAI.app"
ln -s /Applications "${STAGE_DIR}/Applications"

cat > "${STAGE_DIR}/README_SHARE.txt" <<'EOF'
TextuAI — Vibe coded by Florent Kurtalani · Built with Antigravity
100% Local Document Studio & Apple Silicon AI OCR (M1–M6)

====================================================================
ENGLISH — How to Install & Open (First Launch Only)
====================================================================
1. Drag TextuAI.app into the Applications folder inside this disk image.
2. Because this local build is shared directly without an Apple notarization
   ticket, macOS Gatekeeper asks for a one-time confirmation on first launch:
   - Open Applications, RIGHT-CLICK (Control-click) TextuAI.app, and choose "Open".
   - Click "Open" in the confirmation dialog.
   - If macOS shows "cannot be opened" on newer macOS versions, open:
     System Settings -> Privacy & Security -> scroll down -> click "Open Anyway".
3. After that one-time step, TextuAI launches normally with a single double-click.
4. For Deep AI OCR (Apple MLX), click the top-right status pill inside TextuAI
   to download GLM-OCR 0.9B (~1.2 GB) locally once. Instant Apple Vision OCR
   works offline immediately with zero download.

====================================================================
SHQIP — Si të Instalohet & Hapet (Vetëm Herën e Parë)
====================================================================
1. Zvarrit TextuAI.app brenda dosjes Applications në këtë disk image.
2. Meqë kjo paketë lokale shpërndahet drejtpërdrejt pa noterizim në App Store,
   macOS Gatekeeper kërkon një konfirmim të vetëm herën e parë:
   - Hap Applications, kliko me TASTIN E DJATHTË (Right-Click) mbi TextuAI.app
     dhe zgjidh "Open".
   - Kliko "Open" në dritaren e konfirmimit.
   - Nëse macOS e bllokon herën e parë, hap:
     System Settings -> Privacy & Security -> zbrisni poshtë -> kliko "Open Anyway".
3. Pas këtij hapi të vetëm, TextuAI hapet normalisht me 1 klik të dyfishtë.
4. Për Deep AI OCR (Apple MLX), kliko butonin e statusit lart djathtas brenda
   TextuAI për të shkarkuar GLM-OCR 0.9B (~1.2 GB) lokalisht. Apple Vision OCR
   funksionon menjëherë 100% offline pa shkarkim.
EOF

rm -f "${DMG_PATH}"
echo "==> Creating compressed disk image ${DMG_PATH}..."
/usr/bin/hdiutil create \
    -volname "TextuAI" \
    -srcfolder "${STAGE_DIR}" \
    -ov \
    -format UDZO \
    -imagekey zlib-level=6 \
    "${DMG_PATH}"

DMG_SIZE="$(du -sh "${DMG_PATH}" | awk '{print $1}')"
echo ""
echo "============================================"
echo "  Shareable DMG ready"
echo "============================================"
echo "  Path : ${DMG_PATH}"
echo "  Size : ${DMG_SIZE}"
echo "============================================"
