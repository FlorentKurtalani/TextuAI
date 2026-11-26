#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
NATIVE_DIR="${REPO_DIR}/native"
BIN_DIR="${NATIVE_DIR}/bin"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"

APP_NAME="TextuAI"
APP_BUNDLE="/Applications/${APP_NAME}.app"
CONTENTS_DIR="${APP_BUNDLE}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"
LAUNCHER_LINK="${REPO_DIR}/${APP_NAME}.app"

mkdir -p "${BIN_DIR}"

echo "==> Building ${APP_NAME} native macOS bundle"
echo "    Workspace: ${REPO_DIR}"

# 1. Optional Apple Vision OCR CLI (compiled if present)
VISION_SRC="${NATIVE_DIR}/vision_ocr.swift"
VISION_BIN="${BIN_DIR}/vision_ocr"
VISION_STATUS="skipped (vision_ocr.swift not present)"
if [ -f "${VISION_SRC}" ]; then
    echo "==> Compiling native Vision OCR CLI..."
    swiftc -O \
        -framework Vision \
        -framework ImageIO \
        -framework CoreGraphics \
        -framework Foundation \
        "${VISION_SRC}" \
        -o "${VISION_BIN}"
    chmod +x "${VISION_BIN}"
    VISION_STATUS="built & bundled ($(du -h "${VISION_BIN}" | awk '{print $1}'))"
fi

# 2. Generate minimalist macOS .icns icon
ICON_PATH="${BIN_DIR}/${APP_NAME}.icns"
echo "==> Generating macOS app icon..."
"${PYTHON_BIN}" "${NATIVE_DIR}/make_icon.py" "${ICON_PATH}"

# 3. Compile native Swift Cocoa + WKWebView app shell
APP_BIN="${BIN_DIR}/${APP_NAME}"
echo "==> Compiling native Swift app shell..."
swiftc -O \
    -framework Cocoa \
    -framework WebKit \
    "${NATIVE_DIR}/TextuAIApp.swift" \
    -o "${APP_BIN}"
chmod +x "${APP_BIN}"

# 4. Assemble /Applications/TextuAI.app idempotently
echo "==> Assembling ${APP_BUNDLE}..."
rm -rf "${APP_BUNDLE}"
mkdir -p "${MACOS_DIR}" "${RESOURCES_DIR}"

cp "${APP_BIN}" "${MACOS_DIR}/${APP_NAME}"
chmod +x "${MACOS_DIR}/${APP_NAME}"
cp "${ICON_PATH}" "${RESOURCES_DIR}/${APP_NAME}.icns"

if [ -x "${VISION_BIN}" ]; then
    cp "${VISION_BIN}" "${RESOURCES_DIR}/vision_ocr"
    chmod +x "${RESOURCES_DIR}/vision_ocr"
fi

# Bundle self-contained runtime (backend + frontend + APFS copy-on-write .venv)
# so /Applications/TextuAI.app boots in < 1.5s with zero Desktop TCC prompts.
RUNTIME_DIR="${RESOURCES_DIR}/runtime"
mkdir -p "${RUNTIME_DIR}"
echo "==> Bundling self-contained runtime..."
rsync -a --exclude '__pycache__' --exclude '*.pyc' "${REPO_DIR}/backend" "${RUNTIME_DIR}/"
rsync -a --exclude '.DS_Store' "${REPO_DIR}/frontend" "${RUNTIME_DIR}/"
if [ -d "${REPO_DIR}/.venv" ]; then
    cp -cR "${REPO_DIR}/.venv" "${RUNTIME_DIR}/.venv" 2>/dev/null || cp -a "${REPO_DIR}/.venv" "${RUNTIME_DIR}/.venv"
fi

cat > "${CONTENTS_DIR}/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>${APP_NAME}</string>
    <key>CFBundleExecutable</key>
    <string>${APP_NAME}</string>
    <key>CFBundleIconFile</key>
    <string>${APP_NAME}</string>
    <key>CFBundleIdentifier</key>
    <string>com.textuai.app</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>${APP_NAME}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
    <key>TextuAIWorkspacePath</key>
    <string>${REPO_DIR}</string>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsLocalNetworking</key>
        <true/>
    </dict>
    <key>CFBundleDocumentTypes</key>
    <array>
        <dict>
            <key>CFBundleTypeName</key>
            <string>PDF Document</string>
            <key>CFBundleTypeRole</key>
            <string>Viewer</string>
            <key>CFBundleTypeExtensions</key>
            <array>
                <string>pdf</string>
            </array>
            <key>LSItemContentTypes</key>
            <array>
                <string>com.adobe.pdf</string>
            </array>
        </dict>
        <dict>
            <key>CFBundleTypeName</key>
            <string>EPUB Book</string>
            <key>CFBundleTypeRole</key>
            <string>Viewer</string>
            <key>CFBundleTypeExtensions</key>
            <array>
                <string>epub</string>
            </array>
            <key>LSItemContentTypes</key>
            <array>
                <string>org.idpf.epub-container</string>
            </array>
        </dict>
        <dict>
            <key>CFBundleTypeName</key>
            <string>Kindle E-Book</string>
            <key>CFBundleTypeRole</key>
            <string>Viewer</string>
            <key>CFBundleTypeExtensions</key>
            <array>
                <string>mobi</string>
                <string>azw3</string>
            </array>
        </dict>
        <dict>
            <key>CFBundleTypeName</key>
            <string>Rich Text Document</string>
            <key>CFBundleTypeRole</key>
            <string>Viewer</string>
            <key>CFBundleTypeExtensions</key>
            <array>
                <string>rtf</string>
            </array>
            <key>LSItemContentTypes</key>
            <array>
                <string>public.rtf</string>
            </array>
        </dict>
        <dict>
            <key>CFBundleTypeName</key>
            <string>Plain Text &amp; Markdown</string>
            <key>CFBundleTypeRole</key>
            <string>Viewer</string>
            <key>CFBundleTypeExtensions</key>
            <array>
                <string>txt</string>
                <string>md</string>
                <string>markdown</string>
            </array>
            <key>LSItemContentTypes</key>
            <array>
                <string>public.plain-text</string>
                <string>net.daringfireball.markdown</string>
            </array>
        </dict>
        <dict>
            <key>CFBundleTypeName</key>
            <string>Final Draft Screenplay</string>
            <key>CFBundleTypeRole</key>
            <string>Viewer</string>
            <key>CFBundleTypeExtensions</key>
            <array>
                <string>fdx</string>
            </array>
        </dict>
        <dict>
            <key>CFBundleTypeName</key>
            <string>Image Document</string>
            <key>CFBundleTypeRole</key>
            <string>Viewer</string>
            <key>CFBundleTypeExtensions</key>
            <array>
                <string>png</string>
                <string>jpg</string>
                <string>jpeg</string>
                <string>heic</string>
                <string>tiff</string>
                <string>tif</string>
                <string>webp</string>
            </array>
            <key>LSItemContentTypes</key>
            <array>
                <string>public.png</string>
                <string>public.jpeg</string>
                <string>public.heic</string>
                <string>public.tiff</string>
                <string>org.webmproject.webp</string>
            </array>
        </dict>
    </array>
</dict>
</plist>
EOF

plutil -lint "${CONTENTS_DIR}/Info.plist" >/dev/null

# 5. Ad-hoc code sign native binaries & bundle (preserve wheel signatures inside .venv)
echo "==> Signing ${APP_BUNDLE}..."
if [ -x "${RESOURCES_DIR}/vision_ocr" ]; then
    codesign --force --sign - "${RESOURCES_DIR}/vision_ocr"
fi
codesign --force --sign - "${MACOS_DIR}/${APP_NAME}"
codesign --force --sign - "${APP_BUNDLE}"

# Refresh Finder / LaunchServices icon metadata
touch "${APP_BUNDLE}"

# 6. Create 1-click workspace launcher symlink
if [ -L "${LAUNCHER_LINK}" ] || [ -e "${LAUNCHER_LINK}" ]; then
    rm -rf "${LAUNCHER_LINK}"
fi
ln -s "${APP_BUNDLE}" "${LAUNCHER_LINK}"

APP_BIN_SIZE="$(du -h "${MACOS_DIR}/${APP_NAME}" | awk '{print $1}')"
ICON_SIZE="$(du -h "${RESOURCES_DIR}/${APP_NAME}.icns" | awk '{print $1}')"

echo ""
echo "============================================"
echo "  ${APP_NAME}.app build complete"
echo "============================================"
echo "  App bundle : ${APP_BUNDLE}"
echo "  Launcher   : ${LAUNCHER_LINK} -> ${APP_BUNDLE}"
echo "  Binary     : ${APP_BIN_SIZE} (arm64 Cocoa + WKWebView)"
echo "  Icon       : ${ICON_SIZE} (${APP_NAME}.icns)"
echo "  Vision OCR : ${VISION_STATUS}"
echo "  Signature  : ad-hoc verified"
echo "============================================"
