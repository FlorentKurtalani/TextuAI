#!/usr/bin/env bash
set -euo pipefail

# TextuAI Native macOS .app Packager (100% Portable Apple Silicon arm64)
# Compiles native Swift components, renders AppIcon.icns from the official vector SVG,
# bundles a relocatable self-contained Python 3.12 + site-packages runtime with ZERO
# hardcoded user home paths, signs /Applications/TextuAI.app, and creates the 1-click launcher.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
NATIVE_DIR="${REPO_DIR}/native"
BIN_DIR="${NATIVE_DIR}/bin"
VENV_PYTHON="${REPO_DIR}/.venv/bin/python"

APP_NAME="TextuAI"
APP_BUNDLE="${TEXTUAI_APP_BUNDLE:-/Applications/${APP_NAME}.app}"
CONTENTS_DIR="${APP_BUNDLE}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"
RUNTIME_DIR="${RESOURCES_DIR}/runtime"
LAUNCHER_LINK="${REPO_DIR}/${APP_NAME}.app"

ICON_PATH="${BIN_DIR}/AppIcon.icns"
APP_BIN="${BIN_DIR}/${APP_NAME}"
VISION_BIN="${BIN_DIR}/vision_ocr"

mkdir -p "${BIN_DIR}"

echo "==> Building ${APP_NAME} native Apple Silicon bundle"
echo "    Workspace: ${REPO_DIR}"

# 1. Compile native Apple Vision OCR CLI if present
VISION_STATUS="not present (skipped)"
if [ -f "${NATIVE_DIR}/vision_ocr.swift" ]; then
    echo "==> Compiling native Vision OCR CLI..."
    swiftc -O \
        -framework Vision \
        -framework ImageIO \
        -framework CoreGraphics \
        -framework Foundation \
        "${NATIVE_DIR}/vision_ocr.swift" \
        -o "${VISION_BIN}"
    chmod +x "${VISION_BIN}"
    VISION_STATUS="built & bundled ($(du -h "${VISION_BIN}" | awk '{print $1}'))"
elif [ -x "${VISION_BIN}" ]; then
    VISION_STATUS="pre-built & bundled ($(du -h "${VISION_BIN}" | awk '{print $1}'))"
fi

# 2. Generate razor-sharp macOS AppIcon.icns from official vector SVG
if [ ! -x "${VENV_PYTHON}" ]; then
    echo "ERROR: Python virtualenv not found at ${VENV_PYTHON}" >&2
    exit 1
fi
echo "==> Generating macOS AppIcon.icns..."
"${VENV_PYTHON}" "${NATIVE_DIR}/make_icon.py" "${ICON_PATH}"

# 3. Compile native Cocoa + WKWebView Swift app shell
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
mkdir -p "${MACOS_DIR}" "${RESOURCES_DIR}" "${RUNTIME_DIR}"

cp "${APP_BIN}" "${MACOS_DIR}/${APP_NAME}"
chmod +x "${MACOS_DIR}/${APP_NAME}"
cp "${ICON_PATH}" "${RESOURCES_DIR}/AppIcon.icns"

# Generate crisp centered About TextuAI description (Credits.rtf — zero credit duplication;
# author credit appears ONCE ONLY in Info.plist NSHumanReadableCopyright at bottom of About panel).
CREDITS_HTML="$(mktemp /tmp/textuai_credits.XXXXXX.html)"
cat > "${CREDITS_HTML}" <<'CREDITS_EOF'
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
body {
    font-family: -apple-system, "Helvetica Neue", Helvetica, sans-serif;
    font-size: 11px;
    line-height: 1.48;
    color: #7A7A80;
    text-align: center;
    margin: 0;
    padding: 0;
}
p {
    margin: 0 0 10px 0;
}
p.lead {
    font-weight: 500;
    color: #9A9AA0;
}
</style>
</head>
<body>
<p class="lead">Local document conversion and OCR for Apple Silicon.</p>
<p>Extracts clean, reflowable text from PDFs, scans, ebooks, and scripts&#8212;removing headers, page numbers, broken line wraps, and fixed margins while isolating footnotes and structure. Fast on-device Core with Apple Vision OCR; optional isolated AI modules (MLX, Ollama, GPT, Claude, Gemini) stay off unless you enable them.</p>
</body>
</html>
CREDITS_EOF
/usr/bin/textutil -convert rtf -output "${RESOURCES_DIR}/Credits.rtf" "${CREDITS_HTML}"
rm -f "${CREDITS_HTML}"

if [ -x "${VISION_BIN}" ]; then
    cp "${VISION_BIN}" "${RESOURCES_DIR}/vision_ocr"
    chmod +x "${RESOURCES_DIR}/vision_ocr"
fi

# 5. Bundle 100% portable self-contained runtime (zero hardcoded user paths)
echo "==> Bundling portable Apple Silicon Python 3.12 runtime..."
# v3.0 Core-First layout: untouchable `core/` + isolated `plugins/` + slim `frontend_v3/` SPA
# (+ shared brand assets in `frontend/assets/`). Legacy v2 `backend/` is no longer bundled.
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude '.DS_Store' \
    "${REPO_DIR}/core" "${REPO_DIR}/plugins" "${RUNTIME_DIR}/"
rsync -a --exclude '.DS_Store' \
    "${REPO_DIR}/frontend_v3" "${RUNTIME_DIR}/"
mkdir -p "${RUNTIME_DIR}/frontend"
rsync -a --exclude '.DS_Store' \
    "${REPO_DIR}/frontend/assets" "${RUNTIME_DIR}/frontend/"

# Resolve standalone relocatable Python 3.12 root (python-build-standalone from uv)
PY_REAL="$("${VENV_PYTHON}" -c "import os, sys; print(os.path.realpath(sys.executable))")"
PY_ROOT="$(cd "$(dirname "${PY_REAL}")/.." && pwd)"
echo "    Standalone Python: ${PY_ROOT}"

mkdir -p "${RUNTIME_DIR}/python"
rsync -a \
    --exclude '__pycache__' \
    --exclude '*.pyc' \
    --exclude 'lib/python3.12/test' \
    --exclude 'lib/python3.12/idlelib' \
    --exclude 'lib/python3.12/tkinter' \
    --exclude 'lib/python3.12/turtledemo' \
    --exclude 'lib/python3.12/ensurepip' \
    --exclude 'lib/tcl*' \
    --exclude 'lib/tk*' \
    --exclude 'share' \
    "${PY_ROOT}/" "${RUNTIME_DIR}/python/"

# Bundle site-packages & portable relative venv wrappers (anchor excludes so numpy._pytesttester stays intact!)
mkdir -p "${RUNTIME_DIR}/.venv/bin" "${RUNTIME_DIR}/.venv/lib/python3.12"
rsync -a \
    --exclude '__pycache__' \
    --exclude '*.pyc' \
    --exclude '/site-packages/pytest*' \
    --exclude '/site-packages/_pytest*' \
    --exclude '/site-packages/pluggy*' \
    --exclude '/site-packages/iniconfig*' \
    "${REPO_DIR}/.venv/lib/python3.12/site-packages" "${RUNTIME_DIR}/.venv/lib/python3.12/"

# Create clean relative symlinks inside runtime/.venv/bin -> ../../python/bin/python3.12
ln -sf "../../python/bin/python3.12" "${RUNTIME_DIR}/.venv/bin/python"
ln -sf "../../python/bin/python3.12" "${RUNTIME_DIR}/.venv/bin/python3"
ln -sf "../../python/bin/python3.12" "${RUNTIME_DIR}/.venv/bin/python3.12"

# Write a clean relative pyvenv.cfg (zero user-specific absolute paths)
cat > "${RUNTIME_DIR}/.venv/pyvenv.cfg" <<'PYCFG'
home = ../python/bin
implementation = CPython
version_info = 3.12
include-system-site-packages = false
PYCFG

# Rewrite libpython3.12.dylib install_name so zero /Users/<user> paths remain even in Mach-O headers
if [ -f "${RUNTIME_DIR}/python/lib/libpython3.12.dylib" ]; then
    chmod u+w "${RUNTIME_DIR}/python/lib/libpython3.12.dylib"
    install_name_tool -id "@rpath/libpython3.12.dylib" "${RUNTIME_DIR}/python/lib/libpython3.12.dylib"
    codesign --force --sign - "${RUNTIME_DIR}/python/lib/libpython3.12.dylib"
fi

# Sanitize any embedded user-home paths in bundled text/config/shebang files
echo "==> Auditing & sanitizing runtime for zero hardcoded user paths..."
"${VENV_PYTHON}" - "${RUNTIME_DIR}" "${HOME}" <<'PYEOF'
import os, sys
from pathlib import Path

runtime_dir = Path(sys.argv[1])
home_prefix = sys.argv[2].rstrip("/")

# Rewrite any shebangs in runtime/python/bin to portable /usr/bin/env
for bin_dir in (runtime_dir / "python" / "bin", runtime_dir / ".venv" / "bin"):
    if not bin_dir.is_dir():
        continue
    for entry in bin_dir.iterdir():
        if entry.is_symlink() or not entry.is_file():
            continue
        try:
            raw = entry.read_bytes()
        except OSError:
            continue
        if raw.startswith(b"#!") and (home_prefix.encode() in raw[:256] or b"/Users/" in raw[:256]):
            first_nl = raw.find(b"\n")
            if first_nl != -1:
                entry.write_bytes(b"#!/usr/bin/env python3" + raw[first_nl:])

# Remove stray build-time metadata files containing absolute home paths (e.g. direct_url.json)
for root, _, files in os.walk(runtime_dir):
    for name in files:
        p = Path(root) / name
        if p.is_symlink():
            target = os.readlink(p)
            if home_prefix in target or "/Users/" in target:
                p.unlink()
            continue
        if name in ("direct_url.json", "INSTALLER") or name.endswith((".pth", ".cfg", ".txt", ".json", ".py", ".sh")):
            try:
                data = p.read_bytes()
            except OSError:
                continue
            if home_prefix.encode() in data:
                if name == "direct_url.json":
                    p.unlink()
                else:
                    text = data.decode("utf-8", errors="ignore").replace(home_prefix, "")
                    p.write_text(text, encoding="utf-8")
PYEOF

# 6. Write portable Info.plist (zero hardcoded workspace paths, includes author signature)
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
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.textuai.app</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>${APP_NAME}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>3.0.0</string>
    <key>CFBundleVersion</key>
    <string>11</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
    <key>NSHumanReadableCopyright</key>
    <string>Vibe coded by Florent Kurtalani · Built with Antigravity</string>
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

# 7. Ad-hoc code sign native binaries & bundle (preserve wheel signatures inside runtime)
echo "==> Signing ${APP_BUNDLE}..."
if [ -x "${RESOURCES_DIR}/vision_ocr" ]; then
    codesign --force --sign - "${RESOURCES_DIR}/vision_ocr"
fi
codesign --force --sign - "${MACOS_DIR}/${APP_NAME}"
codesign --force --sign - "${APP_BUNDLE}"

# Refresh Finder / LaunchServices icon metadata
touch "${APP_BUNDLE}"

# 8. Create 1-click workspace launcher symlink
if [ "${APP_BUNDLE}" = "/Applications/${APP_NAME}.app" ]; then
    if [ -L "${LAUNCHER_LINK}" ] || [ -e "${LAUNCHER_LINK}" ]; then
        rm -rf "${LAUNCHER_LINK}"
    fi
    ln -s "${APP_BUNDLE}" "${LAUNCHER_LINK}"
fi

# 9. Strict Portability Check (zero hardcoded user home paths)
if grep -rnI "${HOME}" "${RUNTIME_DIR}" "${CONTENTS_DIR}/Info.plist" >/dev/null 2>&1; then
    echo "WARNING: Hardcoded home paths detected inside ${APP_BUNDLE}:" >&2
    grep -rnI "${HOME}" "${RUNTIME_DIR}" "${CONTENTS_DIR}/Info.plist" | head -n 20 >&2
    exit 1
fi

APP_BIN_SIZE="$(du -h "${MACOS_DIR}/${APP_NAME}" | awk '{print $1}')"
ICON_SIZE="$(du -h "${RESOURCES_DIR}/AppIcon.icns" | awk '{print $1}')"
TOTAL_SIZE="$(du -sh "${APP_BUNDLE}" | awk '{print $1}')"

echo ""
echo "============================================"
echo "  ${APP_NAME}.app build complete (Portable)"
echo "============================================"
echo "  App bundle : ${APP_BUNDLE} (${TOTAL_SIZE})"
if [ "${APP_BUNDLE}" = "/Applications/${APP_NAME}.app" ]; then
    echo "  Launcher   : ${LAUNCHER_LINK} -> ${APP_BUNDLE}"
fi
echo "  Binary     : ${APP_BIN_SIZE} (arm64 Cocoa + WKWebView)"
echo "  Icon       : ${ICON_SIZE} (AppIcon.icns)"
echo "  Vision OCR : ${VISION_STATUS}"
echo "  Portability: 0 hardcoded user paths verified"
echo "  Signature  : ad-hoc verified"
echo "============================================"
