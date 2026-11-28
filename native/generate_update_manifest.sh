#!/usr/bin/env bash
set -euo pipefail

# Generate GitHub Releases update manifest (dist/latest.json) for TextuAI.
# Usage:
#   bash native/generate_update_manifest.sh [VERSION] [REPO_SLUG] [DMG_PATH]

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

VERSION="${1:-2.1.0}"
REPO_SLUG="${2:-FlorentKurtalani/TextuAI}"
DMG_PATH="${3:-${REPO_DIR}/dist/TextuAI-AppleSilicon.dmg}"

if [ ! -f "${DMG_PATH}" ]; then
    echo "ERROR: DMG not found at ${DMG_PATH}" >&2
    exit 1
fi

DIST_DIR="${REPO_DIR}/dist"
MANIFEST_PATH="${DIST_DIR}/latest.json"
mkdir -p "${DIST_DIR}"

DMG_BASENAME="$(basename "${DMG_PATH}")"
SIZE_BYTES="$(stat -f%z "${DMG_PATH}")"
SHA256="$(shasum -a 256 "${DMG_PATH}" | awk '{print $1}')"
RELEASED_AT="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
DOWNLOAD_URL="https://github.com/${REPO_SLUG}/releases/download/v${VERSION}/${DMG_BASENAME}"
RELEASE_NOTES="Release v2.1.0: 5-Stage Cascaded OCR & Book Reconstruction Pipeline with Default/Custom sidebar mode switch, sequential MLX subprocess RAM isolation (zero collision with Ollama gemma4:31b), disk checkpoints with Stop/Resume, 1D K-Means geometric layout analysis, ROVER sequence alignment + Noisy-Channel conflict resolution (think: false, 45s timeout fallback), strict colophon role separation, native draggable top header bar, and 5-stage live progress stepper."

PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
    PYTHON_BIN="python3"
fi

"${PYTHON_BIN}" - \
    "${MANIFEST_PATH}" \
    "${VERSION}" \
    "${DOWNLOAD_URL}" \
    "${SHA256}" \
    "${SIZE_BYTES}" \
    "${RELEASED_AT}" \
    "${RELEASE_NOTES}" <<'PYEOF'
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
payload = {
    "version": sys.argv[2],
    "download_url": sys.argv[3],
    "sha256": sys.argv[4],
    "size_bytes": int(sys.argv[5]),
    "released_at": sys.argv[6],
    "notes": sys.argv[7],
}
manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PYEOF

echo ""
echo "============================================"
echo "  Update manifest ready: dist/latest.json"
echo "============================================"
echo "  Path         : ${MANIFEST_PATH}"
echo "  Version      : ${VERSION}"
echo "  Download URL : ${DOWNLOAD_URL}"
echo "  Size (bytes) : ${SIZE_BYTES}"
echo "  SHA-256      : ${SHA256}"
echo "  Released At  : ${RELEASED_AT}"
echo "============================================"
