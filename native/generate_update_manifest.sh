#!/usr/bin/env bash
set -euo pipefail

# Generate GitHub Releases update manifest (dist/latest.json) for TextuAI.
# Usage:
#   bash native/generate_update_manifest.sh [VERSION] [REPO_SLUG] [DMG_PATH]

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

VERSION="${1:-2.0.0}"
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
RELEASE_NOTES="TextuAI v2.0.0: 90/9/1 Cognitive Book Engine with Evidence-Quoted Book Comprehension & Unified Colophon, XY-Cut 2-column layout, selective MLX crop re-read, EditVeto anti-hallucination gate (preserves Albanian Geg dialect & archaic forms), 3-filter Heading Sequence Auditor, 100% hyperlinked TOC, semantic tables, lists, Clickable B&W Figure Appendix, and live AI Audit tab."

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
