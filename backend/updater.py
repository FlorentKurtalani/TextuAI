"""Zero-Account Self-Update Checker & Atomic Installer for TextuAI.

Checks a static JSON release manifest (no accounts, no telemetry, no third-party
updater daemons), verifies downloaded `.dmg` or `.zip` artifacts with streaming
SHA-256 + constant-time comparison, and atomically replaces `/Applications/TextuAI.app`
with automatic rollback on failure.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from backend.ir import normalize_text

DEFAULT_UPDATE_MANIFEST_URL = (
    "https://github.com/florentkurtalani/TextuAI/releases/latest/download/latest.json"
)

_SEMVER_RE = re.compile(r"^[vV]?\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?")
_HEX_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def get_update_manifest_url() -> str:
    """Return the configured update manifest URL or the default GitHub Releases URL."""
    env_url = os.environ.get("TEXTUAI_UPDATE_URL", "").strip()
    return env_url if env_url else DEFAULT_UPDATE_MANIFEST_URL


def parse_semver(version_str: str) -> tuple[int, int, int]:
    """Parse a semantic version string into ``(major, minor, patch)``.

    Strips leading ``v``/``V`` and safely ignores prerelease/build suffixes
    such as ``-rc1`` or ``+build.42``.
    """
    cleaned = normalize_text(str(version_str or "")).strip()
    match = _SEMVER_RE.match(cleaned)
    if not match:
        return (0, 0, 0)
    major = int(match.group(1))
    minor = int(match.group(2) or 0)
    patch = int(match.group(3) or 0)
    return (major, minor, patch)


def is_newer_version(latest: str, current: str) -> bool:
    """Return True if ``latest`` is strictly newer than ``current``."""
    return parse_semver(latest) > parse_semver(current)


def verify_sha256(file_path: Path, expected_sha256: str) -> bool:
    """Stream a file in 1 MiB chunks and validate its SHA-256 in constant time."""
    target = Path(file_path)
    expected = (expected_sha256 or "").strip().lower()
    if expected.startswith("sha256:"):
        expected = expected[7:].strip()
    if not _HEX_SHA256_RE.match(expected) or not target.is_file():
        return False

    digest = hashlib.sha256()
    with target.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)

    actual = digest.hexdigest().lower()
    return hmac.compare_digest(actual, expected)


def check_for_updates(
    current_version: str,
    manifest_url: str | None = None,
    timeout: float = 6.0,
) -> dict[str, Any]:
    """Fetch the update manifest JSON and compare against ``current_version``.

    Never raises uncaught exceptions; returns structured ``offline`` or
    ``unconfigured`` status on network, DNS, HTTP 404, or malformed responses.
    """
    clean_current = normalize_text(str(current_version or "")).strip() or "0.0.0"
    url = (manifest_url if manifest_url is not None else get_update_manifest_url()).strip()
    if not url:
        return {
            "status": "unconfigured",
            "current_version": clean_current,
            "latest_version": None,
            "message": "Update manifest URL is not configured.",
        }

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": f"TextuAI/{clean_current}",
            "Accept": "application/json",
        },
        method="GET",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
        payload = json.loads(raw_bytes.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {
                "status": "unconfigured",
                "current_version": clean_current,
                "latest_version": None,
                "message": "No release manifest published yet (HTTP 404).",
            }
        return {
            "status": "offline",
            "current_version": clean_current,
            "latest_version": None,
            "message": f"Update check failed with HTTP {exc.code}.",
        }
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {
            "status": "offline",
            "current_version": clean_current,
            "latest_version": None,
            "message": normalize_text(f"Unable to reach update server: {exc}"),
        }
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError, TypeError):
        return {
            "status": "offline",
            "current_version": clean_current,
            "latest_version": None,
            "message": "Received an invalid update manifest.",
        }

    if not isinstance(payload, dict):
        return {
            "status": "offline",
            "current_version": clean_current,
            "latest_version": None,
            "message": "Update manifest JSON must be an object.",
        }

    latest_version = normalize_text(str(payload.get("version") or "")).strip()
    if not latest_version:
        return {
            "status": "unconfigured",
            "current_version": clean_current,
            "latest_version": None,
            "message": "Update manifest is missing a version field.",
        }

    download_url = str(payload.get("download_url") or "").strip()
    sha256 = str(payload.get("sha256") or "").strip().lower()
    notes = normalize_text(str(payload.get("notes") or "")).strip()
    raw_size = payload.get("size_bytes")
    size_bytes: int | None
    try:
        size_bytes = int(raw_size) if raw_size is not None else None
    except (TypeError, ValueError):
        size_bytes = None

    if is_newer_version(latest_version, clean_current):
        return {
            "status": "update_available",
            "current_version": clean_current,
            "latest_version": latest_version,
            "download_url": download_url,
            "sha256": sha256,
            "notes": notes,
            "size_bytes": size_bytes,
            "message": f"TextuAI {latest_version} is available.",
        }

    return {
        "status": "up_to_date",
        "current_version": clean_current,
        "latest_version": latest_version,
        "notes": notes,
        "message": f"TextuAI {clean_current} is up to date.",
    }


def _remove_path(path: Path) -> None:
    """Safely remove a file, symlink, or directory tree."""
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _locate_app_bundle(root: Path, expected_name: str = "TextuAI.app") -> Path:
    """Locate ``TextuAI.app`` inside an extracted directory or mounted DMG."""
    direct = root / expected_name
    if direct.is_dir():
        return direct

    for candidate in sorted(root.rglob(expected_name)):
        if "__MACOSX" in candidate.parts:
            continue
        if candidate.is_dir():
            return candidate

    for candidate in sorted(root.glob("*.app")):
        if candidate.is_dir():
            return candidate

    raise FileNotFoundError(f"{expected_name} not found inside update archive.")


def _extract_app_bundle(archive_path: Path, staging_dir: Path) -> Path:
    """Extract ``TextuAI.app`` from a ``.dmg`` or ``.zip`` into ``staging_dir``."""
    suffix = archive_path.suffix.lower()
    extracted_dir = staging_dir / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)

    if suffix == ".dmg":
        mount_dir = staging_dir / "mnt"
        mount_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "/usr/bin/hdiutil",
                "attach",
                "-nobrowse",
                "-readonly",
                "-mountpoint",
                str(mount_dir),
                str(archive_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        try:
            mounted_app = _locate_app_bundle(mount_dir)
            staged_app = extracted_dir / "TextuAI.app"
            subprocess.run(
                ["/usr/bin/ditto", str(mounted_app), str(staged_app)],
                check=True,
                capture_output=True,
                text=True,
            )
            return staged_app
        finally:
            subprocess.run(
                ["/usr/bin/hdiutil", "detach", str(mount_dir), "-force"],
                check=False,
                capture_output=True,
                text=True,
            )

    if suffix == ".zip":
        subprocess.run(
            ["/usr/bin/ditto", "-xk", str(archive_path), str(extracted_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        return _locate_app_bundle(extracted_dir)

    raise ValueError(f"Unsupported update archive format '{suffix or 'unknown'}'. Expected .dmg or .zip.")


def download_and_install_update(
    download_url: str,
    expected_sha256: str,
    *,
    target_app: Path = Path("/Applications/TextuAI.app"),
    relaunch: bool = True,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Download, verify SHA-256, extract, atomically replace ``target_app``, and optionally relaunch."""
    url = (download_url or "").strip()
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"https", "http", "file"} or not url:
        raise ValueError("Invalid download URL.")

    archive_name = Path(parsed.path).name or "TextuAI-update.zip"
    if Path(archive_name).suffix.lower() not in {".dmg", ".zip"}:
        raise ValueError(
            f"Unsupported update artifact '{archive_name}'. Expected a .dmg or .zip file."
        )

    target_path = Path(target_app)
    staging_dir = Path(tempfile.mkdtemp(prefix="textuai_update_"))
    try:
        downloaded_path = staging_dir / archive_name
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "TextuAI-Updater"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            with downloaded_path.open("wb") as out_handle:
                while True:
                    chunk = resp.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    out_handle.write(chunk)

        if not verify_sha256(downloaded_path, expected_sha256):
            raise ValueError("SHA-256 verification failed")

        staged_app = _extract_app_bundle(downloaded_path, staging_dir)

        # Stage inside target_path.parent so final replacement is an atomic same-volume rename.
        target_path.parent.mkdir(parents=True, exist_ok=True)
        incoming_path = target_path.parent / f".{target_path.name}.new"
        backup_path = target_path.parent / f"{target_path.name}.bak"

        _remove_path(incoming_path)
        _remove_path(backup_path)

        subprocess.run(
            ["/usr/bin/ditto", str(staged_app), str(incoming_path)],
            check=True,
            capture_output=True,
            text=True,
        )

        had_existing = target_path.exists() or target_path.is_symlink()
        if had_existing:
            target_path.rename(backup_path)

        try:
            incoming_path.rename(target_path)
        except Exception:
            if had_existing and (backup_path.exists() or backup_path.is_symlink()):
                if not (target_path.exists() or target_path.is_symlink()):
                    backup_path.rename(target_path)
            _remove_path(incoming_path)
            raise
        else:
            if backup_path.exists() or backup_path.is_symlink():
                _remove_path(backup_path)

        # Strip macOS quarantine extended attributes (non-fatal if unavailable).
        try:
            subprocess.run(
                ["/usr/bin/xattr", "-cr", str(target_path)],
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except Exception:
            pass

        if relaunch:
            subprocess.Popen(
                ["/bin/sh", "-c", 'sleep 1.2 && open -a "$1"', "_", str(target_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )

        return {
            "ok": True,
            "installed_path": str(target_path),
            "sha256_verified": True,
            "relaunching": relaunch,
        }
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
