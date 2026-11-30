"""Phase 2 Plugin — Amazon KDP EPUB3 Structural Validator (`plugins/kdp_validator.py`).

Post-export validator checking mimetype storage, container.xml, well-formed XHTML, and TOC/Nav.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from core.ir import DocumentIR


def validate_epub_file(epub_path: Path) -> dict[str, Any]:
    checks: list[str] = []
    errors: list[str] = []

    if not epub_path.is_file():
        return {"valid": False, "checks": [], "errors": ["EPUB file does not exist."]}

    try:
        with zipfile.ZipFile(epub_path, "r") as zf:
            infos = zf.infolist()
            names = [i.filename for i in infos]

            # 1. mimetype must be first, uncompressed, exact string
            if infos and infos[0].filename == "mimetype":
                mt = zf.read("mimetype").decode("ascii", errors="replace").strip()
                if infos[0].compress_type == zipfile.ZIP_STORED and mt == "application/epub+zip":
                    checks.append("mimetype")
                else:
                    errors.append("mimetype must be stored uncompressed as 'application/epub+zip'.")
            else:
                errors.append("mimetype is missing or not the first ZIP entry.")

            # 2. META-INF/container.xml
            if "META-INF/container.xml" in names:
                try:
                    ET.fromstring(zf.read("META-INF/container.xml"))
                    checks.append("container.xml")
                except ET.ParseError as exc:
                    errors.append(f"Invalid container.xml: {exc}")
            else:
                errors.append("Missing META-INF/container.xml.")

            # 3. Well-formed XHTML content files
            xhtml_files = [n for n in names if n.endswith((".xhtml", ".html"))]
            if not xhtml_files:
                errors.append("No XHTML content documents found.")
            else:
                bad_xml = 0
                for xf in xhtml_files:
                    try:
                        ET.fromstring(zf.read(xf))
                    except ET.ParseError as exc:
                        bad_xml += 1
                        errors.append(f"Malformed XHTML '{xf}': {exc}")
                if bad_xml == 0:
                    checks.append(f"XHTML({len(xhtml_files)})")

            # 4. Navigation / TOC presence
            if any(n.endswith(("nav.xhtml", "toc.ncx")) for n in names):
                checks.append("TOC")
            else:
                errors.append("Missing EPUB navigation (nav.xhtml / toc.ncx).")
    except zipfile.BadZipFile:
        errors.append("Corrupted ZIP/EPUB archive.")

    return {"valid": len(errors) == 0, "checks": checks, "errors": errors}


class KdpValidatorPlugin:
    id = "kdp_validator"
    name = "Kindle KDP Validator"
    hook = "post_export"

    def is_available(self) -> bool:
        return True

    def transform(self, doc: DocumentIR, config: dict[str, Any]) -> DocumentIR:
        out_str = str(doc.extensions.get("_output_path") or "")
        if not out_str or not out_str.lower().endswith(".epub"):
            return doc
        doc.extensions["kdp_validator"] = validate_epub_file(Path(out_str))
        return doc


__all__ = ["KdpValidatorPlugin", "validate_epub_file"]
