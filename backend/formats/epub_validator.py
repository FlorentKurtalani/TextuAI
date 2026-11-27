"""Built-in Amazon KDP & EPUB3 structural validator for TextuAI.

Performs 8 concrete checks directly on an `.epub` archive:
1. `mimetype_valid`: First ZIP entry, uncompressed (`ZIP_STORED`), exact `application/epub+zip`.
2. `container_valid`: `META-INF/container.xml` valid XML pointing to a valid `.opf` XML file.
3. `xhtml_well_formed`: Every `.xhtml`/`.html` archive member parses cleanly as strict XML.
4. `nav_valid`: EPUB3 nav document exists with `<nav epub:type="toc">` and 100% of TOC links
   resolve to both an existing `.xhtml` file and existing `#fragment` anchor id.
5. `footnote_anchors_valid`: Every `epub:type="noteref"` and `.fn-back` link resolves to an existing `id`.
6. `figures_valid`: Every `.figure-ref-link` resolves to an existing file + `#id`, every `<img>` `src`
   exists in the archive and is non-empty, and every figure back-link resolves cleanly.
7. `cover_valid`: Any referenced cover image exists in the archive and is > 100 bytes.
8. `kdp_css_compliant`: `style/main.css` does not force `font-size`, `line-height`, `font-family`, `color`,
   or non-zero fixed horizontal margins/width (`px`/`pt`/`cm`/`in`) on `body`.
"""

from __future__ import annotations

import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from backend.ir import normalize_text

_EPUB_NS = "http://www.idpf.org/2007/ops"
_XLINK_NS = "http://www.w3.org/1999/xlink"

_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_NONZERO_FIXED_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:\d*\.[1-9]\d*|[1-9]\d*(?:\.\d+)?)\s*(?:px|pt|cm|in|mm|pc)\b",
    re.IGNORECASE,
)

_FORBIDDEN_BODY_PROPS: frozenset[str] = frozenset(
    {"font-size", "line-height", "font-family", "color"}
)
_FIXED_LAYOUT_BODY_PROPS: frozenset[str] = frozenset(
    {"margin", "margin-left", "margin-right", "width", "max-width", "min-width"}
)


def _local_name(tag: str) -> str:
    """Strip XML namespace URI prefix from an ElementTree tag name."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _get_epub_type_tokens(el: ET.Element) -> set[str]:
    """Return whitespace-delimited `epub:type` tokens on an XML element."""
    raw = (
        el.attrib.get(f"{{{_EPUB_NS}}}type")
        or el.attrib.get("epub:type")
        or ""
    )
    return {tok.strip().lower() for tok in raw.split() if tok.strip()}


def _resolve_zip_path(base_dir: str, rel_href: str) -> str:
    """Resolve a relative EPUB href against a POSIX base directory inside the ZIP."""
    cleaned = unquote(rel_href).strip()
    if cleaned.startswith("/"):
        cleaned = cleaned.lstrip("/")
    joined = posixpath.join(base_dir, cleaned) if base_dir else cleaned
    normalized = posixpath.normpath(joined)
    return "" if normalized == "." else normalized


def _iter_css_rules(css_text: str) -> list[tuple[str, str]]:
    """Extract `(selector_list, declarations_block)` pairs from CSS text."""
    stripped = _CSS_COMMENT_RE.sub("", normalize_text(css_text))
    rules: list[tuple[str, str]] = []
    pos = 0
    length = len(stripped)

    while pos < length:
        open_idx = stripped.find("{", pos)
        if open_idx == -1:
            break
        selector = stripped[pos:open_idx].strip()

        depth = 1
        scan = open_idx + 1
        while scan < length and depth > 0:
            ch = stripped[scan]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            scan += 1

        body = stripped[open_idx + 1 : scan - 1].strip()
        pos = scan

        if not selector:
            continue
        if selector.startswith("@"):
            if selector.lower().startswith(("@media", "@supports")):
                rules.extend(_iter_css_rules(body))
            continue
        rules.append((selector, body))

    return rules


def _check_kdp_css(css_text: str) -> list[str]:
    """Return a list of Amazon KDP Reflowable CSS violations found in `body` rules."""
    violations: list[str] = []
    for selector_list, decl_block in _iter_css_rules(css_text):
        selectors = [s.strip().lower() for s in selector_list.split(",") if s.strip()]
        if "body" not in selectors:
            continue

        for raw_decl in decl_block.split(";"):
            decl = raw_decl.strip()
            if not decl or ":" not in decl:
                continue
            prop, val = decl.split(":", 1)
            prop_l = prop.strip().lower()
            val_clean = val.strip()

            if prop_l in _FORBIDDEN_BODY_PROPS:
                violations.append(
                    f"KDP CSS: `body` must not force `{prop_l}: {val_clean}` (blocks Kindle user typography controls)."
                )
            elif prop_l in _FIXED_LAYOUT_BODY_PROPS and _NONZERO_FIXED_UNIT_RE.search(val_clean):
                violations.append(
                    f"KDP CSS: `body` must not set fixed non-zero `{prop_l}: {val_clean}`."
                )

    return violations


def validate_epub(epub_path: Path) -> dict[str, Any]:
    """Validate an EPUB3 archive for structural integrity and Amazon KDP readiness.

    Returns a dictionary containing:
    - ``valid``: True if all structural EPUB3 checks pass with zero errors.
    - ``kindle_ready``: True if ``valid`` and ``kdp_css_compliant`` is True.
    - ``checks``: Mapping of the 8 boolean checks.
    - ``noteref_count``, ``footnote_count``, ``toc_links_verified``, ``toc_links_total``,
      ``figures_verified``, ``has_cover``, ``broken_anchors``, ``errors``, ``warnings``.
    """
    path = Path(epub_path)
    errors: list[str] = []
    warnings: list[str] = []
    broken_anchors: list[str] = []

    checks: dict[str, bool] = {
        "mimetype_valid": False,
        "container_valid": False,
        "xhtml_well_formed": False,
        "nav_valid": False,
        "footnote_anchors_valid": False,
        "figures_valid": False,
        "cover_valid": False,
        "kdp_css_compliant": False,
    }
    noteref_count = 0
    footnote_count = 0
    toc_links_verified = 0
    toc_links_total = 0
    figures_verified = 0
    has_cover = False

    def _result() -> dict[str, Any]:
        valid = not errors
        return {
            "valid": valid,
            "kindle_ready": bool(valid and checks["kdp_css_compliant"]),
            "checks": checks,
            "noteref_count": noteref_count,
            "footnote_count": footnote_count,
            "toc_links_verified": toc_links_verified,
            "toc_links_total": toc_links_total,
            "figures_verified": figures_verified,
            "has_cover": has_cover,
            "broken_anchors": broken_anchors,
            "errors": errors,
            "warnings": warnings,
        }

    if not path.is_file():
        errors.append(f"EPUB file does not exist: {path}")
        return _result()

    try:
        zf_ctx = zipfile.ZipFile(path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        errors.append(f"Invalid EPUB ZIP archive: {exc}")
        return _result()

    with zf_ctx as zf:
        infos = zf.infolist()
        name_set = {info.filename for info in infos}

        # 1. mimetype_valid
        if not infos:
            errors.append("EPUB ZIP archive is empty.")
        else:
            first = infos[0]
            if first.filename != "mimetype":
                errors.append(
                    f"First ZIP entry must be 'mimetype', found '{first.filename}'."
                )
            elif first.compress_type != zipfile.ZIP_STORED:
                errors.append(
                    f"'mimetype' entry must be uncompressed (ZIP_STORED), found compress_type={first.compress_type}."
                )
            else:
                mime_bytes = zf.read("mimetype")
                if mime_bytes != b"application/epub+zip":
                    errors.append(
                        f"'mimetype' content must be exact b'application/epub+zip', found {mime_bytes!r}."
                    )
                else:
                    checks["mimetype_valid"] = True

        # 2. container_valid
        opf_path: str | None = None
        opf_dir = ""
        opf_root: ET.Element | None = None
        manifest_items: dict[str, dict[str, str]] = {}

        if "META-INF/container.xml" not in name_set:
            errors.append("Missing required 'META-INF/container.xml'.")
        else:
            try:
                container_root = ET.fromstring(zf.read("META-INF/container.xml"))
            except ET.ParseError as exc:
                errors.append(f"Invalid XML in META-INF/container.xml: {exc}")
            else:
                rootfile_el: ET.Element | None = None
                for el in container_root.iter():
                    if _local_name(el.tag).lower() == "rootfile" and el.attrib.get("full-path"):
                        rootfile_el = el
                        break

                if rootfile_el is None:
                    errors.append("META-INF/container.xml missing <rootfile full-path='...'>.")
                else:
                    candidate_opf = _resolve_zip_path("", rootfile_el.attrib["full-path"])
                    if candidate_opf not in name_set:
                        errors.append(
                            f"OPF package referenced by container.xml not found in archive: '{candidate_opf}'."
                        )
                    else:
                        try:
                            opf_root = ET.fromstring(zf.read(candidate_opf))
                        except ET.ParseError as exc:
                            errors.append(f"Invalid XML in OPF '{candidate_opf}': {exc}")
                        else:
                            opf_path = candidate_opf
                            opf_dir = posixpath.dirname(candidate_opf)
                            checks["container_valid"] = True
                            for el in opf_root.iter():
                                if _local_name(el.tag).lower() == "item":
                                    item_id = (el.attrib.get("id") or "").strip()
                                    href = (el.attrib.get("href") or "").strip()
                                    if item_id and href:
                                        manifest_items[item_id] = {
                                            "href": _resolve_zip_path(opf_dir, href),
                                            "media_type": (el.attrib.get("media-type") or "").strip(),
                                            "properties": (el.attrib.get("properties") or "").strip(),
                                        }

        # 3. xhtml_well_formed
        xhtml_entries = [
            info.filename
            for info in infos
            if not info.filename.startswith("__MACOSX/")
            and info.filename.lower().endswith((".xhtml", ".html"))
        ]
        parsed_xhtml: dict[str, ET.Element] = {}
        ids_by_file: dict[str, set[str]] = {}

        if not xhtml_entries:
            errors.append("EPUB archive contains no .xhtml/.html content documents.")
        else:
            all_well_formed = True
            for entry in xhtml_entries:
                try:
                    root = ET.fromstring(zf.read(entry))
                except ET.ParseError as exc:
                    all_well_formed = False
                    errors.append(f"Malformed XHTML in '{entry}': {exc}")
                else:
                    parsed_xhtml[entry] = root
                    ids_by_file[entry] = {
                        el.attrib["id"]
                        for el in root.iter()
                        if el.attrib.get("id")
                    }
            checks["xhtml_well_formed"] = all_well_formed

        # 4. nav_valid (100% of TOC links verified: both file existence and #fragment anchor)
        nav_path: str | None = None
        for item in manifest_items.values():
            if "nav" in item["properties"].split():
                nav_path = item["href"]
                break
        if nav_path is None:
            for entry in xhtml_entries:
                if posixpath.basename(entry).lower() == "nav.xhtml":
                    nav_path = entry
                    break

        if nav_path is None or nav_path not in name_set:
            errors.append("Missing EPUB3 navigation document (nav.xhtml / properties='nav').")
        elif nav_path not in parsed_xhtml:
            errors.append(f"Navigation document '{nav_path}' could not be parsed as XML.")
        else:
            nav_root = parsed_xhtml[nav_path]
            nav_dir = posixpath.dirname(nav_path)
            toc_navs = [
                el
                for el in nav_root.iter()
                if _local_name(el.tag).lower() == "nav" and "toc" in _get_epub_type_tokens(el)
            ]
            if not toc_navs:
                errors.append(f"Navigation document '{nav_path}' missing <nav epub:type='toc'>.")
            else:
                broken_nav_links: list[str] = []
                for nav_el in toc_navs:
                    for a_el in nav_el.iter():
                        if _local_name(a_el.tag).lower() != "a":
                            continue
                        toc_links_total += 1
                        href = (a_el.attrib.get("href") or "").strip()
                        if not href:
                            broken_nav_links.append(f"{nav_path} -> empty href")
                            continue
                        file_part, frag = (href.split("#", 1) + [""])[:2]
                        target_file = (
                            nav_path if not file_part else _resolve_zip_path(nav_dir, file_part)
                        )
                        if target_file not in name_set:
                            broken_nav_links.append(f"{nav_path} -> {href} (missing file)")
                            continue
                        if frag:
                            target_id = unquote(frag)
                            if target_file not in ids_by_file or target_id not in ids_by_file[target_file]:
                                broken_nav_links.append(f"{nav_path} -> {href} (missing anchor #{frag})")
                                continue
                        toc_links_verified += 1

                # Also verify inline TOC page links (`toc_page.xhtml`) if present.
                for entry, root in parsed_xhtml.items():
                    if posixpath.basename(entry).lower() != "toc_page.xhtml":
                        continue
                    tdir = posixpath.dirname(entry)
                    for a_el in root.iter():
                        if _local_name(a_el.tag).lower() != "a":
                            continue
                        href = (a_el.attrib.get("href") or "").strip()
                        if not href:
                            broken_nav_links.append(f"{entry} -> empty href")
                            continue
                        file_part, frag = (href.split("#", 1) + [""])[:2]
                        target_file = entry if not file_part else _resolve_zip_path(tdir, file_part)
                        if target_file not in name_set:
                            broken_nav_links.append(f"{entry} -> {href} (missing file)")
                            continue
                        if frag:
                            target_id = unquote(frag)
                            if target_file not in ids_by_file or target_id not in ids_by_file[target_file]:
                                broken_nav_links.append(f"{entry} -> {href} (missing anchor #{frag})")

                if toc_links_total == 0:
                    errors.append(
                        f"Navigation document '{nav_path}' contains no valid TOC <a> links."
                    )
                if broken_nav_links:
                    for b in broken_nav_links:
                        errors.append(f"Broken TOC link: {b}")
                if toc_links_total > 0 and toc_links_verified == toc_links_total and not broken_nav_links:
                    checks["nav_valid"] = True

        # Helper to resolve internal XHTML anchor links
        def _validate_anchor_link(
            source_file: str,
            href: str,
            label: str,
            err_prefix: str,
            *,
            require_fragment: bool = True,
        ) -> bool:
            if not href:
                msg = f"{source_file}: {label} has empty href"
                broken_anchors.append(msg)
                errors.append(f"{err_prefix}: {msg}")
                return False
            if href.startswith("#"):
                target_id = unquote(href[1:])
                if not target_id or target_id not in ids_by_file.get(source_file, set()):
                    msg = f"{source_file}: {label} href='{href}' target id not found"
                    broken_anchors.append(msg)
                    errors.append(f"{err_prefix}: {msg}")
                    return False
                return True
            if "#" in href:
                rel_part, frag = href.split("#", 1)
                target_file = _resolve_zip_path(posixpath.dirname(source_file), rel_part)
                target_id = unquote(frag)
                if target_file not in ids_by_file or target_id not in ids_by_file[target_file]:
                    msg = f"{source_file}: {label} href='{href}' target not found"
                    broken_anchors.append(msg)
                    errors.append(f"{err_prefix}: {msg}")
                    return False
                return True
            if require_fragment:
                msg = f"{source_file}: {label} href='{href}' missing fragment identifier"
                broken_anchors.append(msg)
                errors.append(f"{err_prefix}: {msg}")
                return False
            target_file = _resolve_zip_path(posixpath.dirname(source_file), href)
            if target_file not in name_set:
                msg = f"{source_file}: {label} href='{href}' target file not found"
                broken_anchors.append(msg)
                errors.append(f"{err_prefix}: {msg}")
                return False
            return True

        # 5. footnote_anchors_valid
        fn_broken = 0
        for entry, root in parsed_xhtml.items():
            for el in root.iter():
                tag = _local_name(el.tag).lower()
                epub_types = _get_epub_type_tokens(el)
                role = (el.attrib.get("role") or "").strip().lower()
                classes = set((el.attrib.get("class") or "").split())

                if "footnote" in epub_types or role == "doc-footnote":
                    footnote_count += 1

                if tag == "a":
                    href = (el.attrib.get("href") or "").strip()
                    if "noteref" in epub_types or role == "doc-noteref":
                        noteref_count += 1
                        if not _validate_anchor_link(entry, href, "noteref", "Broken footnote anchor"):
                            fn_broken += 1
                    if "fn-back" in classes:
                        if not _validate_anchor_link(entry, href, "fn-back", "Broken footnote anchor"):
                            fn_broken += 1

        checks["footnote_anchors_valid"] = fn_broken == 0

        # Identify cover XHTML pages so cover <img> checks remain scoped to cover_valid
        cover_pages: set[str] = {
            entry
            for entry in parsed_xhtml
            if posixpath.basename(entry).lower() == "cover.xhtml"
        }
        if "cover" in manifest_items and manifest_items["cover"]["href"] in parsed_xhtml:
            cover_pages.add(manifest_items["cover"]["href"])

        # 6. figures_valid
        figures_ok = True
        for entry, root in parsed_xhtml.items():
            entry_dir = posixpath.dirname(entry)
            is_cover_page = entry in cover_pages

            for el in root.iter():
                tag = _local_name(el.tag).lower()
                classes = set((el.attrib.get("class") or "").split())

                # 6a. Every figure-ref-link resolves to an existing file + #id
                if tag == "a" and "figure-ref-link" in classes:
                    href = (el.attrib.get("href") or "").strip()
                    if not _validate_anchor_link(
                        entry,
                        href,
                        "figure-ref-link",
                        "Broken figure link",
                        require_fragment=True,
                    ):
                        figures_ok = False

                # 6b. Every non-cover <img> src exists in the ZIP and is non-empty
                if tag == "img" and not is_cover_page:
                    src = (el.attrib.get("src") or "").strip()
                    if not src:
                        figures_ok = False
                        errors.append(f"Empty <img> src in '{entry}'.")
                    else:
                        target_img = _resolve_zip_path(entry_dir, src)
                        if target_img not in name_set:
                            figures_ok = False
                            errors.append(
                                f"Missing figure image '{target_img}' referenced from '{entry}'."
                            )
                        else:
                            img_data = zf.read(target_img)
                            if len(img_data) == 0:
                                figures_ok = False
                                errors.append(
                                    f"Empty figure image '{target_img}' (0 bytes) referenced from '{entry}'."
                                )
                            else:
                                figures_verified += 1

                # 6c. Every back-link inside <figure> resolves cleanly
                if tag == "figure":
                    for child in el.iter():
                        if _local_name(child.tag).lower() == "a":
                            c_classes = set((child.attrib.get("class") or "").split())
                            if "fn-back" in c_classes or "fig-back" in c_classes:
                                href = (child.attrib.get("href") or "").strip()
                                if not _validate_anchor_link(
                                    entry,
                                    href,
                                    "figure-back-link",
                                    "Broken figure back-link",
                                    require_fragment=True,
                                ):
                                    figures_ok = False

        checks["figures_valid"] = figures_ok

        # 7. cover_valid
        cover_targets: set[str] = set()
        if opf_root is not None:
            for item_id, item in manifest_items.items():
                if "cover-image" in item["properties"].split():
                    cover_targets.add(item["href"])
            for el in opf_root.iter():
                if _local_name(el.tag).lower() == "meta" and (el.attrib.get("name") or "").strip().lower() == "cover":
                    ref_id = (el.attrib.get("content") or "").strip()
                    if ref_id in manifest_items:
                        cover_targets.add(manifest_items[ref_id]["href"])
                    elif ref_id:
                        cover_targets.add(_resolve_zip_path(opf_dir, ref_id))

        for cpage in sorted(cover_pages):
            cdir = posixpath.dirname(cpage)
            for el in parsed_xhtml[cpage].iter():
                tag = _local_name(el.tag).lower()
                if tag == "img":
                    src = (el.attrib.get("src") or "").strip()
                    if src:
                        cover_targets.add(_resolve_zip_path(cdir, src))
                elif tag == "image":
                    href = (
                        el.attrib.get("href")
                        or el.attrib.get(f"{{{_XLINK_NS}}}href")
                        or ""
                    ).strip()
                    if href:
                        cover_targets.add(_resolve_zip_path(cdir, href))

        if not cover_targets:
            has_cover = False
            checks["cover_valid"] = True
        else:
            has_cover = True
            cover_ok = True
            for target in sorted(cover_targets):
                if target not in name_set:
                    cover_ok = False
                    errors.append(f"Referenced cover image missing from EPUB archive: '{target}'.")
                else:
                    size = len(zf.read(target))
                    if size <= 100:
                        cover_ok = False
                        errors.append(
                            f"Referenced cover image '{target}' is too small ({size} bytes; expected > 100 bytes)."
                        )
            checks["cover_valid"] = cover_ok

        # 8. kdp_css_compliant
        css_targets: list[str] = []
        if opf_path is not None:
            main_css = _resolve_zip_path(opf_dir, "style/main.css")
            if main_css in name_set:
                css_targets.append(main_css)
        if not css_targets:
            css_targets = [
                info.filename
                for info in infos
                if info.filename.lower().endswith("style/main.css")
            ]
        if not css_targets:
            css_targets = [
                info.filename
                for info in infos
                if info.filename.lower().endswith(".css")
            ]

        css_violations: list[str] = []
        for css_file in css_targets:
            css_raw = zf.read(css_file).decode("utf-8", errors="replace")
            css_violations.extend(_check_kdp_css(css_raw))

        if css_violations:
            checks["kdp_css_compliant"] = False
            warnings.extend(css_violations)
        else:
            checks["kdp_css_compliant"] = True

    return _result()
