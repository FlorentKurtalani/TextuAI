#!/usr/bin/env python3
"""Local Private Real-Book Golden Regression Harness for TextuAI v3.0 Core.

Tests Core v3.0 directly against real scanned Albanian PDF books outside git
(`~/Desktop/Converted books/`). Asserts hard quality & speed gates so regressions
can never hide behind synthetic fixtures.
"""

from __future__ import annotations

import re
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core import convert_file

BOOKS_DIR = Path.home() / "Desktop" / "Converted books"
REAL_BOOKS = [
    ("52-Kritika e arsyes instrumentale.pdf", "1-5"),
    ("254-Obelisku i zi - Remark.pdf", "1-5"),
    ("254-Obelisku i zi - Remark.pdf", "11-15"),
]


def main() -> int:
    if not BOOKS_DIR.is_dir():
        print(f"SKIP: {BOOKS_DIR} not found on this machine.")
        return 0

    failures: list[str] = []
    for name, prange in REAL_BOOKS:
        pdf_path = BOOKS_DIR / name
        if not pdf_path.is_file():
            print(f"SKIP: {pdf_path} missing")
            continue

        t0 = time.perf_counter()
        res = convert_file(
            pdf_path,
            output_format="md",
            ocr_enabled=True,
            clean_book_text=True,
            albanian_fix=True,
            page_range=prange,
        )
        elapsed = time.perf_counter() - t0
        md = res.after_text
        stats = res.doc.stats
        n_pages = max(1, res.doc.metadata.page_count)
        sec_per_page = elapsed / n_pages

        leaked_nums = [ln.strip() for ln in md.splitlines() if re.fullmatch(r"\d{1,3}", ln.strip())]
        broken_hy = re.findall(r"\b[A-Za-zëçËÇ]{2,}\s?-\s+[a-zëç]{2,}\b", md)
        headings = [b.text for b in res.doc.blocks if b.kind == "heading"]

        print("\n" + "=" * 74)
        print(f"CORE v3.0 REAL BOOK: {name} [pages {prange}]")
        print(f"  Time       : {elapsed:.2f}s ({sec_per_page:.2f}s/page) | pages={n_pages} | rotated_fixed={stats.rotated_pages_fixed}")
        print(f"  Stats      : headers_rm={stats.headers_removed} pgnum_rm={stats.page_numbers_removed} hyphens={stats.hyphens_rejoined} diacritics={stats.diacritics_fixed} headings={len(headings)}")
        print(f"  Quality    : leaked_page_nums={leaked_nums} | broken_hyphens={len(broken_hy)} {broken_hy[:5]}")
        print(f"  Headings   : {headings[:8]}")
        print(f"  Excerpt    :\n{md[:650]}\n")

        # Hard Quality Gates
        if sec_per_page > 0.45:
            failures.append(f"{name}[{prange}]: too slow ({sec_per_page:.2f}s/page > 0.45s)")
        if n_pages != 5:
            failures.append(f"{name}[{prange}]: rotated portrait pages were sliced! expected 5 pages, got {n_pages}")
        if leaked_nums:
            failures.append(f"{name}[{prange}]: leaked standalone page numbers: {leaked_nums}")
        if len(broken_hy) > 2:
            failures.append(f"{name}[{prange}]: too many broken inline hyphens ({len(broken_hy)}): {broken_hy[:6]}")

    if failures:
        print("\nREAL-BOOK GOLDEN HARNESS FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("\nREAL-BOOK GOLDEN HARNESS PASSED (ALL GATES GREEN)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
