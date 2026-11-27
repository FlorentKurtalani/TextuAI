"""XY-Cut geometric 2-column layout segmentation for positioned `TextBlock`s.

Works uniformly on both digital PyMuPDF blocks and Apple Vision `--json` bbox blocks
(or any single-page sequence of `TextBlock` instances carrying `(x0, y0, x1, y1)` bboxes).
"""

from __future__ import annotations

from backend.ir import TextBlock

FULL_WIDTH_RATIO = 0.62
GUTTER_MIN_X_RATIO = 0.30
GUTTER_MAX_X_RATIO = 0.70
GUTTER_MIN_GAP_RATIO = 0.025
MIN_BLOCKS_PER_COLUMN = 2
_NUM_X_BINS = 200
_BAND_OVERLAP_TOL = 4.0


def _bbox_of(blk: TextBlock) -> tuple[float, float, float, float]:
    assert blk.bbox is not None
    x0, y0, x1, y1 = blk.bbox
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _sort_reading_order(indexed_blocks: list[tuple[int, TextBlock]]) -> list[tuple[int, TextBlock]]:
    """Deterministic top-to-bottom, left-to-right reading order preserving original ties."""
    return sorted(
        indexed_blocks,
        key=lambda item: (
            _bbox_of(item[1])[1],
            _bbox_of(item[1])[0],
            item[0],
        ),
    )


def _find_vertical_gutter(
    segment: list[tuple[int, TextBlock]],
    page_width: float,
) -> tuple[float, float] | None:
    """Project `segment` blocks onto horizontal x-bins across `[0.30*W, 0.70*W]`.

    Returns `(gutter_start, gutter_end)` for the widest valid empty vertical gutter
    (`gap >= 0.025 * page_width`) that has `>= 2` blocks strictly on the left,
    `>= 2` blocks strictly on the right, and vertical overlap between both columns.
    Returns `None` if no valid 2-column split exists.
    """
    if len(segment) < MIN_BLOCKS_PER_COLUMN * 2 or page_width <= 0:
        return None

    bin_w = page_width / float(_NUM_X_BINS)
    lo_bin = max(0, int(GUTTER_MIN_X_RATIO * _NUM_X_BINS))
    hi_bin = min(_NUM_X_BINS - 1, int(GUTTER_MAX_X_RATIO * _NUM_X_BINS))
    min_gap = GUTTER_MIN_GAP_RATIO * page_width

    occupancy = [0] * _NUM_X_BINS
    for _, blk in segment:
        x0, _, x1, _ = _bbox_of(blk)
        b0 = max(0, min(_NUM_X_BINS - 1, int(x0 / bin_w)))
        b1 = max(0, min(_NUM_X_BINS - 1, int(x1 / bin_w)))
        for idx in range(b0, b1 + 1):
            occupancy[idx] += 1

    # Collect contiguous zero-occupancy runs inside [lo_bin, hi_bin].
    best_gutter: tuple[float, float] | None = None
    best_score = -1.0

    scan = lo_bin
    while scan <= hi_bin:
        if occupancy[scan] != 0:
            scan += 1
            continue
        run_start = scan
        while scan <= hi_bin and occupancy[scan] == 0:
            scan += 1
        run_end = scan  # exclusive

        g_start = run_start * bin_w
        g_end = run_end * bin_w
        gap_w = g_end - g_start
        if gap_w < min_gap:
            continue

        gutter_x = (g_start + g_end) * 0.5
        left = [item for item in segment if _bbox_of(item[1])[2] <= gutter_x]
        right = [item for item in segment if _bbox_of(item[1])[0] >= gutter_x]
        if len(left) < MIN_BLOCKS_PER_COLUMN or len(right) < MIN_BLOCKS_PER_COLUMN:
            continue

        # Ensure left and right columns genuinely coexist vertically (prevents false splits
        # on single-column pages with a short left block at top and a short right signature below).
        left_y0 = min(_bbox_of(b)[1] for _, b in left)
        left_y1 = max(_bbox_of(b)[3] for _, b in left)
        right_y0 = min(_bbox_of(b)[1] for _, b in right)
        right_y1 = max(_bbox_of(b)[3] for _, b in right)
        if min(left_y1, right_y1) <= max(left_y0, right_y0):
            continue

        # Prefer wider gutters closer to page center.
        center_dist = abs(gutter_x - page_width * 0.5) / page_width
        score = gap_w * (1.0 - 0.35 * center_dist)
        if score > best_score:
            best_score = score
            best_gutter = (g_start, g_end)

    return best_gutter


def _order_narrow_segment(
    segment: list[tuple[int, TextBlock]],
    page_width: float,
    page_height: float,
) -> list[tuple[int, TextBlock]]:
    """Order a horizontal segment of narrower blocks, splitting into Left -> Right if 2-column."""
    if len(segment) < MIN_BLOCKS_PER_COLUMN * 2:
        return _sort_reading_order(segment)

    gutter = _find_vertical_gutter(segment, page_width)
    top_straddlers: list[tuple[int, TextBlock]] = []
    bottom_straddlers: list[tuple[int, TextBlock]] = []
    body_segment = segment

    # Handle centered narrow titles/page numbers strictly above or below 2-column body
    # (e.g. centered chapter title or centered page number bridging x = 0.5 * page_width).
    if gutter is None and page_height > 0:
        center_x = page_width * 0.5
        straddlers = [
            item
            for item in segment
            if _bbox_of(item[1])[0] < center_x < _bbox_of(item[1])[2]
        ]
        non_straddlers = [
            item
            for item in segment
            if not (_bbox_of(item[1])[0] < center_x < _bbox_of(item[1])[2])
        ]
        if straddlers and len(non_straddlers) >= MIN_BLOCKS_PER_COLUMN * 2:
            cand_gutter = _find_vertical_gutter(non_straddlers, page_width)
            if cand_gutter is not None:
                body_y0 = min(_bbox_of(b)[1] for _, b in non_straddlers)
                body_y1 = max(_bbox_of(b)[3] for _, b in non_straddlers)
                # Only peel straddlers that sit strictly above or below the 2-column region.
                if all(
                    _bbox_of(b)[3] <= body_y0 + _BAND_OVERLAP_TOL
                    or _bbox_of(b)[1] >= body_y1 - _BAND_OVERLAP_TOL
                    for _, b in straddlers
                ):
                    gutter = cand_gutter
                    body_segment = non_straddlers
                    for item in straddlers:
                        if _bbox_of(item[1])[3] <= body_y0 + _BAND_OVERLAP_TOL:
                            top_straddlers.append(item)
                        else:
                            bottom_straddlers.append(item)

    if gutter is None:
        return _sort_reading_order(segment)

    gutter_x = (gutter[0] + gutter[1]) * 0.5
    left_col: list[tuple[int, TextBlock]] = []
    right_col: list[tuple[int, TextBlock]] = []
    middle_fallback: list[tuple[int, TextBlock]] = []

    for item in body_segment:
        x0, _, x1, _ = _bbox_of(item[1])
        if x1 <= gutter_x:
            left_col.append(item)
        elif x0 >= gutter_x:
            right_col.append(item)
        else:
            middle_fallback.append(item)

    if len(left_col) < MIN_BLOCKS_PER_COLUMN or len(right_col) < MIN_BLOCKS_PER_COLUMN:
        return _sort_reading_order(segment)

    ordered: list[tuple[int, TextBlock]] = []
    if top_straddlers:
        ordered.extend(_sort_reading_order(top_straddlers))
    ordered.extend(_sort_reading_order(left_col))
    ordered.extend(_sort_reading_order(right_col))
    if middle_fallback:
        ordered.extend(_sort_reading_order(middle_fallback))
    if bottom_straddlers:
        ordered.extend(_sort_reading_order(bottom_straddlers))
    return ordered


def order_blocks_xy_cut(
    blocks: list[TextBlock],
    page_width: float,
    page_height: float,
) -> list[TextBlock]:
    """Order single-page positioned `TextBlock`s using XY-Cut 2-column layout segmentation.

    - Separates full-width blocks (`width >= 0.62 * page_width`, such as page titles,
      running headers, wide tables, and bottom footnotes/footers) from narrower body blocks.
    - Partitions narrower blocks into horizontal bands bounded by full-width separators.
    - Within each band, projects blocks onto x-bins across `[0.30 * W, 0.70 * W]` to detect
      a clear vertical column gutter (`gap >= 0.025 * W`, `>= 2` blocks strictly left and
      `>= 2` blocks strictly right).
    - Emits: full-width top blocks -> Left column (top-to-bottom) -> Right column
      (top-to-bottom) -> full-width bottom blocks.
    - For single-column pages, cleanly preserves deterministic `(y0, x0)` reading order.
    """
    if len(blocks) <= 1 or page_width <= 0 or page_height <= 0:
        return list(blocks)

    positioned: list[tuple[int, TextBlock]] = []
    unpositioned: list[TextBlock] = []
    for idx, blk in enumerate(blocks):
        if blk.bbox is None:
            unpositioned.append(blk)
        else:
            positioned.append((idx, blk))

    if len(positioned) <= 1:
        return [b for _, b in positioned] + unpositioned

    full_width_thresh = FULL_WIDTH_RATIO * page_width
    full_width: list[tuple[int, TextBlock]] = []
    narrow: list[tuple[int, TextBlock]] = []

    for item in positioned:
        x0, _, x1, _ = _bbox_of(item[1])
        if (x1 - x0) >= full_width_thresh:
            full_width.append(item)
        else:
            narrow.append(item)

    # Fast path: no chance of 2-column split -> standard top-to-bottom reading order.
    if len(narrow) < MIN_BLOCKS_PER_COLUMN * 2:
        return [b for _, b in _sort_reading_order(positioned)] + unpositioned

    # Partition narrow blocks into horizontal regions separated by full-width bands.
    full_sorted = _sort_reading_order(full_width)
    if not full_sorted:
        ordered_items = _order_narrow_segment(narrow, page_width, page_height)
        return [b for _, b in ordered_items] + unpositioned

    # Assign each narrow block to the slot relative to full-width separators by vertical midpoint.
    buckets: list[list[tuple[int, TextBlock]]] = [[] for _ in range(len(full_sorted) + 1)]
    for item in narrow:
        _, y0, _, y1 = _bbox_of(item[1])
        y_mid = (y0 + y1) * 0.5
        slot = len(full_sorted)
        for fw_idx, (_, fw_blk) in enumerate(full_sorted):
            _, fy0, _, fy1 = _bbox_of(fw_blk)
            fw_mid = (fy0 + fy1) * 0.5
            if y_mid < fw_mid:
                slot = fw_idx
                break
        buckets[slot].append(item)

    result: list[tuple[int, TextBlock]] = []
    for slot_idx, seg in enumerate(buckets):
        if seg:
            result.extend(_order_narrow_segment(seg, page_width, page_height))
        if slot_idx < len(full_sorted):
            result.append(full_sorted[slot_idx])

    return [b for _, b in result] + unpositioned
