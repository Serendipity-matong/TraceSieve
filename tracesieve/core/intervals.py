"""Shared interval geometry helpers for timeline overlap, merging, and nesting."""

from __future__ import annotations

from bisect import bisect_right
from typing import List, Sequence, Tuple


def merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Merge overlapping or adjacent `[start, end]` intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: x[0])
    merged: List[Tuple[float, float]] = [ordered[0]]
    for s, e in ordered[1:]:
        ls, le = merged[-1]
        if s <= le:
            merged[-1] = (ls, max(le, e))
        else:
            merged.append((s, e))
    return merged


def keep_outermost_intervals(spans: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Drop intervals strictly nested inside an enclosing interval on the same timeline."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda x: (x[0], -(x[1] - x[0])))
    kept: List[Tuple[float, float]] = []
    for s, e in ordered:
        if kept and s >= kept[-1][0] and e <= kept[-1][1]:
            continue
        kept.append((s, e))
    return kept


def interval_overlap_us(
    start: float,
    end: float,
    sorted_intervals: Sequence[Tuple[float, float]],
) -> float:
    """Compute total overlap between `[start, end]` and a sorted list of disjoint intervals in O(log N + k)."""
    if end <= start or not sorted_intervals:
        return 0.0
    n = len(sorted_intervals)
    idx = bisect_right(sorted_intervals, (start, float("inf")))
    if idx > 0:
        idx -= 1
    total = 0.0
    while idx < n:
        s, e = sorted_intervals[idx]
        idx += 1
        if e <= start:
            continue
        if s >= end:
            break
        ov = min(end, e) - max(start, s)
        if ov > 0:
            total += ov
    return total


def overlaps_any_span(
    start_us: float,
    end_us: float,
    spans: Sequence[Tuple[float, float]],
    min_ratio: float = 0.5,
    *,
    is_merged: bool = False,
) -> bool:
    """Return True if at least `min_ratio` of `[start_us, end_us]` overlaps `spans`."""
    dur = end_us - start_us
    if dur <= 0 or not spans:
        return False
    merged = spans if is_merged else merge_intervals(spans)
    return interval_overlap_us(start_us, end_us, merged) >= min_ratio * dur
