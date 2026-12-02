"""Shared interval geometry helpers for timeline overlap, merging, and nesting."""

from __future__ import annotations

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
    """Compute total overlap between `[start, end]` and a sorted list of disjoint intervals."""
    if end <= start or not sorted_intervals:
        return 0.0
    total = 0.0
    for s, e in sorted_intervals:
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
) -> bool:
    """Return True if at least `min_ratio` of `[start_us, end_us]` overlaps `spans`."""
    dur = end_us - start_us
    if dur <= 0 or not spans:
        return False
    ov = 0.0
    for s, e in spans:
        if e <= start_us or s >= end_us:
            continue
        ov += min(end_us, e) - max(start_us, s)
    return ov >= min_ratio * dur
