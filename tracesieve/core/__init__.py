"""Shared core primitives: interval geometry, call-frame normalization, and trace loading."""

from .frames import dedup_frames, is_wrapper_frame, normalize_frame_name, shorten_call_stack
from .intervals import interval_overlap_us, keep_outermost_intervals, merge_intervals, overlaps_any_span
from .loader import (
    discover_trace_files,
    ensure_sibling_engines_on_path,
    load_raw_trace,
    pick_steady_state_step,
    probe_capabilities,
)

__all__ = [
    "dedup_frames",
    "discover_trace_files",
    "ensure_sibling_engines_on_path",
    "interval_overlap_us",
    "is_wrapper_frame",
    "keep_outermost_intervals",
    "load_raw_trace",
    "merge_intervals",
    "normalize_frame_name",
    "overlaps_any_span",
    "pick_steady_state_step",
    "probe_capabilities",
    "shorten_call_stack",
]
