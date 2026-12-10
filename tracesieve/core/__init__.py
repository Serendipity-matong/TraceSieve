"""Shared core primitives: Kineto classification, interval geometry, call frames, and loading."""

from .frames import dedup_frames, is_wrapper_frame, normalize_frame_name, shorten_call_stack
from .intervals import interval_overlap_us, keep_outermost_intervals, merge_intervals, overlaps_any_span
from .kineto import (
    DL_TIMING_CATS,
    EXPLICIT_SYNC_NAMES,
    GPU_CATS,
    RUNTIME_CATS,
    STREAM_WAIT_NAMES,
    SYNC_CALL_NAMES,
    TIMING_GATED_MEMCPY_NAMES,
    classify_compute_kernel_path,
    format_shape,
    infer_bound_type,
    infer_main_pid,
    is_comm_kernel_name,
    is_launch_api_name,
    is_launch_runtime_name,
    is_main_dataloader_wait_name,
)
from .loader import (
    discover_trace_files,
    load_raw_trace,
    pick_steady_state_step,
    probe_capabilities,
)

__all__ = [
    "DL_TIMING_CATS",
    "EXPLICIT_SYNC_NAMES",
    "GPU_CATS",
    "RUNTIME_CATS",
    "STREAM_WAIT_NAMES",
    "SYNC_CALL_NAMES",
    "TIMING_GATED_MEMCPY_NAMES",
    "classify_compute_kernel_path",
    "dedup_frames",
    "discover_trace_files",
    "format_shape",
    "infer_bound_type",
    "infer_main_pid",
    "interval_overlap_us",
    "is_comm_kernel_name",
    "is_launch_api_name",
    "is_launch_runtime_name",
    "is_main_dataloader_wait_name",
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
