"""Single-pass pre-bucketed Kineto trace index shared by all native analyzers.

Scanning raw Chrome Trace JSON dicts once into lightweight NamedTuples avoids
9x redundant passes over hundreds of thousands of raw dicts and guarantees
consistent `pid`/`tid`, capability probing, `main_pid` inference, and
correlation-ID lookup across every analyzer.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

from ..schema import TraceCapabilities
from .kineto import (
    DL_TIMING_CATS,
    GPU_CATS,
    RUNTIME_CATS,
    format_shape,
    is_comm_kernel_name,
    is_launch_runtime_name,
    is_main_dataloader_wait_name,
)

_STEP_RE = re.compile(r"ProfilerStep\s*#\s*(\d+)")
_HOST_SPAN_CATS = frozenset({"python_function", "user_annotation", "dataloader_timing"})


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _safe_int(val: Any, default: int = -1) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _norm_id(val: Any) -> str:
    return "" if val is None else str(val)


def _runtime_priority(cat: str, name: str) -> int:
    is_launch = is_launch_runtime_name(name)
    is_driver = cat == "cuda_driver"
    if not is_driver and is_launch:
        return 3
    if is_driver and is_launch:
        return 2
    if not is_driver:
        return 1
    return 0


class GpuEvent(NamedTuple):
    ts: float
    end: float
    dur: float
    cat: str  # kernel | gpu_memcpy | gpu_memset
    name: str
    stream: str
    corr: int
    ext_id: int
    is_comm: bool


class RuntimeEvent(NamedTuple):
    pid: str
    tid: str
    ts: float
    end: float
    dur: float
    name: str
    corr: int
    cat: str = "cuda_runtime"


class CpuOpEvent(NamedTuple):
    pid: str
    tid: str
    ts: float
    end: float
    dur: float
    name: str
    shape_str: str
    ext_id: int


class HostSpanEvent(NamedTuple):
    pid: str
    tid: str
    ts: float
    end: float
    dur: float
    cat: str  # python_function | user_annotation | dataloader_timing
    name: str


@dataclass
class TraceIndex:
    """Canonical single-pass index of one rank's PyTorch Kineto trace events."""

    capabilities: TraceCapabilities = field(default_factory=TraceCapabilities)
    main_pid: Optional[str] = None
    gpu_events: List[GpuEvent] = field(default_factory=list)
    runtime_events: List[RuntimeEvent] = field(default_factory=list)
    runtime_by_corr: Dict[int, Tuple[float, float, str]] = field(default_factory=dict)
    cpu_ops: List[CpuOpEvent] = field(default_factory=list)
    host_spans: List[HostSpanEvent] = field(default_factory=list)


TraceSource = Union[TraceIndex, List[Dict[str, Any]]]


def build_trace_index(
    events: List[Dict[str, Any]],
    num_ranks: int = 1,
    rank_ids: Optional[List[int]] = None,
) -> TraceIndex:
    """Build a `TraceIndex` in a single pass over raw Kineto `traceEvents`."""
    gpu_events: List[GpuEvent] = []
    runtime_events: List[RuntimeEvent] = []
    runtime_by_corr: Dict[int, Tuple[float, float, str]] = {}
    runtime_by_corr_prio: Dict[int, int] = {}
    cpu_ops: List[CpuOpEvent] = []
    host_spans: List[HostSpanEvent] = []

    steps = set()
    has_gpu = False
    has_shapes = False
    has_py = False
    has_nccl = False
    has_sync = False

    explicit_pid_votes: Dict[str, int] = defaultdict(int)
    runtime_pid_votes: Dict[str, int] = defaultdict(int)

    for ev in events:
        if not isinstance(ev, dict):
            continue
        ph = ev.get("ph")
        cat = str(ev.get("cat") or "").lower()
        name = str(ev.get("name") or "")
        raw_args = ev.get("args")
        args = raw_args if isinstance(raw_args, dict) else {}

        # Capability flags also cover non-X events if present, matching legacy probe behavior
        if cat in GPU_CATS:
            has_gpu = True
            is_comm = cat == "kernel" and is_comm_kernel_name(name)
            if is_comm:
                has_nccl = True
            if ph != "X":
                continue
            ts = _safe_float(ev.get("ts"))
            dur = _safe_float(ev.get("dur"))
            if ts is None or dur is None or dur <= 0.0:
                continue
            corr = _safe_int(args.get("correlation"))
            ext_id = _safe_int(args.get("External id"))
            raw_stream = args.get("stream")
            if raw_stream is None:
                raw_stream = ev.get("tid")
            stream = "0" if raw_stream is None else str(raw_stream)
            gpu_events.append(
                GpuEvent(ts, ts + dur, dur, cat, name, stream, corr, ext_id, is_comm)
            )
            continue

        if cat in RUNTIME_CATS:
            if "Synchronize" in name:
                has_sync = True
            if ph != "X":
                continue
            ts = _safe_float(ev.get("ts"))
            dur = _safe_float(ev.get("dur"))
            if ts is None or dur is None or dur < 0.0:
                continue
            end = ts + dur
            pid = _norm_id(ev.get("pid"))
            tid = _norm_id(ev.get("tid"))
            if pid:
                runtime_pid_votes[pid] += 1
            # Strictly read `correlation` (never mix with `External id` space)
            corr = _safe_int(args.get("correlation"))
            if corr > 0:
                prio = _runtime_priority(cat, name)
                if prio >= runtime_by_corr_prio.get(corr, -1):
                    runtime_by_corr[corr] = (ts, end, name)
                    runtime_by_corr_prio[corr] = prio
            runtime_events.append(RuntimeEvent(pid, tid, ts, end, dur, name, corr, cat))
            continue

        if cat == "cpu_op":
            raw_dims = args.get("Input Dims")
            if not has_shapes and raw_dims:
                has_shapes = True
            if ph != "X":
                continue
            ts = _safe_float(ev.get("ts"))
            dur = _safe_float(ev.get("dur"))
            if ts is None or dur is None or dur <= 0.0:
                continue
            if name.startswith("ProfilerStep"):
                m = _STEP_RE.match(name)
                if m:
                    steps.add(int(m.group(1)))
            pid = _norm_id(ev.get("pid"))
            tid = _norm_id(ev.get("tid"))
            if pid and name.startswith("ProfilerStep"):
                explicit_pid_votes[pid] += 5
            shape_str = format_shape(raw_dims) if raw_dims else ""
            ext_id = _safe_int(args.get("External id"))
            cpu_ops.append(CpuOpEvent(pid, tid, ts, ts + dur, dur, name, shape_str, ext_id))
            continue

        if cat in _HOST_SPAN_CATS:
            if cat == "python_function":
                has_py = True
            elif cat == "user_annotation":
                if not has_shapes and args.get("Input Dims"):
                    has_shapes = True
            if ph != "X":
                continue
            ts = _safe_float(ev.get("ts"))
            dur = _safe_float(ev.get("dur"))
            if ts is None or dur is None or dur <= 0.0:
                continue
            if cat == "user_annotation" and name.startswith("ProfilerStep"):
                m = _STEP_RE.match(name)
                if m:
                    steps.add(int(m.group(1)))
            pid = _norm_id(ev.get("pid"))
            tid = _norm_id(ev.get("tid"))
            if pid:
                if cat in DL_TIMING_CATS and is_main_dataloader_wait_name(name):
                    explicit_pid_votes[pid] += 10
                elif name.startswith("ProfilerStep"):
                    explicit_pid_votes[pid] += 5
            host_spans.append(HostSpanEvent(pid, tid, ts, ts + dur, dur, cat, name))

    main_pid: Optional[str] = None
    if explicit_pid_votes:
        main_pid = max(explicit_pid_votes.items(), key=lambda x: x[1])[0]
    elif runtime_pid_votes:
        main_pid = max(runtime_pid_votes.items(), key=lambda x: x[1])[0]

    sorted_steps = sorted(steps)
    caps = TraceCapabilities(
        num_ranks=num_ranks,
        rank_ids=rank_ids if rank_ids is not None else [0],
        has_gpu_events=has_gpu,
        has_profiler_steps=bool(sorted_steps),
        profiler_steps=sorted_steps,
        has_input_shapes=has_shapes,
        has_python_stacks=has_py,
        has_nccl_events=has_nccl,
        has_cuda_sync_events=has_sync,
    )
    return TraceIndex(
        capabilities=caps,
        main_pid=main_pid,
        gpu_events=gpu_events,
        runtime_events=runtime_events,
        runtime_by_corr=runtime_by_corr,
        cpu_ops=cpu_ops,
        host_spans=host_spans,
    )


def ensure_trace_index(source: TraceSource) -> TraceIndex:
    """Return `source` directly if already a `TraceIndex`, otherwise build one."""
    if isinstance(source, TraceIndex):
        return source
    return build_trace_index(source)
