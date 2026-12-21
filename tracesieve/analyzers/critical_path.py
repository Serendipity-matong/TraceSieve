"""Native lightweight, dependency-free Critical Path analyzer for PyTorch Kineto traces.

Implements an O(N log N) causal backward-trace critical-path reconstructor over a
target step/annotation window:
- Follows GPU stream dependencies when the next kernel was already queued before
  the previous kernel finished (`t_prev_gpu >= t_launch`).
- Jumps to the host CPU thread when the GPU was starved waiting for a launch
  (`t_launch > t_prev_gpu`), attributing host time to `data_loading`,
  `gpu_kernel_launch`, or `cpu_bound`.
- Jumps from blocking host-device syncs (`cudaStreamSynchronize`, `cudaFree`,
  blocking D2H `cudaMemcpyAsync`/`hipMemcpyWithStream`) onto the GPU kernel that
  the host blocked waiting for.
- Never crashes with strict assertions when CUDA sync events are absent.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from ..core.intervals import keep_outermost_intervals, merge_intervals
from ..core.kineto import (
    SYNC_CALL_NAMES,
    TIMING_GATED_MEMCPY_NAMES as _TIMING_GATED_MEMCPY_NAMES,
    is_launch_runtime_name as _is_launch_runtime_name,
    is_main_dataloader_wait_name,
)
from ..core.trace_index import TraceIndex, TraceSource, ensure_trace_index
from ..schema import CriticalPathInfo


@dataclass
class CriticalPathResult:
    """Output of the native Critical Path analyzer for one rank."""

    critical_path: CriticalPathInfo = field(default_factory=CriticalPathInfo)
    cp_correlations: Set[int] = field(default_factory=set)
    cp_data_loading_us: float = 0.0


@dataclass
class _GpuEv:
    idx: int
    ts: float
    end: float
    dur: float
    stream: Any
    corr: int
    bound_by: str  # gpu_compute | gpu_communication | gpu_memcpy


_STEP_RE = re.compile(r"^ProfilerStep\s*#\s*(\d+)$")


def _find_annotation_windows(
    idx: TraceIndex,
    annotation: str,
    main_pid: Optional[str],
) -> List[Tuple[float, float, str, str, Optional[int]]]:
    """Return sorted list of `(ts, end, pid, tid, parsed_step_id)` for matching annotation instances."""
    matches: List[Tuple[float, float, str, str, Optional[int]]] = []
    is_step = annotation == "ProfilerStep"
    for sp in idx.host_spans:
        if sp.cat != "user_annotation" or sp.dur <= 0:
            continue
        if main_pid is not None and sp.pid and sp.pid != main_pid:
            continue
        parsed_sid: Optional[int] = None
        if is_step:
            if not sp.name.startswith("ProfilerStep"):
                continue
            m = _STEP_RE.match(sp.name)
            if m:
                parsed_sid = int(m.group(1))
        elif annotation not in sp.name:
            continue
        matches.append((sp.ts, sp.end, sp.pid, sp.tid, parsed_sid))
    for op in idx.cpu_ops:
        if op.dur <= 0:
            continue
        if main_pid is not None and op.pid and op.pid != main_pid:
            continue
        parsed_sid = None
        if is_step:
            if not op.name.startswith("ProfilerStep"):
                continue
            m = _STEP_RE.match(op.name)
            if m:
                parsed_sid = int(m.group(1))
        elif annotation not in op.name:
            continue
        matches.append((op.ts, op.end, op.pid, op.tid, parsed_sid))
    matches.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    kept: List[Tuple[float, float, str, str, Optional[int]]] = []
    for m in matches:
        if kept and m[0] >= kept[-1][0] and m[1] <= kept[-1][1]:
            # Prefer a numbered ProfilerStep#N metadata over an identically-bounded unnumbered span
            if kept[-1][4] is None and m[4] is not None and abs(m[0] - kept[-1][0]) <= 1.0 and abs(m[1] - kept[-1][1]) <= 1.0:
                kept[-1] = m
            continue
        kept.append(m)
    return kept


def _classify_cpu_span(
    start: float,
    end: float,
    dl_spans: List[Tuple[float, float]],
    launch_spans: List[Tuple[float, float]],
    breakdown: Dict[str, float],
    cp_intervals: List[Tuple[float, float]],
) -> float:
    """Attribute a critical-path CPU interval `[start, end]` to data_loading / launch / cpu_bound."""
    dur = end - start
    if dur <= 0:
        return 0.0
    cp_intervals.append((start, end))

    dl_ov = _overlap_sorted(start, end, dl_spans)
    launch_ov = _overlap_sorted(start, end, launch_spans)
    # Prevent dl + launch exceeding dur if a launch occurred inside a DL wrapper
    launch_ov = min(launch_ov, max(0.0, dur - dl_ov))
    cpu_ov = max(0.0, dur - dl_ov - launch_ov)

    if dl_ov > 0:
        breakdown["data_loading"] += dl_ov
    if launch_ov > 0:
        breakdown["gpu_kernel_launch"] += launch_ov
    if cpu_ov > 0:
        breakdown["cpu_bound"] += cpu_ov
    return dl_ov


def _overlap_sorted(start: float, end: float, intervals: List[Tuple[float, float]]) -> float:
    if end <= start or not intervals:
        return 0.0
    total = 0.0
    for s, e in intervals:
        if e <= start:
            continue
        if s >= end:
            break
        ov = min(end, e) - max(start, s)
        if ov > 0:
            total += ov
    return total


def analyze_critical_path(
    source: TraceSource,
    rank: int = 0,
    annotation: Optional[str] = None,
    instance_id: int = 0,
    main_pid: Optional[str] = None,
    step_id: Optional[int] = None,
) -> CriticalPathResult:
    """Reconstruct the causal critical path over a target step/annotation window."""
    idx = ensure_trace_index(source)
    res = CriticalPathResult()
    cp = res.critical_path
    cp.rank = rank

    resolved_main = main_pid or idx.main_pid
    target_ann = annotation or "ProfilerStep"
    windows = _find_annotation_windows(idx, target_ann, resolved_main)
    if not windows:
        cp.notes.append(f"No '{target_ann}' annotation found; skipping step-scoped critical path.")
        return res

    chosen_idx = instance_id if 0 <= instance_id < len(windows) else 0
    if step_id is not None and target_ann == "ProfilerStep":
        for wi, w in enumerate(windows):
            if w[4] == step_id:
                chosen_idx = wi
                break
    win_start, win_end, win_pid, win_tid, _ = windows[chosen_idx]
    cp.step_annotation = target_ann
    cp.step_instance_id = chosen_idx

    rt_by_corr: Dict[int, Tuple[float, float, str, str]] = {}
    rt_by_corr_prio: Dict[int, int] = {}
    win_launched_corrs: Set[int] = set()
    launch_spans_raw: List[Tuple[float, float]] = []
    sync_calls: List[Tuple[float, float, str, str]] = []
    dl_spans_raw: List[Tuple[float, float]] = []

    for rt in idx.runtime_events:
        if rt.dur < 0:
            continue
        if win_pid and rt.pid != win_pid:
            continue
        if rt.ts > win_end:
            continue
        in_win = rt.end >= win_start and rt.ts <= win_end
        if rt.corr > 0:
            is_driver = rt.cat == "cuda_driver"
            is_launch = _is_launch_runtime_name(rt.name)
            prio = (2 if not is_driver else 0) + (1 if is_launch else 0)
            if prio >= rt_by_corr_prio.get(rt.corr, -1):
                rt_by_corr[rt.corr] = (rt.ts, rt.end, rt.name, rt.tid)
                rt_by_corr_prio[rt.corr] = prio
            if in_win:
                win_launched_corrs.add(rt.corr)
        if not in_win or rt.dur <= 0:
            continue
        if _is_launch_runtime_name(rt.name):
            launch_spans_raw.append((max(win_start, rt.ts), min(win_end, rt.end)))
        if rt.name in SYNC_CALL_NAMES:
            if rt.name in _TIMING_GATED_MEMCPY_NAMES and rt.dur < 50.0:
                continue
            sync_calls.append((max(win_start, rt.ts), min(win_end, rt.end), rt.name, rt.tid))

    for sp in idx.host_spans:
        if sp.dur <= 0 or sp.cat not in ("user_annotation", "dataloader_timing"):
            continue
        if win_pid and sp.pid != win_pid:
            continue
        if sp.end < win_start or sp.ts > win_end:
            continue
        if is_main_dataloader_wait_name(sp.name):
            dl_spans_raw.append((max(win_start, sp.ts), min(win_end, sp.end)))

    # Keep GPU events launched during this window OR executing inside this window
    win_gpu: List[_GpuEv] = []
    for g in idx.gpu_events:
        if g.dur <= 0:
            continue
        corr = g.corr if g.corr > 0 else 0
        launched_in_win = corr > 0 and corr in win_launched_corrs
        overlaps_win = g.end > win_start and g.ts < win_end
        if launched_in_win or overlaps_win:
            if g.is_comm:
                btype = "gpu_communication"
            elif g.cat in ("gpu_memcpy", "gpu_memset"):
                btype = "gpu_memcpy"
            else:
                btype = "gpu_compute"
            win_gpu.append(_GpuEv(idx=0, ts=g.ts, end=g.end, dur=g.dur, stream=g.stream, corr=corr, bound_by=btype))

    win_gpu.sort(key=lambda g: (g.ts, g.end))
    for i, g in enumerate(win_gpu):
        g.idx = i

    dl_spans = merge_intervals(keep_outermost_intervals(dl_spans_raw))
    launch_spans = merge_intervals(launch_spans_raw)
    sync_calls.sort(key=lambda x: x[1])
    sync_ends = [s[1] for s in sync_calls]

    # Index GPU events per stream (sorted by end time) and globally by end time
    by_stream: Dict[Any, List[_GpuEv]] = defaultdict(list)
    for g in win_gpu:
        by_stream[g.stream].append(g)
    stream_pos: Dict[int, int] = {}
    for s_list in by_stream.values():
        s_list.sort(key=lambda g: (g.ts, g.end))
        for pos, g in enumerate(s_list):
            stream_pos[g.idx] = pos

    gpu_by_end = sorted(win_gpu, key=lambda g: g.end)
    gpu_end_keys = [g.end for g in gpu_by_end]

    # Determine overall window sink: latest of annotation end or last launched GPU kernel end
    last_gpu: Optional[_GpuEv] = gpu_by_end[-1] if gpu_by_end else None
    sink_end = max(win_end, last_gpu.end if last_gpu else win_end)
    if sink_end <= win_start:
        cp.notes.append("Target annotation window has zero duration.")
        return res

    breakdown: Dict[str, float] = defaultdict(float)
    cp_intervals: List[Tuple[float, float]] = []
    dl_cp_us = 0.0

    # Backward causal walk from sink_end -> win_start
    # State is either ("gpu", gpu_event) or ("cpu", cursor_ts, cursor_tid)
    if last_gpu is not None and last_gpu.end >= win_end - 5.0:
        mode = "gpu"
        cur_gpu: Optional[_GpuEv] = last_gpu
        cur_cpu_ts = sink_end
    else:
        mode = "cpu"
        cur_gpu = None
        cur_cpu_ts = sink_end
    cur_cpu_tid: str = win_tid

    visited_gpu: Set[int] = set()
    visited_sync: Set[int] = set()
    max_steps = len(win_gpu) + len(sync_calls) + 64

    for _ in range(max_steps):
        if mode == "gpu":
            assert cur_gpu is not None
            if cur_gpu.idx in visited_gpu or cur_gpu.end <= win_start:
                break
            visited_gpu.add(cur_gpu.idx)

            seg_start = max(win_start, cur_gpu.ts)
            seg_end = cur_gpu.end
            if seg_end > seg_start:
                breakdown[cur_gpu.bound_by] += seg_end - seg_start
                cp_intervals.append((seg_start, seg_end))
                if cur_gpu.corr > 0:
                    res.cp_correlations.add(cur_gpu.corr)

            if seg_start <= win_start:
                break

            # Predecessor 1: previous GPU event on the same stream
            s_list = by_stream[cur_gpu.stream]
            pos = stream_pos[cur_gpu.idx]
            prev_same_gpu = s_list[pos - 1] if pos > 0 else None
            prev_gpu_end = prev_same_gpu.end if prev_same_gpu is not None else -1.0

            # Predecessor 2: host runtime launch of cur_gpu
            rt = rt_by_corr.get(cur_gpu.corr) if cur_gpu.corr > 0 else None
            launch_ts = rt[0] if rt is not None else -1.0
            launch_end = rt[1] if rt is not None else -1.0

            # Predecessor 3: cross-stream GPU event finishing right before cur_gpu when already queued
            cross_gpu: Optional[_GpuEv] = None
            if launch_end > 0 and (cur_gpu.ts - launch_end) >= 50.0 and prev_gpu_end < cur_gpu.ts - 50.0:
                idx_hi = bisect_right(gpu_end_keys, cur_gpu.ts + 5.0) - 1
                while idx_hi >= 0:
                    cand = gpu_by_end[idx_hi]
                    if cand.end < max(prev_gpu_end, launch_ts):
                        break
                    if cand.idx not in visited_gpu and cand.stream != cur_gpu.stream and cand.end <= cur_gpu.ts + 5.0:
                        cross_gpu = cand
                        break
                    idx_hi -= 1

            # Choose the latest-finishing causal predecessor before cur_gpu.ts
            if cross_gpu is not None and cross_gpu.end >= max(prev_gpu_end, launch_end):
                # Small gap between cross-stream producer and cur_gpu attributed to GPU stream sync
                gap = max(0.0, cur_gpu.ts - cross_gpu.end)
                if gap > 0:
                    breakdown["gpu_communication" if cross_gpu.bound_by == "gpu_communication" else "gpu_compute"] += gap
                    cp_intervals.append((cross_gpu.end, cur_gpu.ts))
                cur_gpu = cross_gpu
                continue

            if prev_same_gpu is not None and prev_gpu_end >= launch_end and prev_same_gpu.idx not in visited_gpu:
                gap = max(0.0, cur_gpu.ts - prev_gpu_end)
                if gap > 0:
                    breakdown["gpu_kernel_launch"] += gap
                    cp_intervals.append((prev_gpu_end, cur_gpu.ts))
                cur_gpu = prev_same_gpu
                continue

            if rt is not None and launch_ts >= win_start:
                # GPU waited for host launch -> jump to CPU at launch_end!
                launch_gap = max(0.0, cur_gpu.ts - launch_end)
                if launch_gap > 0:
                    breakdown["gpu_kernel_launch"] += launch_gap
                    cp_intervals.append((launch_end, cur_gpu.ts))
                mode = "cpu"
                cur_cpu_ts = min(launch_end, cur_gpu.ts)
                cur_cpu_tid = rt[3] or win_tid
                cur_gpu = None
                continue

            # No predecessor found -> attribute remaining gap back to win_start on CPU
            dl_cp_us += _classify_cpu_span(win_start, seg_start, dl_spans, launch_spans, breakdown, cp_intervals)
            break

        else:
            # CPU mode walking backward from cur_cpu_ts toward win_start
            if cur_cpu_ts <= win_start:
                break

            # Find the latest blocking host-device sync ending at or before cur_cpu_ts
            s_idx = bisect_right(sync_ends, cur_cpu_ts + 2.0) - 1
            jumped_to_gpu = False
            while s_idx >= 0:
                if s_idx in visited_sync:
                    s_idx -= 1
                    continue
                s_ts, s_end, _s_name, s_tid = sync_calls[s_idx]
                if s_end <= win_start:
                    break
                if cur_cpu_tid and s_tid and s_tid != cur_cpu_tid:
                    s_idx -= 1
                    continue
                # Check if a GPU kernel started before s_end and finished during [s_ts, min(cur_cpu_ts, s_end + 50us)]
                max_cand_end = min(cur_cpu_ts, s_end + 50.0)
                g_idx = bisect_right(gpu_end_keys, max_cand_end) - 1
                waited_gpu: Optional[_GpuEv] = None
                skew_fallback: Optional[_GpuEv] = None
                while g_idx >= 0:
                    cand = gpu_by_end[g_idx]
                    if cand.end < s_ts:
                        break
                    if cand.idx not in visited_gpu and cand.ts < s_end and cand.end <= cur_cpu_ts:
                        if cand.end <= s_end:
                            waited_gpu = cand
                            break
                        if skew_fallback is None:
                            skew_fallback = cand
                    g_idx -= 1
                if waited_gpu is None:
                    waited_gpu = skew_fallback

                if waited_gpu is not None:
                    visited_sync.add(s_idx)
                    # Attribute CPU time after the waited GPU kernel back to cur_cpu_ts
                    if cur_cpu_ts > waited_gpu.end:
                        dl_cp_us += _classify_cpu_span(
                            max(win_start, waited_gpu.end),
                            cur_cpu_ts,
                            dl_spans,
                            launch_spans,
                            breakdown,
                            cp_intervals,
                        )
                    mode = "gpu"
                    cur_gpu = waited_gpu
                    jumped_to_gpu = True
                    break
                s_idx -= 1

            if not jumped_to_gpu:
                # Pure CPU chain all the way back to win_start
                dl_cp_us += _classify_cpu_span(win_start, cur_cpu_ts, dl_spans, launch_spans, breakdown, cp_intervals)
                break

    total_cp_dur = sum(breakdown.values())
    if total_cp_dur <= 0:
        cp.notes.append("Critical path produced zero duration.")
        return res

    cp.succeeded = True
    cp.total_cp_duration_us = sink_end - win_start
    cp.bound_breakdown_pct = {
        k: round(v / total_cp_dur * 100.0, 2)
        for k, v in sorted(breakdown.items(), key=lambda x: -x[1])
        if v > 0
    }
    cp.cp_intervals = merge_intervals(cp_intervals)
    res.cp_data_loading_us = dl_cp_us
    return res
