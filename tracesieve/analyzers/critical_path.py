"""Native lightweight, dependency-free Critical Path analyzer for PyTorch Kineto traces.

Replaces HTA's heavy pandas/networkx `CPGraph` with an O(N log N) causal
backward-trace critical-path reconstructor over a target step/annotation window:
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
from typing import Any, Dict, List, Optional, Set, Tuple

from ..core.intervals import keep_outermost_intervals, merge_intervals
from ..extractors.comm import is_comm_kernel_name
from ..extractors.common import infer_main_pid, is_main_dataloader_wait_name
from ..schema import CriticalPathInfo
from .timeline import SYNC_CALL_NAMES, _TIMING_GATED_MEMCPY_NAMES

_GPU_CATS = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})
_RUNTIME_CATS = frozenset({"cuda_runtime", "cuda_driver", "hip_runtime"})


def _is_launch_runtime_name(name: str) -> bool:
    low = name.lower()
    return (
        "launch" in low
        or "memcpyasync" in low
        or "memsetasync" in low
        or "graphlaunch" in low
    )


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


def _find_annotation_windows(
    events: List[Dict[str, Any]],
    annotation: str,
    main_pid: Optional[str],
) -> List[Tuple[float, float, Any, Any]]:
    """Return sorted list of `(ts, end, pid, tid)` for matching annotation instances."""
    matches: List[Tuple[float, float, Any, Any]] = []
    is_step = annotation == "ProfilerStep"
    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        if cat not in ("user_annotation", "cpu_op"):
            continue
        dur = float(ev.get("dur", 0.0) or 0.0)
        if dur <= 0:
            continue
        pid = str(ev.get("pid", ""))
        if main_pid is not None and pid and pid != main_pid:
            continue
        name = str(ev.get("name", ""))
        if is_step:
            if not name.startswith("ProfilerStep"):
                continue
        else:
            if annotation not in name:
                continue
        ts = float(ev.get("ts", 0.0) or 0.0)
        matches.append((ts, ts + dur, ev.get("pid"), ev.get("tid")))
    matches.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    # Drop nested duplicate annotations
    kept: List[Tuple[float, float, Any, Any]] = []
    for m in matches:
        if kept and m[0] >= kept[-1][0] and m[1] <= kept[-1][1]:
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
    events: List[Dict[str, Any]],
    rank: int = 0,
    annotation: Optional[str] = None,
    instance_id: int = 0,
    main_pid: Optional[str] = None,
) -> CriticalPathResult:
    """Reconstruct the causal critical path over a target step/annotation window."""
    res = CriticalPathResult()
    cp = res.critical_path
    cp.rank = rank

    resolved_main = main_pid or infer_main_pid(events)
    target_ann = annotation or "ProfilerStep"
    windows = _find_annotation_windows(events, target_ann, resolved_main)
    if not windows:
        cp.notes.append(f"No '{target_ann}' annotation found; skipping step-scoped critical path.")
        return res

    chosen_idx = instance_id if 0 <= instance_id < len(windows) else 0
    win_start, win_end, win_pid, win_tid = windows[chosen_idx]
    cp.step_annotation = target_ann
    cp.step_instance_id = chosen_idx

    # Collect runtime launches, sync calls, DataLoader spans, and GPU events relevant to [win_start, win_end]
    rt_by_corr: Dict[int, Tuple[float, float, str]] = {}
    launch_spans_raw: List[Tuple[float, float]] = []
    sync_calls: List[Tuple[float, float, str]] = []
    dl_spans_raw: List[Tuple[float, float]] = []
    all_gpu_raw: List[Tuple[float, float, Any, int, str]] = []

    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        dur = float(ev.get("dur", 0.0) or 0.0)
        if dur <= 0:
            continue
        ts = float(ev.get("ts", 0.0) or 0.0)
        end = ts + dur
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        args = ev.get("args") or {}

        if cat in _GPU_CATS:
            corr = int(args.get("correlation", args.get("External id", -1)) or -1)
            stream = args.get("stream", ev.get("tid", 0))
            if cat == "kernel" and is_comm_kernel_name(name):
                btype = "gpu_communication"
            elif cat in ("gpu_memcpy", "gpu_memset"):
                btype = "gpu_memcpy"
            else:
                btype = "gpu_compute"
            all_gpu_raw.append((ts, end, stream, corr, btype))
            continue

        # Filter host events to the annotation's process/thread and window
        if win_pid is not None and ev.get("pid") != win_pid:
            continue
        if end < win_start or ts > win_end:
            continue

        if cat in _RUNTIME_CATS:
            if win_tid is not None and ev.get("tid") != win_tid:
                continue
            corr = int(args.get("correlation", args.get("External id", -1)) or -1)
            if corr > 0:
                rt_by_corr[corr] = (ts, end, name)
            if _is_launch_runtime_name(name):
                launch_spans_raw.append((max(win_start, ts), min(win_end, end)))
            if name in SYNC_CALL_NAMES:
                if name in _TIMING_GATED_MEMCPY_NAMES and dur < 50.0:
                    continue
                sync_calls.append((max(win_start, ts), min(win_end, end), name))
        elif cat in ("user_annotation", "dataloader_timing") and is_main_dataloader_wait_name(name):
            dl_spans_raw.append((max(win_start, ts), min(win_end, end)))

    # Keep GPU events launched during this window OR executing inside this window
    win_gpu: List[_GpuEv] = []
    for ts, end, stream, corr, btype in all_gpu_raw:
        launched_in_win = corr > 0 and corr in rt_by_corr
        overlaps_win = end > win_start and ts < win_end
        if launched_in_win or overlaps_win:
            win_gpu.append(_GpuEv(idx=0, ts=ts, end=end, dur=end - ts, stream=stream, corr=corr, bound_by=btype))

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
    # State is either ("gpu", gpu_event) or ("cpu", cursor_ts)
    if last_gpu is not None and last_gpu.end >= win_end - 5.0:
        mode = "gpu"
        cur_gpu: Optional[_GpuEv] = last_gpu
        cur_cpu_ts = sink_end
    else:
        mode = "cpu"
        cur_gpu = None
        cur_cpu_ts = sink_end

    visited_gpu: Set[int] = set()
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
                    if rt is not None and launch_ts > prev_gpu_end:
                        dl_cp_us += _classify_cpu_span(
                            max(win_start, prev_gpu_end),
                            min(cur_gpu.ts, launch_end),
                            dl_spans,
                            launch_spans,
                            breakdown,
                            cp_intervals,
                        )
                    else:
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
                s_ts, s_end, _s_name = sync_calls[s_idx]
                if s_end <= win_start:
                    break
                # Check if a GPU kernel finished during [s_ts, s_end + 50us] (the GPU work this sync waited on)
                g_idx = bisect_right(gpu_end_keys, s_end + 50.0) - 1
                waited_gpu: Optional[_GpuEv] = None
                while g_idx >= 0:
                    cand = gpu_by_end[g_idx]
                    if cand.end < s_ts:
                        break
                    if cand.idx not in visited_gpu and cand.end <= cur_cpu_ts + 50.0:
                        waited_gpu = cand
                        break
                    g_idx -= 1

                if waited_gpu is not None:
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
