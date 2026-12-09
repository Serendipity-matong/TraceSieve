"""Native O(E log E) GPU timeline breakdown and fine-grained idle-gap attribution.

Replaces TraceLens `get_df_gpu_timeline()` + `IdleTimeAnalyser` with a standalone
sweep-line analyzer that computes:
1. Exact GPU interval breakdown (`compute`, `exposed_comm`, `overlapped_comm`,
   `memory`, `true_idle`) for both CUDA and ROCm/HIP traces.
2. Fine-grained idle-gap attribution distinguishing:
   - `UNEXPLAINED_GPU_WAIT` (queued GPU stream waits with high `submit_latency_us`
     and `cudaStreamWaitEvent`/`hipStreamWaitEvent`),
   - `sync_drain` (explicit syncs, allocator frees, and timing-gated blocking memcpys),
   - `CPU_OP_DOMINATED` / `RUNTIME_DOMINATED` / `LAUNCH_DOMINATED` host starvation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..core.frames import dedup_frames, is_wrapper_frame, normalize_frame_name
from ..core.intervals import merge_intervals
from ..extractors.comm import is_comm_kernel_name
from ..schema import IdleGapRecord, StepSummary

_RUNTIME_CATS = frozenset({"cuda_runtime", "cuda_driver", "hip_runtime"})
_GPU_CATS = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})

_EXPLICIT_SYNC_NAMES = frozenset(
    {
        "cudaDeviceSynchronize",
        "cudaStreamSynchronize",
        "cudaEventSynchronize",
        "hipDeviceSynchronize",
        "hipStreamSynchronize",
        "hipEventSynchronize",
        "cudaFree",
        "hipFree",
        "cudaFreeHost",
        "hipFreeHost",
        "hipHostFree",
        "cudaMemcpyDtoH",
        "cudaMemcpy",
        "hipMemcpyDtoH",
        "hipMemcpy",
    }
)
_TIMING_GATED_MEMCPY_NAMES = frozenset(
    {
        "cudaMemcpyAsync",
        "hipMemcpyAsync",
        "hipMemcpyWithStream",
        "cudaMemcpyWithStream",
        "cudaMemcpy2DAsync",
        "hipMemcpy2DAsync",
    }
)
SYNC_CALL_NAMES = _EXPLICIT_SYNC_NAMES | _TIMING_GATED_MEMCPY_NAMES

_STREAM_WAIT_NAMES = frozenset(
    {
        "cudaStreamWaitEvent",
        "hipStreamWaitEvent",
        "cuStreamWaitEvent",
    }
)
_LAUNCH_API_TOKENS = ("launchkernel", "graphlaunch", "launchcooperativekernel")


@dataclass
class TimelineResult:
    """Output of the native GPU timeline and idle-gap analyzer for a single rank."""

    step_summary: StepSummary = field(default_factory=StepSummary)
    gpu_busy_intervals: List[Tuple[float, float]] = field(default_factory=list)
    idle_gaps: List[IdleGapRecord] = field(default_factory=list)


def _is_launch_api(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _LAUNCH_API_TOKENS)


def _prepare_py_frames(
    py_funcs: List[Dict[str, Any]],
) -> List[Tuple[Any, Any, float, float, float, str, bool]]:
    prepared: List[Tuple[Any, Any, float, float, float, str, bool]] = []
    for pf in py_funcs:
        clean_name = normalize_frame_name(str(pf.get("name", "")))
        if not clean_name or clean_name.startswith("ProfilerStep"):
            continue
        pts = float(pf.get("ts", 0.0) or 0.0)
        pdur = float(pf.get("dur", 0.0) or 0.0)
        prepared.append((pf.get("pid"), pf.get("tid"), pts, pts + pdur, pdur, clean_name, is_wrapper_frame(clean_name)))
    return prepared


def _pick_call_site(
    active_py: List[Tuple[float, float, float, str, bool]],
    end: float,
) -> str:
    matches: List[Tuple[float, str]] = []
    fallback: Optional[Tuple[float, str]] = None
    for _pts, pend, pdur, clean_name, is_wrap in active_py:
        if pend < end - 1.0:
            continue
        if is_wrap:
            if fallback is None or pdur < fallback[0]:
                fallback = (pdur, clean_name)
        else:
            matches.append((pdur, clean_name))
    if not matches:
        return fallback[1] if fallback else "<top-level>"
    matches.sort(key=lambda x: x[0])
    picked = dedup_frames([m[1] for m in matches])[:2]
    return " -> ".join(reversed(picked))


def _resolve_enclosing_py_sweep(
    targets: List[Dict[str, Any]],
    prepared_py: List[Tuple[Any, Any, float, float, float, str, bool]],
) -> List[str]:
    results = ["<top-level>"] * len(targets)
    if not targets or not prepared_py:
        return results

    py_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, float, str, bool]]] = defaultdict(list)
    for pid, tid, pts, pend, pdur, clean_name, is_wrap in prepared_py:
        py_by_thread[(pid, tid)].append((pts, pend, pdur, clean_name, is_wrap))

    targets_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, int]]] = defaultdict(list)
    for idx, ev in enumerate(targets):
        ts = float(ev.get("ts", 0.0) or 0.0)
        dur = float(ev.get("dur", 0.0) or 0.0)
        targets_by_thread[(ev.get("pid"), ev.get("tid"))].append((ts, ts + dur, idx))

    for tkey, t_list in targets_by_thread.items():
        p_list = py_by_thread.get(tkey)
        if not p_list:
            continue
        p_list.sort(key=lambda x: (x[0], -x[2]))
        t_list.sort(key=lambda x: x[0])

        active: List[Tuple[float, float, float, str, bool]] = []
        pi = 0
        np = len(p_list)
        for ts, end, orig_idx in t_list:
            while pi < np and p_list[pi][0] <= ts + 1.0:
                if p_list[pi][1] >= ts - 1.0:
                    active.append(p_list[pi])
                pi += 1
            if active:
                active = [pf for pf in active if pf[1] >= ts - 1.0]
            if active:
                results[orig_idx] = _pick_call_site(active, end)
    return results


def _resolve_overlapping_ops_sweep(
    targets: List[Dict[str, Any]],
    cpu_ops: List[Dict[str, Any]],
) -> List[Optional[str]]:
    results: List[Optional[str]] = [None] * len(targets)
    if not targets or not cpu_ops:
        return results

    ops_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, float, str]]] = defaultdict(list)
    for op in cpu_ops:
        ots = float(op.get("ts", 0.0) or 0.0)
        odur = float(op.get("dur", 0.0) or 0.0)
        ops_by_thread[(op.get("pid"), op.get("tid"))].append((ots, ots + odur, odur, str(op.get("name", ""))))

    targets_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, int]]] = defaultdict(list)
    for idx, ev in enumerate(targets):
        ts = float(ev.get("ts", 0.0) or 0.0)
        dur = float(ev.get("dur", 0.0) or 0.0)
        targets_by_thread[(ev.get("pid"), ev.get("tid"))].append((ts, ts + dur, idx))

    for tkey, t_list in targets_by_thread.items():
        c_list = ops_by_thread.get(tkey)
        if not c_list:
            continue
        c_list.sort(key=lambda x: x[0])
        t_list.sort(key=lambda x: x[0])

        active: List[Tuple[float, float, float, str]] = []
        ci = 0
        nc = len(c_list)
        for ts, end, orig_idx in t_list:
            while ci < nc and c_list[ci][0] <= end:
                if c_list[ci][1] >= ts:
                    active.append(c_list[ci])
                ci += 1
            if active:
                active = [op for op in active if op[1] >= ts]
            if active:
                results[orig_idx] = min(active, key=lambda x: x[2])[3]
    return results


def analyze_timeline(
    events: List[Dict[str, Any]],
    dataloader_intervals: Optional[List[Tuple[float, float]]] = None,
    rank: int = 0,
) -> TimelineResult:
    """Compute GPU timeline summary and fine-grained idle gap attribution in O(E log E)."""
    res = TimelineResult(step_summary=StepSummary(rank=rank))

    gpu_comp_intervals: List[Tuple[float, float]] = []
    gpu_comm_intervals: List[Tuple[float, float]] = []
    gpu_mem_intervals: List[Tuple[float, float]] = []
    # GPU events for gap->next_kernel correlation lookup: (ts, end, corr)
    gpu_start_corrs: List[Tuple[float, int]] = []

    # Runtime launch map: corr -> (ts, end, name)
    runtime_by_corr: Dict[int, Tuple[float, float, str]] = {}
    sync_events: List[Dict[str, Any]] = []
    wait_rt_events: List[Tuple[float, float, str]] = []
    other_rt_events: List[Tuple[float, float, str]] = []
    cpu_ops: List[Dict[str, Any]] = []
    py_funcs: List[Dict[str, Any]] = []

    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        dur = float(ev.get("dur", 0.0) or 0.0)
        if dur < 0:
            continue
        ts = float(ev.get("ts", 0.0) or 0.0)
        end = ts + dur
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        args = ev.get("args") or {}

        if cat in _GPU_CATS:
            if dur <= 0:
                continue
            corr = int(args.get("correlation", args.get("External id", -1)) or -1)
            if corr > 0:
                gpu_start_corrs.append((ts, corr))
            if cat == "kernel" and is_comm_kernel_name(name):
                gpu_comm_intervals.append((ts, end))
            elif cat in ("gpu_memcpy", "gpu_memset"):
                gpu_mem_intervals.append((ts, end))
            else:
                gpu_comp_intervals.append((ts, end))
        elif cat in _RUNTIME_CATS:
            corr = int(args.get("correlation", args.get("External id", -1)) or -1)
            if corr > 0:
                runtime_by_corr[corr] = (ts, end, name)
            if name in SYNC_CALL_NAMES:
                sync_events.append(ev)
            elif name in _STREAM_WAIT_NAMES:
                wait_rt_events.append((ts, end, name))
            elif dur > 0 and not _is_launch_api(name):
                other_rt_events.append((ts, end, name))
        elif cat == "cpu_op":
            cpu_ops.append(ev)
        elif cat in ("python_function", "user_annotation"):
            py_funcs.append(ev)

    all_gpu_intervals = merge_intervals(gpu_comp_intervals + gpu_comm_intervals + gpu_mem_intervals)
    if not all_gpu_intervals:
        return res

    comp_merged = merge_intervals(gpu_comp_intervals)
    comm_merged = merge_intervals(gpu_comm_intervals)

    res.gpu_busy_intervals = all_gpu_intervals
    win_start = all_gpu_intervals[0][0]
    win_end = all_gpu_intervals[-1][1]
    if dataloader_intervals:
        win_start = min(win_start, dataloader_intervals[0][0])
        win_end = max(win_end, dataloader_intervals[-1][1])

    total_us = max(0.0, win_end - win_start)
    busy_us = sum(e - s for s, e in all_gpu_intervals)
    comp_us = sum(e - s for s, e in comp_merged)
    total_comm_us = sum(e - s for s, e in comm_merged)
    comp_comm_union = sum(e - s for s, e in merge_intervals(comp_merged + comm_merged))
    exposed_comm_us = max(0.0, comp_comm_union - comp_us)
    exposed_mem_us = max(0.0, busy_us - comp_comm_union)

    res.step_summary.total_time_us = total_us
    res.step_summary.compute_us = comp_us
    res.step_summary.exposed_comm_us = exposed_comm_us
    res.step_summary.overlapped_comm_us = max(0.0, total_comm_us - exposed_comm_us)
    res.step_summary.memory_us = exposed_mem_us
    res.step_summary.true_idle_us = max(0.0, total_us - busy_us)

    # Extract raw idle gaps (leading, inter-busy, trailing)
    raw_gaps: List[Tuple[int, float, float]] = []
    gap_id = 0
    if win_start < all_gpu_intervals[0][0] - 5.0:
        raw_gaps.append((gap_id, win_start, all_gpu_intervals[0][0]))
        gap_id += 1
    for i in range(len(all_gpu_intervals) - 1):
        s = all_gpu_intervals[i][1]
        e = all_gpu_intervals[i + 1][0]
        if e - s >= 5.0:
            raw_gaps.append((gap_id, s, e))
            gap_id += 1
    if win_end > all_gpu_intervals[-1][1] + 5.0:
        raw_gaps.append((gap_id, all_gpu_intervals[-1][1], win_end))
        gap_id += 1

    if raw_gaps:
        res.idle_gaps = _classify_gaps_sweep(
            raw_gaps,
            gpu_start_corrs,
            runtime_by_corr,
            sync_events,
            wait_rt_events,
            other_rt_events,
            cpu_ops,
            py_funcs,
        )
    return res


def _classify_gaps_sweep(
    raw_gaps: List[Tuple[int, float, float]],
    gpu_start_corrs: List[Tuple[float, int]],
    runtime_by_corr: Dict[int, Tuple[float, float, str]],
    sync_events: List[Dict[str, Any]],
    wait_rt_events: List[Tuple[float, float, str]],
    other_rt_events: List[Tuple[float, float, str]],
    cpu_ops: List[Dict[str, Any]],
    py_funcs: List[Dict[str, Any]],
) -> List[IdleGapRecord]:
    """Classify all sorted, non-overlapping GPU idle gaps in O(G + E log E)."""
    prepared_py = _prepare_py_frames(py_funcs)
    sync_py = _resolve_enclosing_py_sweep(sync_events, prepared_py)
    sync_op = _resolve_overlapping_ops_sweep(sync_events, cpu_ops)

    sorted_sync = sorted(
        (
            (
                float(se.get("ts", 0.0) or 0.0),
                float(se.get("ts", 0.0) or 0.0) + float(se.get("dur", 0.0) or 0.0),
                str(se.get("name", "")),
                sync_op[i],
                sync_py[i],
            )
            for i, se in enumerate(sync_events)
        ),
        key=lambda x: x[0],
    )
    sorted_py = sorted(
        ((pts, pend, pdur, clean_name, is_wrap) for _pid, _tid, pts, pend, pdur, clean_name, is_wrap in prepared_py),
        key=lambda x: (x[0], -x[2]),
    )
    sorted_ops = sorted(
        (
            (
                float(op.get("ts", 0.0) or 0.0),
                float(op.get("ts", 0.0) or 0.0) + float(op.get("dur", 0.0) or 0.0),
                float(op.get("dur", 0.0) or 0.0),
                str(op.get("name", "")),
            )
            for op in cpu_ops
        ),
        key=lambda x: x[0],
    )
    sorted_gpu_starts = sorted(gpu_start_corrs, key=lambda x: x[0])
    sorted_wait_rt = sorted(wait_rt_events, key=lambda x: x[0])
    sorted_other_rt = sorted(other_rt_events, key=lambda x: x[0])

    active_sync: List[Tuple[float, float, str, Optional[str], str]] = []
    active_py: List[Tuple[float, float, float, str, bool]] = []
    active_ops: List[Tuple[float, float, float, str]] = []
    active_wait_rt: List[Tuple[float, float, str]] = []
    active_other_rt: List[Tuple[float, float, str]] = []
    si = pi = ci = gi = wi = ri = 0
    ns, np, nc = len(sorted_sync), len(sorted_py), len(sorted_ops)
    ng, nw, nr = len(sorted_gpu_starts), len(sorted_wait_rt), len(sorted_other_rt)

    records: List[IdleGapRecord] = []
    for gap_id, start, end in raw_gaps:
        dur = end - start

        # Locate the launch of the first GPU event starting at `end`
        while gi < ng and sorted_gpu_starts[gi][0] < end - 1.0:
            gi += 1
        next_launch: Optional[Tuple[float, float, str]] = None
        if gi < ng and sorted_gpu_starts[gi][0] <= end + 2.0:
            next_launch = runtime_by_corr.get(sorted_gpu_starts[gi][1])

        while si < ns and sorted_sync[si][0] <= end:
            if sorted_sync[si][1] >= start - 50.0:
                active_sync.append(sorted_sync[si])
            si += 1
        if active_sync:
            active_sync = [se for se in active_sync if se[1] >= start - 50.0]

        while pi < np and sorted_py[pi][0] <= start + 1.0:
            if sorted_py[pi][1] >= start - 1.0:
                active_py.append(sorted_py[pi])
            pi += 1
        if active_py:
            active_py = [pf for pf in active_py if pf[1] >= start - 1.0]

        while ci < nc and sorted_ops[ci][0] <= end:
            if sorted_ops[ci][1] >= start:
                active_ops.append(sorted_ops[ci])
            ci += 1
        if active_ops:
            active_ops = [op for op in active_ops if op[1] >= start]

        while wi < nw and sorted_wait_rt[wi][0] <= end:
            if sorted_wait_rt[wi][1] >= start - 200.0:
                active_wait_rt.append(sorted_wait_rt[wi])
            wi += 1
        if active_wait_rt:
            active_wait_rt = [w for w in active_wait_rt if w[1] >= start - 200.0]

        while ri < nr and sorted_other_rt[ri][0] <= end:
            if sorted_other_rt[ri][1] >= start:
                active_other_rt.append(sorted_other_rt[ri])
            ri += 1
        if active_other_rt:
            active_other_rt = [r for r in active_other_rt if r[1] >= start]

        covering_py = _pick_call_site(active_py, end) if active_py else "<top-level>"
        covering_op = min(active_ops, key=lambda x: x[2])[3] if active_ops else None

        # Case A: Queued GPU stream wait — host already enqueued the next kernel,
        # so the GPU stalled on an upstream stream/event dependency (`submit_latency` dominates).
        submit_latency_us = 0.0
        if next_launch is not None:
            l_ts, l_end, _l_name = next_launch
            submit_latency_us = max(0.0, end - l_end)
            if dur >= 50.0 and submit_latency_us >= 0.50 * dur:
                # Check for a stream-wait runtime event preceding the launch
                wait_rt_name: Optional[str] = None
                for wts, _wend, wname in active_wait_rt:
                    if wts <= l_ts + 50.0:
                        wait_rt_name = wname
                        break
                sub_lbl = "queued" if l_ts <= start else "unqueued"
                records.append(
                    IdleGapRecord(
                        gap_id=gap_id,
                        start_us=start,
                        end_us=end,
                        dur_us=dur,
                        label="UNEXPLAINED_GPU_WAIT",
                        sub_label=sub_lbl,
                        drain_type="starved",
                        top_runtime=wait_rt_name,
                        submit_latency_us=submit_latency_us,
                        covering_cpu_op=covering_op or (covering_py if covering_py != "<top-level>" else None),
                        call_stack=covering_py if covering_py != "<top-level>" else None,
                    )
                )
                continue

        # Case B: Explicit sync drain or timing-gated blocking memcpy
        matched_sync = None
        for se in active_sync:
            if se[2] in _TIMING_GATED_MEMCPY_NAMES:
                se_dur = se[1] - se[0]
                ov = max(0.0, min(se[1], end) - max(se[0], start))
                if se_dur < 50.0 or ov < 0.30 * dur:
                    continue
            matched_sync = se
            break

        if matched_sync is not None:
            records.append(
                IdleGapRecord(
                    gap_id=gap_id,
                    start_us=start,
                    end_us=end,
                    dur_us=dur,
                    label="RUNTIME_DOMINATED",
                    drain_type="sync_drain",
                    sync_call_name=matched_sync[2],
                    top_runtime=matched_sync[2],
                    submit_latency_us=submit_latency_us,
                    covering_cpu_op=matched_sync[3],
                    call_stack=matched_sync[4],
                )
            )
            continue

        # Case C: Non-sync host starvation (runtime overhead vs CPU op vs kernel launch)
        top_other_rt: Optional[str] = None
        other_rt_ov = 0.0
        for rts, rend, rname in active_other_rt:
            ov = max(0.0, min(rend, end) - max(rts, start))
            if ov > other_rt_ov:
                other_rt_ov = ov
                top_other_rt = rname

        if top_other_rt and other_rt_ov >= 0.50 * dur:
            label = "RUNTIME_DOMINATED"
        elif covering_op or covering_py != "<top-level>":
            label = "CPU_OP_DOMINATED"
        else:
            label = "LAUNCH_DOMINATED"

        records.append(
            IdleGapRecord(
                gap_id=gap_id,
                start_us=start,
                end_us=end,
                dur_us=dur,
                label=label,
                drain_type="starved",
                top_runtime=top_other_rt,
                submit_latency_us=submit_latency_us,
                covering_cpu_op=covering_op or (covering_py if covering_py != "<top-level>" else None),
                call_stack=covering_py if covering_py != "<top-level>" else None,
            )
        )

    return records
