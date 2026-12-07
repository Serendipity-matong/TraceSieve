"""Self-contained pure-JSON Kineto trace fallback analyzer when TraceLens is unavailable."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from ..core.frames import dedup_frames, is_wrapper_frame, normalize_frame_name
from ..core.intervals import merge_intervals
from ..extractors.comm import is_comm_kernel_name
from ..extractors.common import classify_compute_kernel_path, format_shape, infer_bound_type
from ..schema import IdleGapRecord, KernelMatchStat, OpAggregateRecord

if TYPE_CHECKING:
    from .tracelens_adapter import TraceLensAdapterResult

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
    }
)
SYNC_CALL_NAMES = _EXPLICIT_SYNC_NAMES | _TIMING_GATED_MEMCPY_NAMES


def run_pure_json_fallback(events: List[Dict[str, Any]], result: "TraceLensAdapterResult") -> None:
    """Self-contained Kineto JSON analyzer used when TraceLens cannot build a full tree."""
    gpu_comp_intervals: List[Tuple[float, float]] = []
    gpu_comm_intervals: List[Tuple[float, float]] = []
    gpu_mem_intervals: List[Tuple[float, float]] = []
    all_gpu_events: List[Dict[str, Any]] = []
    runtime_by_corr: Dict[int, Dict[str, Any]] = {}
    sync_events: List[Dict[str, Any]] = []
    cpu_ops: List[Dict[str, Any]] = []
    py_funcs: List[Dict[str, Any]] = []

    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        ts = float(ev.get("ts", 0.0))
        dur = float(ev.get("dur", 0.0))
        if dur < 0:
            continue
        args = ev.get("args") or {}
        corr = int(args.get("correlation", args.get("External id", -1)) or -1)

        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            all_gpu_events.append(ev)
            if cat == "kernel" and is_comm_kernel_name(name):
                gpu_comm_intervals.append((ts, ts + dur))
            elif cat in ("gpu_memcpy", "gpu_memset"):
                gpu_mem_intervals.append((ts, ts + dur))
            else:
                gpu_comp_intervals.append((ts, ts + dur))
        elif cat in ("cuda_runtime", "cuda_driver", "hip_runtime"):
            if corr > 0:
                runtime_by_corr[corr] = ev
            if name in SYNC_CALL_NAMES:
                sync_events.append(ev)
        elif cat == "cpu_op":
            cpu_ops.append(ev)
        elif cat in ("python_function", "user_annotation"):
            py_funcs.append(ev)

    # 1. GPU timeline stats via interval merge
    all_gpu_intervals = merge_intervals(gpu_comp_intervals + gpu_comm_intervals + gpu_mem_intervals)
    comp_merged = merge_intervals(gpu_comp_intervals)
    comm_merged = merge_intervals(gpu_comm_intervals)
    mem_merged = merge_intervals(gpu_mem_intervals)

    if all_gpu_intervals:
        result.gpu_busy_intervals = all_gpu_intervals
        win_start = all_gpu_intervals[0][0]
        win_end = all_gpu_intervals[-1][1]
        if result.dataloader_intervals:
            win_start = min(win_start, result.dataloader_intervals[0][0])
            win_end = max(win_end, result.dataloader_intervals[-1][1])
        total_us = max(0.0, win_end - win_start)
        busy_us = sum(e - s for s, e in all_gpu_intervals)
        comp_us = sum(e - s for s, e in comp_merged)
        total_comm_us = sum(e - s for s, e in comm_merged)
        comp_comm_union = sum(e - s for s, e in merge_intervals(comp_merged + comm_merged))
        exposed_comm_us = max(0.0, comp_comm_union - comp_us)

        result.step_summary.total_time_us = total_us
        result.step_summary.compute_us = comp_us
        result.step_summary.exposed_comm_us = exposed_comm_us
        result.step_summary.overlapped_comm_us = max(0.0, total_comm_us - exposed_comm_us)
        result.step_summary.memory_us = sum(e - s for s, e in mem_merged)
        result.step_summary.true_idle_us = max(0.0, total_us - busy_us)

        # 2. Idle gap extraction & attribution via O(E log E) sweep-line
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
            result.idle_gaps.extend(_classify_fallback_gaps_sweep(raw_gaps, sync_events, cpu_ops, py_funcs))

    # 3. Correlate GPU kernels back to CPU ops & Python call sites in O(E log E)
    gpu_by_corr: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ge in all_gpu_events:
        g_args = ge.get("args") or {}
        corr = int(g_args.get("correlation", g_args.get("External id", -1)) or -1)
        if corr > 0:
            gpu_by_corr[corr].append(ge)

    # Index runtime launches with linked GPU kernels by (pid, tid), sorted by ts for bisect
    rt_by_thread: Dict[Tuple[Any, Any], Tuple[List[float], List[int]]] = {}
    rt_raw_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, int]]] = defaultdict(list)
    for corr, rt in runtime_by_corr.items():
        if corr in gpu_by_corr:
            rt_raw_by_thread[(rt.get("pid"), rt.get("tid"))].append((float(rt.get("ts", 0.0)), corr))
    for tkey, items in rt_raw_by_thread.items():
        items.sort(key=lambda x: x[0])
        rt_by_thread[tkey] = ([x[0] for x in items], [x[1] for x in items])

    # Pre-index enclosing Python call sites for all cpu_ops via per-thread sweep-line
    op_call_sites = _resolve_enclosing_py_frames_sweep(cpu_ops, py_funcs)

    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for op_idx, op in enumerate(cpu_ops):
        op_ts = float(op.get("ts", 0.0))
        op_dur = float(op.get("dur", 0.0))
        op_end = op_ts + op_dur
        op_name = str(op.get("name", "unknown"))
        args = op.get("args") or {}
        shape_str = format_shape(args.get("Input Dims"))

        call_site = op_call_sites[op_idx]

        matched_gpu: List[Tuple[float, float, int, str]] = []
        ext_id = int(args.get("External id", -1) or -1)
        if ext_id > 0 and ext_id in gpu_by_corr:
            for ge in gpu_by_corr[ext_id]:
                matched_gpu.append((float(ge["ts"]), float(ge["dur"]), ext_id, str(ge.get("name", ""))))
        else:
            t_entry = rt_by_thread.get((op.get("pid"), op.get("tid")))
            if t_entry is not None:
                rts_keys, rts_corrs = t_entry
                lo = bisect_left(rts_keys, op_ts)
                hi = bisect_right(rts_keys, op_end)
                for idx in range(lo, hi):
                    corr = rts_corrs[idx]
                    for ge in gpu_by_corr[corr]:
                        matched_gpu.append((float(ge["ts"]), float(ge["dur"]), corr, str(ge.get("name", ""))))

        if not matched_gpu:
            continue

        key = (op_name, call_site)
        if key not in grouped:
            grouped[key] = {
                "op_name": op_name,
                "call_site": call_site,
                "call_count": 0,
                "shapes": set(),
                "total_cpu_us": 0.0,
                "total_gpu_us": 0.0,
                "total_kernel_launches": 0,
                "bound_type": infer_bound_type(op_name, ""),
                "sample_kernels": set(),
                "kernel_stats": defaultdict(lambda: [0, 0.0]),
                "gpu_events": [],
            }
        g = grouped[key]
        g["call_count"] += 1
        if shape_str:
            g["shapes"].add(shape_str)
        g["total_cpu_us"] += op_dur
        for gts, gdur, corr, gname in matched_gpu:
            g["total_gpu_us"] += gdur
            g["total_kernel_launches"] += 1
            g["gpu_events"].append((gts, gdur, corr))
            if gname:
                kstat = g["kernel_stats"][gname]
                kstat[0] += 1
                kstat[1] += gdur
                if len(g["sample_kernels"]) < 3:
                    g["sample_kernels"].add(gname[:80])

    finalize_op_aggregates(grouped, result)


def finalize_op_aggregates(
    grouped: Dict[Tuple[str, str], Dict[str, Any]],
    result: "TraceLensAdapterResult",
) -> None:
    """Convert grouped `(op_name, call_site)` accumulator dicts into `OpAggregateRecord` entries."""
    for key, g in grouped.items():
        count = g["call_count"]
        shapes_sorted = sorted(g["shapes"])
        k_breakdown = [
            KernelMatchStat(
                kernel_name=kn,
                count=cnt,
                total_us=tot,
                avg_us=(tot / cnt) if cnt > 0 else 0.0,
                exec_path=classify_compute_kernel_path(kn),
            )
            for kn, (cnt, tot) in sorted(g["kernel_stats"].items(), key=lambda x: -x[1][1])[:12]
        ]
        result.op_aggregates.append(
            OpAggregateRecord(
                op_name=g["op_name"],
                call_site=g["call_site"],
                call_count=count,
                unique_shape_count=len(shapes_sorted),
                sample_shapes=shapes_sorted[:6],
                total_cpu_us=g["total_cpu_us"],
                total_gpu_us=g["total_gpu_us"],
                mean_gpu_us=g["total_gpu_us"] / count if count > 0 else 0.0,
                total_kernel_launches=g["total_kernel_launches"],
                bound_type=g["bound_type"],
                sample_kernels=sorted(g["sample_kernels"]),
                kernel_breakdown=k_breakdown,
            )
        )
        result.op_gpu_events[key] = g["gpu_events"]


def _pick_call_site_from_active(
    active_py: List[Tuple[float, float, float, str, bool]],
    end: float,
) -> str:
    """Choose up to 2 innermost non-wrapper enclosing frames from an active sweep-line stack."""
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


def _prepare_py_frames(
    py_funcs: List[Dict[str, Any]],
) -> List[Tuple[Any, Any, float, float, float, str, bool]]:
    """Normalize Python/annotation frames once so sweep-lines avoid repeated regex work."""
    prepared: List[Tuple[Any, Any, float, float, float, str, bool]] = []
    for pf in py_funcs:
        clean_name = normalize_frame_name(str(pf.get("name", "")))
        if not clean_name or clean_name.startswith("ProfilerStep"):
            continue
        pts = float(pf.get("ts", 0.0))
        pdur = float(pf.get("dur", 0.0))
        prepared.append((pf.get("pid"), pf.get("tid"), pts, pts + pdur, pdur, clean_name, is_wrapper_frame(clean_name)))
    return prepared


def _resolve_enclosing_py_frames_sweep(
    targets: List[Dict[str, Any]],
    py_funcs: List[Dict[str, Any]],
) -> List[str]:
    """Resolve enclosing Python call site for each target event in O((N + P) log(N + P))."""
    results = ["<top-level>"] * len(targets)
    if not targets or not py_funcs:
        return results

    py_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, float, str, bool]]] = defaultdict(list)
    for pid, tid, pts, pend, pdur, clean_name, is_wrap in _prepare_py_frames(py_funcs):
        py_by_thread[(pid, tid)].append((pts, pend, pdur, clean_name, is_wrap))

    targets_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, int]]] = defaultdict(list)
    for idx, ev in enumerate(targets):
        ts = float(ev.get("ts", 0.0))
        dur = float(ev.get("dur", 0.0))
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
                results[orig_idx] = _pick_call_site_from_active(active, end)

    return results


def _resolve_overlapping_cpu_ops_sweep(
    targets: List[Dict[str, Any]],
    cpu_ops: List[Dict[str, Any]],
) -> List[Optional[str]]:
    """Resolve innermost overlapping cpu_op for each target event on the same thread in O((N + C) log(N + C))."""
    results: List[Optional[str]] = [None] * len(targets)
    if not targets or not cpu_ops:
        return results

    ops_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, float, str]]] = defaultdict(list)
    for op in cpu_ops:
        ots = float(op.get("ts", 0.0))
        odur = float(op.get("dur", 0.0))
        ops_by_thread[(op.get("pid"), op.get("tid"))].append((ots, ots + odur, odur, str(op.get("name", ""))))

    targets_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, int]]] = defaultdict(list)
    for idx, ev in enumerate(targets):
        ts = float(ev.get("ts", 0.0))
        dur = float(ev.get("dur", 0.0))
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
                best = min(active, key=lambda x: x[2])
                results[orig_idx] = best[3]

    return results


def _classify_fallback_gaps_sweep(
    raw_gaps: List[Tuple[int, float, float]],
    sync_events: List[Dict[str, Any]],
    cpu_ops: List[Dict[str, Any]],
    py_funcs: List[Dict[str, Any]],
) -> List[IdleGapRecord]:
    """Classify all sorted, non-overlapping GPU idle gaps in O(G + (S + C + P) log(S + C + P))."""
    sync_py = _resolve_enclosing_py_frames_sweep(sync_events, py_funcs)
    sync_op = _resolve_overlapping_cpu_ops_sweep(sync_events, cpu_ops)
    sorted_sync = sorted(
        (
            (
                float(se.get("ts", 0.0)),
                float(se.get("ts", 0.0)) + float(se.get("dur", 0.0)),
                str(se.get("name", "")),
                sync_op[i],
                sync_py[i],
            )
            for i, se in enumerate(sync_events)
        ),
        key=lambda x: x[0],
    )

    sorted_py = sorted(
        (
            (pts, pend, pdur, clean_name, is_wrap)
            for _pid, _tid, pts, pend, pdur, clean_name, is_wrap in _prepare_py_frames(py_funcs)
        ),
        key=lambda x: (x[0], -x[2]),
    )
    sorted_ops = sorted(
        (
            (
                float(op.get("ts", 0.0)),
                float(op.get("ts", 0.0)) + float(op.get("dur", 0.0)),
                float(op.get("dur", 0.0)),
                str(op.get("name", "")),
            )
            for op in cpu_ops
        ),
        key=lambda x: x[0],
    )

    active_sync: List[Tuple[float, float, str, Optional[str], str]] = []
    active_py: List[Tuple[float, float, float, str, bool]] = []
    active_ops: List[Tuple[float, float, float, str]] = []
    si = pi = ci = 0
    ns, np, nc = len(sorted_sync), len(sorted_py), len(sorted_ops)

    records: List[IdleGapRecord] = []
    for gap_id, start, end in raw_gaps:
        dur = end - start

        # Advance & prune sync events overlapping [start - 50us, end]
        while si < ns and sorted_sync[si][0] <= end:
            if sorted_sync[si][1] >= start - 50.0:
                active_sync.append(sorted_sync[si])
            si += 1
        if active_sync:
            active_sync = [se for se in active_sync if se[1] >= start - 50.0]

        # Advance & prune Python frames enclosing [start, end]
        while pi < np and sorted_py[pi][0] <= start + 1.0:
            if sorted_py[pi][1] >= start - 1.0:
                active_py.append(sorted_py[pi])
            pi += 1
        if active_py:
            active_py = [pf for pf in active_py if pf[1] >= start - 1.0]

        # Advance & prune CPU ops overlapping [start, end]
        while ci < nc and sorted_ops[ci][0] <= end:
            if sorted_ops[ci][1] >= start:
                active_ops.append(sorted_ops[ci])
            ci += 1
        if active_ops:
            active_ops = [op for op in active_ops if op[1] >= start]

        matched_sync = None
        for se in active_sync:
            if se[2] in _TIMING_GATED_MEMCPY_NAMES:
                # Async memcpy variants only block host/GPU when pageable D2H/H2D stalls meaningfully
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
                    covering_cpu_op=matched_sync[3],
                    call_stack=matched_sync[4],
                )
            )
            continue

        covering_py = _pick_call_site_from_active(active_py, end) if active_py else "<top-level>"
        covering_op = min(active_ops, key=lambda x: x[2])[3] if active_ops else None
        label = "CPU_OP_DOMINATED" if (covering_op or covering_py != "<top-level>") else "LAUNCH_DOMINATED"
        records.append(
            IdleGapRecord(
                gap_id=gap_id,
                start_us=start,
                end_us=end,
                dur_us=dur,
                label=label,
                drain_type="starved",
                covering_cpu_op=covering_op or (covering_py if covering_py != "<top-level>" else None),
                call_stack=covering_py if covering_py != "<top-level>" else None,
            )
        )

    return records
