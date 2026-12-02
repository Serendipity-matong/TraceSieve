"""Self-contained pure-JSON Kineto trace fallback analyzer when TraceLens is unavailable."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from ..core.frames import dedup_frames, is_wrapper_frame, normalize_frame_name
from ..core.intervals import merge_intervals
from ..extractors.common import classify_compute_kernel_path, format_shape, infer_bound_type
from ..schema import IdleGapRecord, KernelMatchStat, OpAggregateRecord

if TYPE_CHECKING:
    from .tracelens_adapter import TraceLensAdapterResult

SYNC_CALL_NAMES = frozenset(
    {
        "cudaDeviceSynchronize",
        "cudaStreamSynchronize",
        "cudaEventSynchronize",
        "hipDeviceSynchronize",
        "hipStreamSynchronize",
        "hipEventSynchronize",
        "cudaFree",
        "hipFree",
        "cudaMemcpyDtoH",
        "cudaMemcpy",
        "hipMemcpyDtoH",
    }
)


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
            if "nccl" in name.lower():
                gpu_comm_intervals.append((ts, ts + dur))
            elif cat in ("gpu_memcpy", "gpu_memset"):
                gpu_mem_intervals.append((ts, ts + dur))
            else:
                gpu_comp_intervals.append((ts, ts + dur))
        elif cat in ("cuda_runtime", "cuda_driver"):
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

        # 2. Idle gap extraction & attribution
        gap_id = 0
        if win_start < all_gpu_intervals[0][0] - 5.0:
            s, e = win_start, all_gpu_intervals[0][0]
            result.idle_gaps.append(
                _classify_fallback_gap(gap_id, s, e, sync_events, cpu_ops, py_funcs)
            )
            gap_id += 1
        for i in range(len(all_gpu_intervals) - 1):
            s = all_gpu_intervals[i][1]
            e = all_gpu_intervals[i + 1][0]
            if e - s >= 5.0:
                result.idle_gaps.append(
                    _classify_fallback_gap(gap_id, s, e, sync_events, cpu_ops, py_funcs)
                )
                gap_id += 1

    # 3. Correlate GPU kernels back to CPU ops & Python call sites
    gpu_by_corr: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ge in all_gpu_events:
        g_args = ge.get("args") or {}
        corr = int(g_args.get("correlation", g_args.get("External id", -1)) or -1)
        if corr > 0:
            gpu_by_corr[corr].append(ge)

    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for op in cpu_ops:
        op_ts = float(op.get("ts", 0.0))
        op_dur = float(op.get("dur", 0.0))
        op_end = op_ts + op_dur
        op_tid = op.get("tid")
        op_name = str(op.get("name", "unknown"))
        args = op.get("args") or {}
        shape_str = format_shape(args.get("Input Dims"))

        call_site = _find_enclosing_py_frame(py_funcs, op_tid, op_ts, op_end)

        matched_gpu: List[Tuple[float, float, int, str]] = []
        ext_id = int(args.get("External id", -1) or -1)
        if ext_id > 0 and ext_id in gpu_by_corr:
            for ge in gpu_by_corr[ext_id]:
                matched_gpu.append((float(ge["ts"]), float(ge["dur"]), ext_id, str(ge.get("name", ""))))
        else:
            for corr, rt in runtime_by_corr.items():
                if rt.get("tid") != op_tid:
                    continue
                rts = float(rt.get("ts", 0.0))
                if op_ts <= rts <= op_end and corr in gpu_by_corr:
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
                "corrs": set(),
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
            if corr > 0:
                g["corrs"].add(corr)
            g["gpu_events"].append((gts, gdur, corr))
            if gname:
                kstat = g["kernel_stats"][gname]
                kstat[0] += 1
                kstat[1] += gdur
                if len(g["sample_kernels"]) < 3:
                    g["sample_kernels"].add(gname[:80])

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
        result.op_correlations[key] = g["corrs"]
        result.op_gpu_events[key] = g["gpu_events"]


def _classify_fallback_gap(
    gap_id: int,
    start: float,
    end: float,
    sync_events: List[Dict[str, Any]],
    cpu_ops: List[Dict[str, Any]],
    py_funcs: List[Dict[str, Any]],
) -> IdleGapRecord:
    dur = end - start
    for se in sync_events:
        sts = float(se.get("ts", 0.0))
        send = sts + float(se.get("dur", 0.0))
        if sts <= end and send >= start - 50.0:
            cs = _find_enclosing_py_frame(py_funcs, se.get("tid"), sts, send)
            return IdleGapRecord(
                gap_id=gap_id,
                start_us=start,
                end_us=end,
                dur_us=dur,
                label="RUNTIME_DOMINATED",
                drain_type="sync_drain",
                sync_call_name=str(se.get("name", "")),
                covering_cpu_op=_find_enclosing_op(cpu_ops, se.get("tid"), sts, send),
                call_stack=cs,
            )

    covering_py = _find_enclosing_py_frame(py_funcs, None, start, end)
    covering_op = _find_enclosing_op(cpu_ops, None, start, end)
    label = "CPU_OP_DOMINATED" if (covering_op or covering_py != "<top-level>") else "LAUNCH_DOMINATED"
    return IdleGapRecord(
        gap_id=gap_id,
        start_us=start,
        end_us=end,
        dur_us=dur,
        label=label,
        drain_type="starved",
        covering_cpu_op=covering_op or (covering_py if covering_py != "<top-level>" else None),
        call_stack=covering_py if covering_py != "<top-level>" else None,
    )


def _find_enclosing_py_frame(
    py_funcs: List[Dict[str, Any]], tid: Any, start: float, end: float
) -> str:
    matches: List[Tuple[float, str]] = []
    fallback: Optional[Tuple[float, str]] = None
    for pf in py_funcs:
        if tid is not None and pf.get("tid") != tid:
            continue
        pts = float(pf.get("ts", 0.0))
        pdur = float(pf.get("dur", 0.0))
        pend = pts + pdur
        if pts <= start + 1.0 and pend >= end - 1.0:
            clean_name = normalize_frame_name(str(pf.get("name", "")))
            if not clean_name or clean_name.startswith("ProfilerStep"):
                continue
            if is_wrapper_frame(clean_name):
                if fallback is None or pdur < fallback[0]:
                    fallback = (pdur, clean_name)
            else:
                matches.append((pdur, clean_name))
    if not matches:
        return fallback[1] if fallback else "<top-level>"
    matches.sort(key=lambda x: x[0])
    picked = dedup_frames([m[1] for m in matches])[:2]
    return " -> ".join(reversed(picked))


def _find_enclosing_op(
    cpu_ops: List[Dict[str, Any]], tid: Any, start: float, end: float
) -> Optional[str]:
    best: Optional[Tuple[float, str]] = None
    for op in cpu_ops:
        if tid is not None and op.get("tid") != tid:
            continue
        ots = float(op.get("ts", 0.0))
        odur = float(op.get("dur", 0.0))
        if ots <= end and (ots + odur) >= start:
            if best is None or odur < best[0]:
                best = (odur, str(op.get("name", "")))
    return best[1] if best else None
