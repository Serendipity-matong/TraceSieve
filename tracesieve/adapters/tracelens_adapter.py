"""TraceLens adapter for Trace2Tree, Roofline/op aggregation, IdleTimeAnalyser, and NCCL skew."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from ..loader import ensure_sibling_engines_on_path, load_raw_trace
from ..schema import (
    IdleGapRecord,
    OpAggregateRecord,
    StepSummary,
    TraceCapabilities,
)


@dataclass
class TraceLensAdapterResult:
    step_summary: StepSummary = field(default_factory=StepSummary)
    idle_gaps: List[IdleGapRecord] = field(default_factory=list)
    op_aggregates: List[OpAggregateRecord] = field(default_factory=list)
    # Mapping from (op_name, call_site) -> set of GPU kernel correlation IDs
    op_correlations: Dict[Tuple[str, str], Set[int]] = field(default_factory=dict)
    # Mapping from (op_name, call_site) -> list of (ts, dur, corr) for GPU kernels
    op_gpu_events: Dict[Tuple[str, str], List[Tuple[float, float, int]]] = field(default_factory=dict)
    dataloader_wait_us: float = 0.0
    dataloader_call_count: int = 0
    dataloader_intervals: List[Tuple[float, float]] = field(default_factory=list)
    max_comm_skew_us: float = 0.0
    worst_collective_name: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


_DATALOADER_MARKERS = (
    "DataLoader",
    "_MultiProcessingDataLoaderIter",
    "_SingleProcessDataLoaderIter",
    "dataloader",
)

_SYNC_CALL_NAMES = {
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


def run_tracelens_analysis(
    rank_files: Dict[int, str],
    primary_rank: int,
    capabilities: TraceCapabilities,
    raw_trace: Optional[Dict[str, Any]] = None,
) -> TraceLensAdapterResult:
    """Run TraceLens micro-level analysis on the primary rank trace (plus NCCL if multi-rank).

    Falls back to a lightweight pure-JSON parser if TraceLens cannot parse a minimal trace.
    """
    result = TraceLensAdapterResult()
    result.step_summary.rank = primary_rank
    trace_path = rank_files[primary_rank]

    _, tl_ok = ensure_sibling_engines_on_path()
    data = raw_trace if raw_trace is not None else load_raw_trace(trace_path)
    events = data.get("traceEvents", [])

    # Always scan raw events for DataLoader wait intervals & Python stacks fallback
    _extract_dataloader_events(events, result)

    if tl_ok:
        try:
            _run_with_tracelens(trace_path, rank_files, primary_rank, capabilities, result)
            if result.op_aggregates or result.idle_gaps or result.step_summary.total_time_us > 0:
                return result
        except Exception as exc:
            result.warnings.append(f"TraceLens engine fallback triggered: {exc}")

    # Pure-JSON fallback (handles minimal or synthetic traces seamlessly)
    _run_pure_json_fallback(events, result)
    return result


def _run_with_tracelens(
    trace_path: str,
    rank_files: Dict[int, str],
    primary_rank: int,
    capabilities: TraceCapabilities,
    result: TraceLensAdapterResult,
) -> None:
    from TraceLens import TreePerfAnalyzer
    from TraceLens.IdleTimeAnalyser import IdleTimeAnalyser

    perf = TreePerfAnalyzer.from_file(
        profile_filepath=trace_path,
        add_python_func=capabilities.has_python_stacks,
    )

    # 1. GPU Timeline breakdown
    try:
        df_tl = perf.get_df_gpu_timeline()
        if df_tl is not None and not df_tl.empty:
            tl_map = {str(r["type"]): float(r["time ms"]) * 1000.0 for r in df_tl.to_dict(orient="records")}
            result.step_summary.total_time_us = tl_map.get("total_time", 0.0)
            result.step_summary.compute_us = tl_map.get("computation_time", 0.0)
            result.step_summary.exposed_comm_us = tl_map.get("exposed_comm_time", 0.0)
            total_comm = tl_map.get("total_comm_time", 0.0)
            result.step_summary.overlapped_comm_us = max(0.0, total_comm - result.step_summary.exposed_comm_us)
            result.step_summary.memory_us = tl_map.get("exposed_memcpy_time", 0.0)
            result.step_summary.true_idle_us = tl_map.get("idle_time", 0.0)
    except Exception as exc:
        result.warnings.append(f"TraceLens GPU timeline skipped: {exc}")

    # 2. IdleTimeAnalyser fine-grained gaps
    try:
        idle_analyser = IdleTimeAnalyser(perf.tree, include_call_stack=capabilities.has_python_stacks)
        gaps = idle_analyser.classify()
        for g in gaps:
            dur = float(g.get("duration", 0.0))
            if dur <= 0:
                continue
            label = str(g.get("label") or "UNATTRIBUTED")
            if g.get("label_noise"):
                continue
            call_stack = (
                g.get("sync_call_stack_full")
                or g.get("covering_call_stack_full")
                or g.get("sync_entry_point")
                or g.get("launch_parent_op")
            )
            covering_op = g.get("covering_op") or g.get("top_op") or g.get("launch_parent_op")
            sync_name = g.get("sync_event_name")
            if not sync_name:
                top_rt = g.get("top_runtime")
                if top_rt and str(top_rt) in _SYNC_CALL_NAMES:
                    sync_name = str(top_rt)
            result.idle_gaps.append(
                IdleGapRecord(
                    gap_id=g.get("idle_id"),
                    start_us=float(g.get("start", 0.0)),
                    end_us=float(g.get("end", 0.0)),
                    dur_us=dur,
                    label=label,
                    drain_type=str(g.get("drain_type") or "unknown"),
                    sync_call_name=sync_name,
                    covering_cpu_op=str(covering_op) if covering_op else None,
                    call_stack=_shorten_call_stack(call_stack) if call_stack else None,
                )
            )
    except Exception as exc:
        result.warnings.append(f"TraceLens IdleTimeAnalyser skipped: {exc}")

    # 3. Op + Call-Site + Dynamic-Shape Aggregation via Trace2Tree
    try:
        _extract_op_aggregates_from_tree(perf, result)
    except Exception as exc:
        result.warnings.append(f"TraceLens op aggregation skipped: {exc}")

    # 4. Multi-rank NCCL Skew analysis (if multiple ranks and NCCL present)
    if len(rank_files) > 1 and capabilities.has_nccl_events:
        try:
            from TraceLens.NcclAnalyser import NcclAnalyser

            ordered_paths = [rank_files[r] for r in sorted(rank_files.keys())]
            nccl = NcclAnalyser(ordered_paths, world_size=len(ordered_paths))
            df_nccl = nccl.build_df_summary_nccl_implicit_sync_cat()
            if df_nccl is not None and not df_nccl.empty:
                for col in ("skew in start time_sum", "skew_in_start_time_sum", "comm_latency_mean"):
                    if col in df_nccl.columns:
                        top_row = df_nccl.sort_values(col, ascending=False).iloc[0]
                        result.max_comm_skew_us = float(top_row[col])
                        if "Collective name" in df_nccl.columns:
                            result.worst_collective_name = str(top_row["Collective name"])
                        break
        except Exception as exc:
            result.warnings.append(f"TraceLens NcclAnalyser skipped: {exc}")


def _extract_op_aggregates_from_tree(perf, result: TraceLensAdapterResult) -> None:
    df_kl = perf.get_df_kernel_launchers()
    if df_kl is None or df_kl.empty:
        return

    tree = perf.tree
    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for row in df_kl.to_dict(orient="records"):
        uid = row.get("UID")
        op_name = str(row.get("name", "unknown"))
        op_cat = str(row.get("op category", "")).lower()
        gpu_us = float(row.get("total_direct_kernel_time", 0.0) or 0.0)
        k_count = int(row.get("direct_kernel_count", 0) or 0)
        dims = row.get("Input Dims")
        shape_str = _format_shape(dims)

        evt = tree.events_by_uid.get(uid, {})
        cpu_us = float(evt.get("dur", 0.0) or 0.0)
        call_site = _extract_call_site_from_tree(tree, evt)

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
                "bound_type": _infer_bound_type(op_name, op_cat),
                "sample_kernels": set(),
                "corrs": set(),
                "gpu_events": [],
            }

        g = grouped[key]
        g["call_count"] += 1
        if shape_str:
            g["shapes"].add(shape_str)
        g["total_cpu_us"] += cpu_us
        g["total_gpu_us"] += gpu_us
        g["total_kernel_launches"] += k_count

        # Collect child GPU kernel correlation IDs & names for Critical Path alignment
        for gpu_uid in evt.get("gpu_events", []) or []:
            ge = tree.events_by_uid.get(gpu_uid)
            if not ge:
                continue
            g_args = ge.get("args") or {}
            corr = int(g_args.get("correlation", g_args.get("External id", -1)) or -1)
            if corr > 0:
                g["corrs"].add(corr)
            g["gpu_events"].append(
                (float(ge.get("ts", 0.0)), float(ge.get("dur", 0.0)), corr)
            )
            if len(g["sample_kernels"]) < 3:
                g["sample_kernels"].add(str(ge.get("name", ""))[:80])

    for key, g in grouped.items():
        count = g["call_count"]
        mean_gpu = g["total_gpu_us"] / count if count > 0 else 0.0
        shapes_sorted = sorted(g["shapes"])
        result.op_aggregates.append(
            OpAggregateRecord(
                op_name=g["op_name"],
                call_site=g["call_site"],
                call_count=count,
                unique_shape_count=len(shapes_sorted),
                sample_shapes=shapes_sorted[:6],
                total_cpu_us=g["total_cpu_us"],
                total_gpu_us=g["total_gpu_us"],
                mean_gpu_us=mean_gpu,
                total_kernel_launches=g["total_kernel_launches"],
                bound_type=g["bound_type"],
                sample_kernels=sorted(g["sample_kernels"]),
            )
        )
        result.op_correlations[key] = g["corrs"]
        result.op_gpu_events[key] = g["gpu_events"]


_ADDRESS_RE = re.compile(r"\s+at\s+0x[0-9a-fA-F]+|0x[0-9a-fA-F]{6,}")
_NN_MODULE_IDX_RE = re.compile(r"^(nn\.Module:\s*.+?)_\d+$")
_SKIP_FRAME_PREFIXES = (
    "<built-in ",
    "<method ",
    "torch/",
    "typing.py",
    "functools.py",
    "contextlib.py",
    "ProfilerStep",
)


def _normalize_frame_name(name: str) -> str:
    """Strip object memory addresses (`at 0x...`) and per-instance `nn.Module` indices (`_0`, `_1`)."""
    cleaned = _ADDRESS_RE.sub("", name).strip()
    cleaned = re.sub(r"\s+>", ">", cleaned)
    cleaned = _NN_MODULE_IDX_RE.sub(r"\1", cleaned)
    return cleaned


def _is_wrapper_frame(name: str) -> bool:
    return any(name.startswith(prefix) for prefix in _SKIP_FRAME_PREFIXES)


def _dedup_frames(frames: List[str]) -> List[str]:
    out: List[str] = []
    for f in frames:
        if f and (not out or out[-1] != f):
            out.append(f)
    return out


def _extract_call_site_from_tree(tree, evt: Dict[str, Any]) -> str:
    """Walk parent pointers in Trace2Tree to find the innermost user `.py` frame (plus its `nn.Module`).

    Skips `<built-in method ...>` and `torch/` wrappers, strips memory addresses (`at 0x...`),
    and normalizes per-layer `nn.Module: Foo_0` suffixes so identical layers and loops aggregate.
    """
    innermost_py: Optional[str] = None
    enclosing_module: Optional[str] = None
    fallback_frame: Optional[str] = None
    cur = evt
    visited: Set[int] = set()
    for _ in range(40):
        parent_uid = cur.get("parent")
        if parent_uid is None or parent_uid in visited:
            break
        visited.add(parent_uid)
        parent = tree.events_by_uid.get(parent_uid)
        if not parent:
            break
        cat = str(parent.get("cat", "")).lower()
        raw_name = str(parent.get("name", ""))
        if cat == "python_function" or raw_name.startswith("nn.Module:") or "loss" in raw_name.lower():
            clean_name = _normalize_frame_name(raw_name)
            if not clean_name:
                cur = parent
                continue
            if _is_wrapper_frame(clean_name):
                if fallback_frame is None and not clean_name.startswith("ProfilerStep"):
                    fallback_frame = clean_name
            elif clean_name.startswith("nn.Module:"):
                if enclosing_module is None:
                    enclosing_module = clean_name
                    if innermost_py is not None:
                        break
            else:
                if innermost_py is None:
                    innermost_py = clean_name
        cur = parent

    if enclosing_module and innermost_py:
        return f"{enclosing_module} -> {innermost_py}"
    if innermost_py:
        return innermost_py
    if enclosing_module:
        return enclosing_module
    if fallback_frame:
        return fallback_frame
    return "<top-level>"


def _extract_dataloader_events(events: List[Dict[str, Any]], result: TraceLensAdapterResult) -> None:
    intervals: List[Tuple[float, float]] = []
    count = 0
    for ev in events:
        if not isinstance(ev, dict):
            continue
        cat = str(ev.get("cat", "")).lower()
        if cat not in ("user_annotation", "cpu_op", "python_function"):
            continue
        name = str(ev.get("name", ""))
        if any(m in name for m in _DATALOADER_MARKERS):
            ts = float(ev.get("ts", 0.0))
            dur = float(ev.get("dur", 0.0))
            if dur > 0:
                intervals.append((ts, ts + dur))
                count += 1
    merged = _merge_intervals(intervals)
    result.dataloader_intervals = merged
    result.dataloader_wait_us = sum(e - s for s, e in merged)
    result.dataloader_call_count = count


def _run_pure_json_fallback(events: List[Dict[str, Any]], result: TraceLensAdapterResult) -> None:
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
            if name in _SYNC_CALL_NAMES:
                sync_events.append(ev)
        elif cat == "cpu_op":
            cpu_ops.append(ev)
        elif cat in ("python_function", "user_annotation"):
            py_funcs.append(ev)

    # 1. GPU timeline stats via interval merge
    all_gpu_intervals = _merge_intervals(gpu_comp_intervals + gpu_comm_intervals + gpu_mem_intervals)
    comp_merged = _merge_intervals(gpu_comp_intervals)
    comm_merged = _merge_intervals(gpu_comm_intervals)
    mem_merged = _merge_intervals(gpu_mem_intervals)

    if all_gpu_intervals:
        win_start = all_gpu_intervals[0][0]
        win_end = all_gpu_intervals[-1][1]
        # Expand window if DataLoader ran right before first kernel
        if result.dataloader_intervals:
            win_start = min(win_start, result.dataloader_intervals[0][0])
            win_end = max(win_end, result.dataloader_intervals[-1][1])
        total_us = max(0.0, win_end - win_start)
        busy_us = sum(e - s for s, e in all_gpu_intervals)
        comp_us = sum(e - s for s, e in comp_merged)
        total_comm_us = sum(e - s for s, e in comm_merged)
        comp_comm_union = sum(e - s for s, e in _merge_intervals(comp_merged + comm_merged))
        exposed_comm_us = max(0.0, comp_comm_union - comp_us)

        result.step_summary.total_time_us = total_us
        result.step_summary.compute_us = comp_us
        result.step_summary.exposed_comm_us = exposed_comm_us
        result.step_summary.overlapped_comm_us = max(0.0, total_comm_us - exposed_comm_us)
        result.step_summary.memory_us = sum(e - s for s, e in mem_merged)
        result.step_summary.true_idle_us = max(0.0, total_us - busy_us)

        # 2. Idle gap extraction & attribution
        gap_id = 0
        # Include leading gap if DataLoader delayed GPU start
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

    # Index runtime launches by (tid, ts) to attach to enclosing cpu_ops
    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for op in cpu_ops:
        op_ts = float(op.get("ts", 0.0))
        op_dur = float(op.get("dur", 0.0))
        op_end = op_ts + op_dur
        op_tid = op.get("tid")
        op_name = str(op.get("name", "unknown"))
        args = op.get("args") or {}
        shape_str = _format_shape(args.get("Input Dims"))

        # Find call site enclosing this cpu_op
        call_site = _find_enclosing_py_frame(py_funcs, op_tid, op_ts, op_end)

        # Find GPU kernels launched inside this cpu_op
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
                "bound_type": _infer_bound_type(op_name, ""),
                "sample_kernels": set(),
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
            if len(g["sample_kernels"]) < 3:
                g["sample_kernels"].add(gname[:80])

    for key, g in grouped.items():
        count = g["call_count"]
        shapes_sorted = sorted(g["shapes"])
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
    # Check if a sync call overlaps this gap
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

    # Otherwise check covering DataLoader / CPU op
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
            clean_name = _normalize_frame_name(str(pf.get("name", "")))
            if not clean_name or clean_name.startswith("ProfilerStep"):
                continue
            if _is_wrapper_frame(clean_name):
                if fallback is None or pdur < fallback[0]:
                    fallback = (pdur, clean_name)
            else:
                matches.append((pdur, clean_name))
    if not matches:
        return fallback[1] if fallback else "<top-level>"
    matches.sort(key=lambda x: x[0])
    picked = _dedup_frames([m[1] for m in matches])[:2]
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


def _merge_intervals(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: x[0])
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ls, le = merged[-1]
        if s <= le:
            merged[-1] = (ls, max(le, e))
        else:
            merged.append((s, e))
    return merged


def _format_shape(dims: Any) -> str:
    if dims is None:
        return ""
    if isinstance(dims, (list, tuple)):
        non_empty = [d for d in dims if d not in ((), [], None, "")]
        if not non_empty:
            return ""
        return str(non_empty)
    s = str(dims).strip()
    return "" if s in ("", "[]", "()", "-1") else s


def _infer_bound_type(op_name: str, op_cat: str) -> str:
    low_name = op_name.lower()
    low_cat = op_cat.lower()
    if any(k in low_name or k in low_cat for k in ("mm", "gemm", "linear", "conv", "bmm", "sdpa", "attention")):
        return "compute"
    if any(k in low_name or k in low_cat for k in ("norm", "softmax", "elementwise", "add", "mul", "copy", "index", "cat", "slice", "loss", "cross_entropy")):
        return "memory"
    return "unknown"


def _shorten_call_stack(stack: Any) -> str:
    if isinstance(stack, str) and stack.strip().startswith("["):
        import ast

        try:
            parsed = ast.literal_eval(stack)
            if isinstance(parsed, (list, tuple)):
                stack = parsed
        except (ValueError, SyntaxError):
            pass
    if isinstance(stack, (list, tuple)):
        parts = [_normalize_frame_name(str(p)) for p in stack if str(p).strip()]
    else:
        parts = [_normalize_frame_name(p) for p in str(stack).replace("\n", " -> ").split("->") if p.strip()]
    parts = _dedup_frames(parts)
    if len(parts) <= 4:
        return " -> ".join(parts)
    return " -> ".join(parts[-4:])
