"""Thin TraceLens adapter for Trace2Tree, Roofline/op aggregation, IdleTimeAnalyser, and NCCL skew."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from ..core.frames import is_wrapper_frame, normalize_frame_name, shorten_call_stack
from ..core.intervals import merge_intervals
from ..core.loader import ensure_sibling_engines_on_path, load_raw_trace
from ..extractors import run_extractors
from ..extractors.common import classify_compute_kernel_path, format_shape, infer_bound_type
from ..schema import (
    CheckpointProfile,
    ComputePathProfile,
    DataLoaderProfile,
    IdleGapRecord,
    KernelMatchStat,
    OpAggregateRecord,
    StepSummary,
    TraceCapabilities,
)
from .fallback_adapter import SYNC_CALL_NAMES, run_pure_json_fallback

TRACELENS_ENABLED = True


@dataclass
class TraceLensAdapterResult:
    step_summary: StepSummary = field(default_factory=StepSummary)
    idle_gaps: List[IdleGapRecord] = field(default_factory=list)
    op_aggregates: List[OpAggregateRecord] = field(default_factory=list)
    # Mapping from (op_name, call_site) -> set of GPU kernel correlation IDs
    op_correlations: Dict[Tuple[str, str], Set[int]] = field(default_factory=dict)
    # Mapping from (op_name, call_site) -> list of (ts, dur, corr) for GPU kernels
    op_gpu_events: Dict[Tuple[str, str], List[Tuple[float, float, int]]] = field(default_factory=dict)
    dataloader_profile: DataLoaderProfile = field(default_factory=DataLoaderProfile)
    checkpoint_profile: CheckpointProfile = field(default_factory=CheckpointProfile)
    compute_path_profile: ComputePathProfile = field(default_factory=ComputePathProfile)
    dataloader_wait_us: float = 0.0
    dataloader_call_count: int = 0
    dataloader_intervals: List[Tuple[float, float]] = field(default_factory=list)
    gpu_busy_intervals: List[Tuple[float, float]] = field(default_factory=list)
    max_comm_skew_us: float = 0.0
    worst_collective_name: Optional[str] = None
    total_comm_kernel_count: int = 0
    top_comm_kernels: List[KernelMatchStat] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def run_tracelens_analysis(
    rank_files: Dict[int, str],
    primary_rank: int,
    capabilities: TraceCapabilities,
    raw_trace: Optional[Dict[str, Any]] = None,
    use_tracelens: bool = True,
) -> TraceLensAdapterResult:
    """Run TraceLens micro-level analysis on the primary rank trace (plus NCCL if multi-rank).

    Falls back to `fallback_adapter.run_pure_json_fallback` when TraceLens is disabled,
    unavailable, or cannot parse a minimal trace.
    """
    result = TraceLensAdapterResult()
    result.step_summary.rank = primary_rank
    trace_path = rank_files[primary_rank]

    _, tl_ok = ensure_sibling_engines_on_path()
    data = raw_trace if raw_trace is not None else load_raw_trace(trace_path)
    events = data.get("traceEvents", [])

    # Always run engine-agnostic Kineto domain extractors (DataLoader, Checkpoint, ComputePath, Comm)
    ext = run_extractors(events)
    result.dataloader_profile = ext.dataloader_profile
    result.dataloader_intervals = ext.dataloader_intervals
    result.dataloader_wait_us = ext.dataloader_profile.main_wait_us
    result.dataloader_call_count = ext.dataloader_profile.main_wait_count
    result.checkpoint_profile = ext.checkpoint_profile
    result.compute_path_profile = ext.compute_path_profile
    result.total_comm_kernel_count = ext.total_comm_kernel_count
    result.top_comm_kernels = ext.top_comm_kernels

    if use_tracelens and TRACELENS_ENABLED and tl_ok:
        try:
            _run_with_tracelens(trace_path, rank_files, primary_rank, capabilities, result)
            if result.op_aggregates or result.idle_gaps or result.step_summary.total_time_us > 0:
                return result
        except Exception as exc:
            result.warnings.append(f"TraceLens engine fallback triggered: {exc}")

    run_pure_json_fallback(events, result)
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

    # 2. IdleTimeAnalyser fine-grained gaps + merged GPU busy intervals
    try:
        idle_analyser = IdleTimeAnalyser(perf.tree, include_call_stack=capabilities.has_python_stacks)
        gpu_evs = idle_analyser._gpu_event_list()
        if gpu_evs:
            raw_busy = [
                (float(ev.get("ts", 0.0)), float(ev.get("ts", 0.0)) + float(ev.get("dur", 0.0)))
                for ev in gpu_evs
                if float(ev.get("dur", 0.0)) > 0
            ]
            result.gpu_busy_intervals = merge_intervals(raw_busy)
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
            top_rt = g.get("top_runtime")
            if not sync_name and top_rt and str(top_rt) in SYNC_CALL_NAMES:
                sync_name = str(top_rt)
            result.idle_gaps.append(
                IdleGapRecord(
                    gap_id=g.get("idle_id"),
                    start_us=float(g.get("start", 0.0)),
                    end_us=float(g.get("end", 0.0)),
                    dur_us=dur,
                    label=label,
                    sub_label=str(g.get("sub_label")) if g.get("sub_label") else None,
                    drain_type=str(g.get("drain_type") or "unknown"),
                    sync_call_name=sync_name,
                    top_runtime=str(top_rt) if top_rt else None,
                    submit_latency_us=float(g.get("submit_latency_us", 0.0) or 0.0),
                    covering_cpu_op=str(covering_op) if covering_op else None,
                    call_stack=shorten_call_stack(call_stack) if call_stack else None,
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
        shape_str = format_shape(dims)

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
                "bound_type": infer_bound_type(op_name, op_cat),
                "sample_kernels": set(),
                "kernel_stats": defaultdict(lambda: [0, 0.0]),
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

        for gpu_uid in evt.get("gpu_events", []) or []:
            ge = tree.events_by_uid.get(gpu_uid)
            if not ge:
                continue
            g_args = ge.get("args") or {}
            corr = int(g_args.get("correlation", g_args.get("External id", -1)) or -1)
            gdur = float(ge.get("dur", 0.0) or 0.0)
            gname = str(ge.get("name", ""))
            if corr > 0:
                g["corrs"].add(corr)
            g["gpu_events"].append((float(ge.get("ts", 0.0)), gdur, corr))
            if gname:
                kstat = g["kernel_stats"][gname]
                kstat[0] += 1
                kstat[1] += gdur
                if len(g["sample_kernels"]) < 3:
                    g["sample_kernels"].add(gname[:80])

    for key, g in grouped.items():
        count = g["call_count"]
        mean_gpu = g["total_gpu_us"] / count if count > 0 else 0.0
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
                mean_gpu_us=mean_gpu,
                total_kernel_launches=g["total_kernel_launches"],
                bound_type=g["bound_type"],
                sample_kernels=sorted(g["sample_kernels"]),
                kernel_breakdown=k_breakdown,
            )
        )
        result.op_correlations[key] = g["corrs"]
        result.op_gpu_events[key] = g["gpu_events"]


def _extract_call_site_from_tree(tree, evt: Dict[str, Any]) -> str:
    """Walk parent pointers in Trace2Tree to find the innermost user `.py` frame (plus its `nn.Module`)."""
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
            clean_name = normalize_frame_name(raw_name)
            if not clean_name:
                cur = parent
                continue
            if is_wrapper_frame(clean_name):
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
