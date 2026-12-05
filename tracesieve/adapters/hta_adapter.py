"""HTA (HolisticTraceAnalysis) adapter for critical path & multi-rank straggler detection."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from ..core.loader import ensure_sibling_engines_on_path, pick_steady_state_step
from ..schema import CriticalPathInfo, StragglerInfo, TraceCapabilities


@dataclass
class HTAAdapterResult:
    critical_path: CriticalPathInfo = field(default_factory=CriticalPathInfo)
    straggler_info: StragglerInfo = field(default_factory=StragglerInfo)
    temporal_by_rank: Dict[int, Dict[str, float]] = field(default_factory=dict)
    cp_correlations: Set[int] = field(default_factory=set)
    cp_data_loading_us: float = 0.0
    warnings: List[str] = field(default_factory=list)


# Plain substrings (no regex metacharacters) to work around HTA's `re.escape()` bug in
# `TraceSymbolTable.find_matches()` which silently breaks regexes like `.*DataLoader.*`.
_DEFAULT_HTA_DATA_LOAD_EVENTS = ["DataLoader", "dataloader"]


def run_hta_analysis(
    rank_files: Dict[int, str],
    primary_rank: int,
    capabilities: TraceCapabilities,
    requested_step: Optional[int] = None,
    annotation: Optional[str] = None,
    pin_rank: bool = False,
) -> HTAAdapterResult:
    """Run HTA macro-level analyses (critical path, straggler, comm-comp overlap).

    Degrades gracefully if HTA is unavailable or if a trace lacks CUDA sync events
    required by HTA's strict CPGraph construction.
    """
    result = HTAAdapterResult()
    hta_ok, _ = ensure_sibling_engines_on_path()
    if not hta_ok:
        result.warnings.append("HTA (HolisticTraceAnalysis) is not installed; skipping critical path & HTA straggler analysis.")
        return result

    try:
        from hta.trace_analysis import TraceAnalysis
    except Exception as exc:
        result.warnings.append(f"Failed to import HTA: {exc}")
        return result

    try:
        analyzer = TraceAnalysis(trace_files=rank_files, include_last_profiler_step=True)
    except Exception as exc:
        result.warnings.append(f"HTA failed to load traces: {exc}")
        return result

    # 1. Temporal breakdown across ranks
    try:
        temp_df = analyzer.get_temporal_breakdown(visualize=False)
        if temp_df is not None and not temp_df.empty:
            for row in temp_df.to_dict(orient="records"):
                r = int(row.get("rank", 0))
                result.temporal_by_rank[r] = {
                    "idle_us": float(row.get("idle_time(us)", 0.0)),
                    "compute_us": float(row.get("compute_time(us)", 0.0)),
                    "non_compute_us": float(row.get("non_compute_time(us)", 0.0)),
                    "total_us": float(row.get("kernel_time(us)", 0.0)),
                }
                result.straggler_info.per_rank_step_us[r] = float(row.get("kernel_time(us)", 0.0))
    except Exception as exc:
        result.warnings.append(f"HTA temporal breakdown skipped ({type(exc).__name__}: {exc})")

    # 2. Multi-rank straggler & comm-comp overlap
    if len(rank_files) > 1:
        result.straggler_info.analyzed = True
        try:
            stragglers = analyzer.get_potential_stragglers(visualize=False)
            if stragglers:
                result.straggler_info.potential_straggler_ranks = [int(r) for r in stragglers]
        except Exception as exc:
            result.warnings.append(f"HTA straggler analysis skipped: {exc}")

        try:
            ov_df = analyzer.get_comm_comp_overlap(visualize=False)
            if ov_df is not None and not ov_df.empty:
                for row in ov_df.to_dict(orient="records"):
                    r = int(row.get("rank", 0))
                    pct = row.get("comp_comm_overlap_pctg")
                    if pct is not None:
                        result.straggler_info.comm_comp_overlap_pct_by_rank[r] = float(pct)
        except Exception as exc:
            result.warnings.append(f"HTA comm-comp overlap skipped: {exc}")

    # 3. Critical Path Analysis on primary rank (or straggler rank unless rank is explicitly pinned)
    target_rank = primary_rank
    if not pin_rank and result.straggler_info.potential_straggler_ranks:
        candidate = result.straggler_info.potential_straggler_ranks[0]
        if candidate in rank_files:
            target_rank = candidate

    cp_annotation = annotation or ("ProfilerStep" if capabilities.has_profiler_steps else None)
    if cp_annotation is None:
        result.critical_path.notes.append(
            "No ProfilerStep annotation found; HTA critical path requires a step/region annotation."
        )
        return result

    _, inst_idx = pick_steady_state_step(capabilities.profiler_steps, requested_step)
    # Try preferred instance first, then fallback to instance 0
    candidate_instances = [inst_idx] if inst_idx == 0 else [inst_idx, 0]

    os.environ.setdefault("CRITICAL_PATH_ADD_ZERO_WEIGHT_LAUNCH_EDGE", "1")
    for inst in candidate_instances:
        try:
            cp_res = analyzer.critical_path_analysis(
                rank=target_rank,
                annotation=cp_annotation,
                instance_id=inst,
                data_load_events=_DEFAULT_HTA_DATA_LOAD_EVENTS,
            )
            if cp_res is None:
                continue
            cp_graph, ok = cp_res
            if not ok or cp_graph is None:
                continue

            _populate_cp_info(result, cp_graph, target_rank, cp_annotation, inst)
            break
        except AssertionError as exc:
            result.critical_path.notes.append(
                f"HTA CPGraph strict assertion failed on instance {inst} (common when CUDA sync events are absent): {exc}"
            )
        except Exception as exc:
            result.critical_path.notes.append(f"HTA critical path failed on instance {inst}: {exc}")

    return result


def _populate_cp_info(
    result: HTAAdapterResult,
    cp_graph,
    rank: int,
    annotation: str,
    instance_id: int,
) -> None:
    cp = result.critical_path
    cp.succeeded = True
    cp.rank = rank
    cp.step_annotation = annotation
    cp.step_instance_id = instance_id

    try:
        edf = cp_graph.get_critical_path_breakdown()
        if edf is not None and not edf.empty:
            total_dur = float(edf["duration"].sum())
            if total_dur > 0:
                grouped = edf.groupby("bound_by")["duration"].sum()
                for k, v in grouped.items():
                    key = str(k).strip()
                    if key:
                        cp.bound_breakdown_pct[key] = round(float(v) / total_dur * 100.0, 2)
                if "data_loading" in grouped.index:
                    result.cp_data_loading_us = float(grouped["data_loading"])
    except Exception:
        pass

    trace_df = getattr(cp_graph, "trace_df", None)
    ev_set = getattr(cp_graph, "critical_path_events_set", set())
    if trace_df is None or not ev_set:
        return

    intervals: List[Tuple[float, float]] = []
    min_start: Optional[float] = None
    max_end: Optional[float] = None

    for ev_id in ev_set:
        if ev_id not in trace_df.index:
            continue
        row = trace_df.loc[ev_id]
        dur = float(row.get("dur", 0.0))
        end_ts = float(row.get("end", 0.0))
        start_ts = end_ts - dur if end_ts > 0 else float(row.get("ts", 0.0))
        if dur > 0 and end_ts > 0:
            intervals.append((start_ts, end_ts))
            min_start = start_ts if min_start is None else min(min_start, start_ts)
            max_end = end_ts if max_end is None else max(max_end, end_ts)

        corr = int(row.get("correlation", -1))
        stream = int(row.get("stream", -1))
        s_name = str(row.get("s_name", ""))

        if corr > 0:
            result.cp_correlations.add(corr)
        if stream != -1:
            cp.cp_gpu_keys.add((int(round(start_ts)), int(round(dur)), corr))
        else:
            cp.cp_cpu_keys.add((int(round(start_ts)), int(round(dur)), s_name))

    if min_start is not None and max_end is not None:
        cp.total_cp_duration_us = max_end - min_start
    cp.cp_intervals = sorted(intervals)
