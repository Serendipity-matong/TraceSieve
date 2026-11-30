"""TraceLens adapter for Trace2Tree, Roofline/op aggregation, IdleTimeAnalyser, and NCCL skew."""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from ..loader import ensure_sibling_engines_on_path, load_raw_trace
from ..schema import (
    DataLoaderProfile,
    IdleGapRecord,
    OpAggregateRecord,
    StepSummary,
    TraceCapabilities,
    WorkerBatchRecord,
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
    dataloader_profile: DataLoaderProfile = field(default_factory=DataLoaderProfile)
    dataloader_wait_us: float = 0.0
    dataloader_call_count: int = 0
    dataloader_intervals: List[Tuple[float, float]] = field(default_factory=list)
    max_comm_skew_us: float = 0.0
    worst_collective_name: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


_DL_TIMING_CATS = frozenset({"user_annotation", "dataloader_timing"})
_BATCH_ID_RE = re.compile(r"batch[\s/_#-]*(\d+)", re.IGNORECASE)
_IO_READ_KEYWORDS = (
    "bufferedreader.read",
    "fileio.read",
    "bufferedreader.readline",
    "io.read",
    "readinto",
    "pread",
    "os.read",
    "posix.read",
    "pickle.load",
    "unpickler.load",
    "imdecode",
    "cv2.imread",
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


def _parse_batch_id(name: str) -> Optional[int]:
    m = _BATCH_ID_RE.search(name)
    return int(m.group(1)) if m else None


def _is_main_dataloader_wait_name(name: str) -> bool:
    low = name.lower()
    if "worker" in low or "get_data_info" in low or "collate" in low:
        return False
    if "main dataloader wait" in low or "main_dataloader_wait" in low:
        return True
    if "enumerate(dataloader)" in low or (
        ("dataloaderiter" in low) and "__next__" in low
    ):
        return True
    return False


def _is_worker_fetch_name(name: str) -> bool:
    low = name.lower()
    return "worker fetch" in low or "worker_fetch" in low


def _is_get_data_info_name(name: str) -> bool:
    low = name.lower()
    return "get_data_info" in low or "get data info" in low


def _is_collate_name(name: str) -> bool:
    low = name.lower()
    return "dataloader collate" in low or "dataloader_collate" in low or "collate_fn" in low or "default_collate" in low


def _is_io_read_op(name: str) -> bool:
    low = name.lower()
    if any(k in low for k in _IO_READ_KEYWORDS):
        return True
    if ("bufferedreader" in low or "fileio" in low) and "read" in low:
        return True
    return False


def _infer_main_pid(events: List[Dict[str, Any]]) -> Optional[str]:
    """Identify the training main process PID (owns CUDA launches, ProfilerStep, or main dataloader wait)."""
    explicit_votes: Dict[str, int] = defaultdict(int)
    runtime_votes: Dict[str, int] = defaultdict(int)
    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        pid = str(ev.get("pid", ""))
        if not pid:
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        if cat in _DL_TIMING_CATS and _is_main_dataloader_wait_name(name):
            explicit_votes[pid] += 10
        elif name.startswith("ProfilerStep"):
            explicit_votes[pid] += 5
        elif cat in ("cuda_runtime", "cuda_driver"):
            runtime_votes[pid] += 1
    if explicit_votes:
        return max(explicit_votes.items(), key=lambda x: x[1])[0]
    if runtime_votes:
        return max(runtime_votes.items(), key=lambda x: x[1])[0]
    return None


def _keep_outermost_intervals(spans: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Drop intervals strictly nested inside another interval on the same timeline."""
    if not spans:
        return []
    # Sort by start ascending, longest duration first
    ordered = sorted(spans, key=lambda x: (x[0], -(x[1] - x[0])))
    kept: List[Tuple[float, float]] = []
    for s, e in ordered:
        if kept and s >= kept[-1][0] and e <= kept[-1][1]:
            continue
        kept.append((s, e))
    return kept


def _extract_dataloader_events(events: List[Dict[str, Any]], result: TraceLensAdapterResult) -> None:
    """Separate main-process DataLoader waits from worker-side fetch / get_data_info / collate timings.

    - Accepts both `user_annotation` and `dataloader_timing` categories for timing markers.
    - Deduplicates main waits by `(main_pid, batch_id)` (or outermost non-nested spans),
      preventing nested Python frames and worker events from polluting main-thread wait counts.
    - Attributes `worker fetch/batch N`, `dataset/get_data_info`, `dataloader collate`, and
      nested worker I/O hotspots (e.g., `BufferedReader.read`) to `DataLoaderProfile`.
    """
    main_pid = _infer_main_pid(events)
    profile = DataLoaderProfile(main_pid=main_pid)

    # 1. Collect main-process waits (deduped by (pid, batch_id) or outermost spans)
    main_by_batch: Dict[Tuple[str, int], Tuple[float, float]] = {}
    main_unbatched: List[Tuple[float, float]] = []

    # 2. Collect worker-side events
    worker_fetches_by_batch: Dict[Tuple[str, int], Tuple[float, float, str]] = {}  # (pid, batch_id) -> (ts, end, tid)
    worker_fetches_unbatched: List[Tuple[str, str, float, float]] = []  # (pid, tid, ts, end)
    worker_get_data_info: Dict[str, List[Tuple[float, float]]] = defaultdict(list)  # pid -> [(ts, end)]
    worker_collate: Dict[str, List[Tuple[float, float]]] = defaultdict(list)  # pid -> [(ts, end)]
    worker_pids_set: Set[str] = set()
    # Keep per-pid candidate inner calls (python_function / cpu_op / timing) for worker hotspot attribution
    per_pid_inner_events: Dict[str, List[Tuple[float, float, str]]] = defaultdict(list)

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
        pid = str(ev.get("pid", ""))
        tid = str(ev.get("tid", ""))

        # Main-process wait: strictly `user_annotation` or `dataloader_timing`
        if cat in _DL_TIMING_CATS and _is_main_dataloader_wait_name(name):
            is_explicit_main = "main dataloader wait" in name.lower() or "main_dataloader_wait" in name.lower()
            if is_explicit_main or main_pid is None or not pid or pid == main_pid:
                batch_id = _parse_batch_id(name)
                if batch_id is not None:
                    # Dedup by (main, batch_id) even if user_annotation and dataloader_timing use different PID labels
                    key = ("main", batch_id)
                    prev = main_by_batch.get(key)
                    if prev is None or (end - ts) > (prev[1] - prev[0]):
                        main_by_batch[key] = (ts, end)
                else:
                    main_unbatched.append((ts, end))
                continue

        # Worker-side fetch markers
        if cat in (_DL_TIMING_CATS | {"cpu_op", "python_function"}) and _is_worker_fetch_name(name):
            worker_pids_set.add(pid)
            batch_id = _parse_batch_id(name)
            if batch_id is not None:
                key = (pid, batch_id)
                prev = worker_fetches_by_batch.get(key)
                if prev is None or (end - ts) > (prev[1] - prev[0]):
                    worker_fetches_by_batch[key] = (ts, end, tid)
            else:
                worker_fetches_unbatched.append((pid, tid, ts, end))
            continue

        # Worker-side dataset/get_data_info
        if cat in (_DL_TIMING_CATS | {"cpu_op", "python_function"}) and _is_get_data_info_name(name):
            if main_pid is None or pid != main_pid:
                worker_pids_set.add(pid)
            worker_get_data_info[pid].append((ts, end))
            continue

        # Worker-side dataloader collate
        if cat in (_DL_TIMING_CATS | {"cpu_op", "python_function"}) and _is_collate_name(name):
            if main_pid is None or pid != main_pid:
                worker_pids_set.add(pid)
            worker_collate[pid].append((ts, end))
            continue

        # Track inner calls on potential worker PIDs (non-main PIDs or any PID with worker events)
        if cat in (_DL_TIMING_CATS | {"cpu_op", "python_function"}) and (
            main_pid is None or pid != main_pid
        ):
            clean = _normalize_frame_name(name)
            if clean:
                per_pid_inner_events[pid].append((ts, end, clean))

    # Finalize deduplicated main-process wait intervals & counts
    main_spans: List[Tuple[float, float]] = list(main_by_batch.values())
    if main_unbatched:
        # Only add unbatched outermost spans not already covered by explicit `main dataloader wait/batch N`
        outer_unbatched = _keep_outermost_intervals(main_unbatched)
        for s, e in outer_unbatched:
            if not any(ms <= s + 1.0 and me >= e - 1.0 for ms, me in main_spans):
                main_spans.append((s, e))

    merged_main = _merge_intervals(main_spans)
    profile.main_wait_count = len(main_by_batch) if main_by_batch else len(merged_main)
    if main_by_batch and len(main_spans) > len(main_by_batch):
        profile.main_wait_count = len(main_spans)
    profile.main_wait_us = sum(e - s for s, e in merged_main)
    profile.main_wait_batch_ids = sorted({bid for _, bid in main_by_batch.keys()})

    result.dataloader_intervals = merged_main
    result.dataloader_wait_us = profile.main_wait_us
    result.dataloader_call_count = profile.main_wait_count

    # Finalize worker-side batch breakdown
    worker_batch_specs: List[Tuple[str, Optional[int], float, float]] = []
    for (pid, bid), (s, e, _tid) in worker_fetches_by_batch.items():
        worker_batch_specs.append((pid, bid, s, e))
    if worker_fetches_unbatched:
        by_pid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
        for pid, _tid, s, e in worker_fetches_unbatched:
            by_pid[pid].append((s, e))
        for pid, spans in by_pid.items():
            for s, e in _keep_outermost_intervals(spans):
                worker_batch_specs.append((pid, None, s, e))

    global_inner_totals: Dict[str, float] = defaultdict(float)
    worker_records: List[WorkerBatchRecord] = []

    for pid, bid, s, e in worker_batch_specs:
        fetch_us = e - s
        gdi_spans = [
            (max(s, gs), min(e, ge))
            for gs, ge in worker_get_data_info.get(pid, [])
            if gs < e and ge > s
        ]
        col_spans = [
            (max(s, cs), min(e, ce))
            for cs, ce in worker_collate.get(pid, [])
            if cs < e and ce > s
        ]
        gdi_us = sum(x[1] - x[0] for x in _merge_intervals(gdi_spans))
        col_us = sum(x[1] - x[0] for x in _merge_intervals(col_spans))

        # Attribute inner hotspots (like BufferedReader.read) inside this worker fetch window
        inner_by_name: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
        for is_, ie, iname in per_pid_inner_events.get(pid, []):
            if is_ < e and ie > s:
                inner_by_name[iname].append((max(s, is_), min(e, ie)))

        io_read_spans: List[Tuple[float, float]] = []
        top_inner_op: Optional[str] = None
        top_inner_us = 0.0
        for iname, ispans in inner_by_name.items():
            merged_i = _merge_intervals(ispans)
            idur = sum(x[1] - x[0] for x in merged_i)
            global_inner_totals[iname] += idur
            if _is_io_read_op(iname):
                io_read_spans.extend(merged_i)
            if idur > top_inner_us:
                top_inner_us = idur
                top_inner_op = iname

        io_read_us = sum(x[1] - x[0] for x in _merge_intervals(io_read_spans))
        worker_records.append(
            WorkerBatchRecord(
                batch_id=bid,
                worker_pid=pid,
                fetch_us=fetch_us,
                get_data_info_us=gdi_us,
                collate_us=col_us,
                io_read_us=io_read_us,
                top_inner_op=top_inner_op,
                top_inner_us=top_inner_us,
            )
        )

    profile.worker_pids = sorted(worker_pids_set)
    profile.collate_total_us = sum(
        sum(x[1] - x[0] for x in _merge_intervals(spans))
        for spans in worker_collate.values()
    )

    if worker_records:
        worker_records.sort(key=lambda r: r.fetch_us, reverse=True)
        fetches = [r.fetch_us for r in worker_records]
        profile.worker_batches = worker_records
        profile.worker_batch_count = len(worker_records)
        profile.worker_fetch_min_us = min(fetches)
        profile.worker_fetch_median_us = statistics.median(fetches)
        profile.worker_fetch_max_us = max(fetches)
        profile.slowest_batch = worker_records[0]

        gdi_shares = [r.get_data_info_pct for r in worker_records if r.get_data_info_us > 0]
        if gdi_shares:
            profile.get_data_info_share_min_pct = round(min(gdi_shares), 1)
            profile.get_data_info_share_max_pct = round(max(gdi_shares), 1)

        profile.top_worker_inner_ops = [
            {"name": name, "total_ms": round(dur / 1000.0, 2), "is_io_read": _is_io_read_op(name)}
            for name, dur in sorted(global_inner_totals.items(), key=lambda x: -x[1])[:5]
        ]

    result.dataloader_profile = profile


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
