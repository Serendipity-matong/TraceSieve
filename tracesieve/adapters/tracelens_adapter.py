"""TraceLens adapter for Trace2Tree, Roofline/op aggregation, IdleTimeAnalyser, and NCCL skew."""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from ..loader import ensure_sibling_engines_on_path, load_raw_trace
from ..schema import (
    CheckpointProfile,
    CheckpointSaveRecord,
    ComputeDirectionProfile,
    ComputeFamilyProfile,
    ComputePathProfile,
    DataLoaderProfile,
    IdleGapRecord,
    KernelMatchStat,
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
_WORKER_BOILERPLATE_MARKERS = (
    "threading.py",
    "_bootstrap",
    "_worker_loop",
    "multiprocessing/process.py",
    "multiprocessing/spawn.py",
    "multiprocessing/forkserver.py",
    "multiprocessing/queues.py",
    "torch/utils/data/_utils/worker.py",
    "torch/utils/data/_utils/fetch.py",
    "runpy.py",
    "<module>",
)
_NON_DATA_IO_MARKERS = (
    "logging/",
    "logging\\",
    "queuelistener",
    "queuehandler",
    "loguru",
    "tensorboard",
    "wandb",
    "multiprocessing/connection.py",
    "multiprocessing/queues.py",
    "multiprocessing/synchronize.py",
    "multiprocessing/resource_tracker.py",
    "queue.py",
    "selectors.py",
    "socket.py",
    "recv_bytes",
    "_recv_bytes",
    "grpc",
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

    # Always scan raw events for DataLoader wait intervals, checkpoint saves, compute paths, and comm kernels
    _extract_dataloader_events(events, result)
    _extract_checkpoint_events(events, result)
    _extract_compute_path_profile(events, result)
    _extract_comm_kernels(events, result)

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
            result.gpu_busy_intervals = _merge_intervals(raw_busy)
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

        # Collect child GPU kernel correlation IDs & full kernel breakdown for Critical Path & execution-path inspection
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
                exec_path=_classify_compute_kernel_path(kn),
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


def _is_worker_boilerplate(name: str) -> bool:
    low = name.lower()
    return any(m in low for m in _WORKER_BOILERPLATE_MARKERS)


def _is_non_data_io_frame(name: str) -> bool:
    """Identify logging / IPC / queue-listener frames whose `read()` calls are NOT dataset file I/O."""
    low = name.lower()
    return any(m in low for m in _NON_DATA_IO_MARKERS)


def _compute_batch_self_time_and_chain(
    tid_events: List[Tuple[str, float, float, str]],
    batch_start: float,
    batch_end: float,
    target_tids: Optional[Set[str]] = None,
) -> Tuple[Dict[str, float], Dict[str, float], float, Optional[str], float, Optional[str]]:
    """Compute exclusive (self) time per inner op and trace the hottest leaf's call chain.

    Uses a per-thread O(N log N) nesting-stack sweep so thread entrypoints like
    `threading._bootstrap` get ~0 self-time while true leaf hotspots (e.g. `BufferedReader.read`)
    rank #1 and retain their call chain (`dataset/get_data_info -> read_json -> BufferedReader.read`).

    When `target_tids` is provided and has non-boilerplate events inside `[batch_start, batch_end]`,
    analysis is strictly scoped to those fetch/get_data_info thread(s) so background logging or
    queue-listener threads in the same worker PID cannot pollute data-loading hotspots.
    """
    by_tid: Dict[str, List[Tuple[float, float, str]]] = defaultdict(list)
    for tid, s, e, name in tid_events:
        cs = max(batch_start, s)
        ce = min(batch_end, e)
        if ce > cs:
            by_tid[tid].append((cs, ce, name))

    if target_tids:
        matched_tids = {
            tid: evs
            for tid, evs in by_tid.items()
            if tid in target_tids
            and any(
                not _is_worker_boilerplate(n)
                and not _is_worker_fetch_name(n)
                and not _is_non_data_io_frame(n)
                for _s, _e, n in evs
            )
        }
        if matched_tids:
            by_tid = matched_tids

    self_totals: Dict[str, float] = defaultdict(float)
    incl_totals: Dict[str, float] = defaultdict(float)
    io_read_spans: List[Tuple[float, float]] = []
    # Track longest single-call ancestor chain per op name: name -> (self_us, ancestor_chain)
    best_chain_by_op: Dict[str, Tuple[float, List[str]]] = {}

    for _tid, evs in by_tid.items():
        # Sort outer frames before inner frames at equal start timestamps
        evs.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        n = len(evs)
        parents: List[int] = [-1] * n
        direct_children: List[List[Tuple[float, float]]] = [[] for _ in range(n)]
        is_non_data_io: List[bool] = [False] * n
        stack: List[int] = []

        for i, (s, e, name) in enumerate(evs):
            while stack and evs[stack[-1]][1] <= s + 0.5:
                stack.pop()
            if stack:
                p_idx = stack[-1]
                parents[i] = p_idx
                direct_children[p_idx].append((s, e))
                is_non_data_io[i] = is_non_data_io[p_idx] or _is_non_data_io_frame(name)
            else:
                is_non_data_io[i] = _is_non_data_io_frame(name)
            stack.append(i)

        # Compute exclusive (self) time for every event on this thread
        for i, (s, e, name) in enumerate(evs):
            if is_non_data_io[i]:
                continue

            dur = e - s
            child_merged = _merge_intervals(direct_children[i])
            child_dur = sum(ce - cs for cs, ce in child_merged)
            self_us = max(0.0, dur - child_dur)

            if _is_io_read_op(name):
                io_read_spans.append((s, e))

            if _is_worker_boilerplate(name) or _is_worker_fetch_name(name):
                continue

            incl_totals[name] += dur
            self_totals[name] += self_us

            if (
                self_us > 0
                and not _is_get_data_info_name(name)
                and not _is_collate_name(name)
                and self_us > best_chain_by_op.get(name, (-1.0, []))[0]
            ):
                # Reconstruct clean top-down chain from enclosing get_data_info/user frames to leaf
                chain_rev: List[str] = [name]
                cur_p = parents[i]
                while cur_p != -1:
                    p_name = evs[cur_p][2]
                    if (
                        not _is_worker_boilerplate(p_name)
                        and not _is_worker_fetch_name(p_name)
                        and not _is_non_data_io_frame(p_name)
                    ):
                        if p_name != chain_rev[-1]:
                            chain_rev.append(p_name)
                    cur_p = parents[cur_p]
                best_chain_by_op[name] = (self_us, list(reversed(chain_rev)))

    io_read_us = sum(e - s for s, e in _merge_intervals(io_read_spans))

    # Pick overall top inner op by aggregated self-time (excluding outer stage wrappers)
    ranked_self = [
        (name, dur)
        for name, dur in self_totals.items()
        if not _is_get_data_info_name(name) and not _is_collate_name(name) and dur > 0
    ]
    ranked_self.sort(key=lambda x: -x[1])
    top_op = ranked_self[0][0] if ranked_self else None
    top_self_us = ranked_self[0][1] if ranked_self else 0.0

    # Build readable hotspot chain for top_op (keep up to 4 most meaningful frames ending at leaf)
    chain_str: Optional[str] = None
    if top_op and top_op in best_chain_by_op:
        chain_frames = _dedup_frames(best_chain_by_op[top_op][1])
        if len(chain_frames) > 4:
            chain_frames = [chain_frames[0]] + chain_frames[-3:]
        chain_str = " -> ".join(chain_frames)

    return self_totals, incl_totals, io_read_us, top_op, top_self_us, chain_str


def _extract_dataloader_events(events: List[Dict[str, Any]], result: TraceLensAdapterResult) -> None:
    """Separate main-process DataLoader waits from worker-side fetch / get_data_info / collate timings.

    - Accepts both `user_annotation` and `dataloader_timing` categories for timing markers.
    - When explicit `main dataloader wait/batch N` markers exist, uses them exclusively
      (deduped by batch_id) so outer `enumerate(DataLoader)#...__next__` wrappers never double-count.
    - Attributes `worker fetch/batch N`, `dataset/get_data_info`, `dataloader collate`, and
      nested worker self-time hotspots (e.g., `dataset/get_data_info -> read_json -> BufferedReader.read`)
      to `DataLoaderProfile`.
    """
    main_pid = _infer_main_pid(events)
    profile = DataLoaderProfile(main_pid=main_pid)

    # 1. Collect main-process waits
    main_explicit_by_batch: Dict[int, Tuple[float, float]] = {}
    main_explicit_unbatched: List[Tuple[float, float]] = []
    main_fallback_next: List[Tuple[float, float]] = []

    # 2. Collect worker-side events
    worker_fetches_by_batch: Dict[Tuple[str, int], Tuple[float, float, str]] = {}
    worker_fetches_unbatched: List[Tuple[str, str, float, float]] = []
    worker_get_data_info: Dict[str, List[Tuple[float, float, str]]] = defaultdict(list)
    worker_collate: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    worker_pids_set: Set[str] = set()
    # Keep per-pid (tid, ts, end, name) for self-time & call-chain attribution
    per_pid_inner_events: Dict[str, List[Tuple[str, float, float, str]]] = defaultdict(list)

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
            low = name.lower()
            is_explicit_main = "main dataloader wait" in low or "main_dataloader_wait" in low
            if is_explicit_main:
                batch_id = _parse_batch_id(name)
                if batch_id is not None:
                    prev = main_explicit_by_batch.get(batch_id)
                    if prev is None or (end - ts) > (prev[1] - prev[0]):
                        main_explicit_by_batch[batch_id] = (ts, end)
                else:
                    main_explicit_unbatched.append((ts, end))
                continue
            if main_pid is None or not pid or pid == main_pid:
                main_fallback_next.append((ts, end))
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

        # Worker-side dataset/get_data_info (also keep in inner events so hotspot chains include it!)
        if cat in (_DL_TIMING_CATS | {"cpu_op", "python_function"}) and _is_get_data_info_name(name):
            if main_pid is None or pid != main_pid:
                worker_pids_set.add(pid)
            worker_get_data_info[pid].append((ts, end, tid))
            per_pid_inner_events[pid].append((tid, ts, end, _normalize_frame_name(name)))
            continue

        # Worker-side dataloader collate
        if cat in (_DL_TIMING_CATS | {"cpu_op", "python_function"}) and _is_collate_name(name):
            if main_pid is None or pid != main_pid:
                worker_pids_set.add(pid)
            worker_collate[pid].append((ts, end))
            per_pid_inner_events[pid].append((tid, ts, end, _normalize_frame_name(name)))
            continue

        # Track inner calls on potential worker PIDs (non-main PIDs)
        if cat in (_DL_TIMING_CATS | {"cpu_op", "python_function"}) and (
            main_pid is None or pid != main_pid
        ):
            clean = _normalize_frame_name(name)
            if clean:
                per_pid_inner_events[pid].append((tid, ts, end, clean))

    # Finalize deduplicated main-process wait intervals & counts:
    # Prefer explicit `main dataloader wait/batch N` exclusively when present so outer `__next__`
    # wrappers never double-count the same batches.
    if main_explicit_by_batch or main_explicit_unbatched:
        main_spans: List[Tuple[float, float]] = list(main_explicit_by_batch.values())
        if main_explicit_unbatched:
            for s, e in _keep_outermost_intervals(main_explicit_unbatched):
                if not any(
                    (ms <= s + 1.0 and me >= e - 1.0) or (s <= ms + 1.0 and e >= me - 1.0)
                    for ms, me in main_spans
                ):
                    main_spans.append((s, e))
        merged_main = _merge_intervals(main_spans)
        profile.main_wait_count = len(main_explicit_by_batch) + max(
            0, len(main_spans) - len(main_explicit_by_batch)
        )
        profile.main_wait_batch_ids = sorted(main_explicit_by_batch.keys())
    else:
        outer_next = _keep_outermost_intervals(main_fallback_next)
        merged_main = _merge_intervals(outer_next)
        profile.main_wait_count = len(outer_next)
        profile.main_wait_batch_ids = []

    profile.main_wait_us = sum(e - s for s, e in merged_main)
    result.dataloader_intervals = merged_main
    result.dataloader_wait_us = profile.main_wait_us
    result.dataloader_call_count = profile.main_wait_count

    # Finalize worker-side batch breakdown
    worker_batch_specs: List[Tuple[str, Optional[str], Optional[int], float, float]] = []
    for (pid, bid), (s, e, fetch_tid) in worker_fetches_by_batch.items():
        worker_batch_specs.append((pid, fetch_tid, bid, s, e))
    if worker_fetches_unbatched:
        by_pid_tid: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
        for pid, fetch_tid, s, e in worker_fetches_unbatched:
            by_pid_tid[(pid, fetch_tid)].append((s, e))
        for (pid, fetch_tid), spans in by_pid_tid.items():
            for s, e in _keep_outermost_intervals(spans):
                worker_batch_specs.append((pid, fetch_tid, None, s, e))

    global_self_totals: Dict[str, float] = defaultdict(float)
    global_incl_totals: Dict[str, float] = defaultdict(float)
    worker_records: List[WorkerBatchRecord] = []

    for pid, fetch_tid, bid, s, e in worker_batch_specs:
        fetch_us = e - s
        gdi_hits = [
            (max(s, gs), min(e, ge), gtid)
            for gs, ge, gtid in worker_get_data_info.get(pid, [])
            if gs < e and ge > s
        ]
        gdi_spans = [(gs, ge) for gs, ge, _gtid in gdi_hits]
        col_spans = [
            (max(s, cs), min(e, ce))
            for cs, ce in worker_collate.get(pid, [])
            if cs < e and ce > s
        ]
        gdi_us = sum(x[1] - x[0] for x in _merge_intervals(gdi_spans))
        col_us = sum(x[1] - x[0] for x in _merge_intervals(col_spans))

        # Scope hotspot attribution strictly to the fetch thread (plus any get_data_info thread)
        # so unrelated background threads (e.g. logging QueueListener) on the same PID are excluded.
        target_tids: Set[str] = set()
        if fetch_tid:
            target_tids.add(fetch_tid)
        for _gs, _ge, gtid in gdi_hits:
            if gtid:
                target_tids.add(gtid)

        self_t, incl_t, io_read_us, top_op, top_self_us, chain_str = _compute_batch_self_time_and_chain(
            per_pid_inner_events.get(pid, []), s, e, target_tids=target_tids or None
        )
        for k, v in self_t.items():
            if not _is_get_data_info_name(k) and not _is_collate_name(k):
                global_self_totals[k] += v
                global_incl_totals[k] += incl_t.get(k, v)

        worker_records.append(
            WorkerBatchRecord(
                batch_id=bid,
                worker_pid=pid,
                fetch_us=fetch_us,
                get_data_info_us=gdi_us,
                collate_us=col_us,
                io_read_us=io_read_us,
                top_inner_op=top_op,
                top_inner_us=top_self_us,
                hotspot_chain=chain_str,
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
            {
                "name": name,
                "self_ms": round(self_dur / 1000.0, 2),
                "inclusive_ms": round(global_incl_totals.get(name, self_dur) / 1000.0, 2),
                "is_io_read": _is_io_read_op(name),
            }
            for name, self_dur in sorted(global_self_totals.items(), key=lambda x: -x[1])[:5]
            if self_dur > 0
        ]

    result.dataloader_profile = profile


_ACTIVATION_CKPT_EXCLUSIONS = (
    "utils/checkpoint.py",
    "utils\\checkpoint.py",
    "checkpoint_wrapper",
    "checkpointfunction",
    "activation_checkpoint",
    "grad_checkpoint",
    "recompute",
)
_TORCH_SERIALIZE_SAVE_RE = re.compile(r"serialization\.py.*:\s*(?:_legacy_|_)?save\b", re.IGNORECASE)
_PROFILER_STEP_RE = re.compile(r"^ProfilerStep#(\d+)$")
_CKPT_SAVE_KEYWORDS = (
    "save_checkpoint",
    "_save_checkpoint",
    "save_ckpt",
    "dump_checkpoint",
    "save_state_dict",
    "write_checkpoint",
    "checkpoint_save",
    "torch.save",
    "dcp.save",
    "dist_cp.save",
)
_IO_WRITE_KEYWORDS = (
    "bufferedwriter.write",
    "fileio.write",
    "write_record",
    "zipfile",
    "pickle",
    "os.fsync",
    "posix.write",
    "io.write",
    "pytorchfilewriter",
)


def _is_checkpoint_save_name(name: str) -> bool:
    low = name.lower()
    if any(ex in low for ex in _ACTIVATION_CKPT_EXCLUSIONS):
        return False
    if any(k in low for k in _CKPT_SAVE_KEYWORDS):
        return True
    if _TORCH_SERIALIZE_SAVE_RE.search(name):
        return True
    return False


def _is_io_write_op(name: str) -> bool:
    low = name.lower()
    if any(k in low for k in _IO_WRITE_KEYWORDS):
        return True
    if ("bufferedwriter" in low or "fileio" in low) and "write" in low:
        return True
    return False


def _extract_checkpoint_events(events: List[Dict[str, Any]], result: TraceLensAdapterResult) -> None:
    """Detect synchronous model checkpoint save spans on the training main process."""
    main_pid = result.dataloader_profile.main_pid or _infer_main_pid(events)
    candidates: List[Tuple[float, float, str]] = []
    step_spans: List[Tuple[int, float, float]] = []
    gpu_d2h_spans: List[Tuple[float, float]] = []
    cpu_d2h_spans: List[Tuple[float, float]] = []
    write_spans: List[Tuple[float, float]] = []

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

        if cat == "gpu_memcpy":
            low = name.lower()
            if "dtoh" in low or "d2h" in low:
                gpu_d2h_spans.append((ts, end))
            continue

        if main_pid is not None and pid and pid != main_pid:
            continue

        if cat in ("user_annotation", "cpu_op") and name.startswith("ProfilerStep#"):
            m = _PROFILER_STEP_RE.match(name)
            if m:
                step_spans.append((int(m.group(1)), ts, end))

        if cat in ("python_function", "user_annotation", "cpu_op"):
            # Require >= 5ms so lightweight no-op hook checks are never counted as saves
            if dur >= 5_000.0 and _is_checkpoint_save_name(name):
                candidates.append((ts, end, _normalize_frame_name(name)))
            if _is_io_write_op(name):
                write_spans.append((ts, end))
            elif cat == "cpu_op" and name.lower() in ("aten::_to_copy", "aten::to", "aten::copy_"):
                cpu_d2h_spans.append((ts, end))
        elif cat in ("cuda_runtime", "cuda_driver") and "memcpy" in name.lower():
            cpu_d2h_spans.append((ts, end))

    if not candidates:
        return

    # Keep outermost non-overlapping checkpoint save spans (dedup nested save_checkpoint -> torch.save -> _save)
    candidates.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    outer_saves: List[Tuple[float, float, str]] = []
    for s, e, cname in candidates:
        if outer_saves and s >= outer_saves[-1][0] and e <= outer_saves[-1][1]:
            continue
        outer_saves.append((s, e, cname))

    # Deduplicate ProfilerStep spans by step_id
    step_by_id: Dict[int, Tuple[float, float]] = {}
    for sid, s, e in step_spans:
        prev = step_by_id.get(sid)
        if prev is None or (e - s) > (prev[1] - prev[0]):
            step_by_id[sid] = (s, e)
    profiled_step_count = len(step_by_id)

    d2h_source = gpu_d2h_spans if gpu_d2h_spans else cpu_d2h_spans
    records: List[CheckpointSaveRecord] = []
    for s, e, cname in outer_saves:
        d2h_hits = [(max(s, ds), min(e, de)) for ds, de in d2h_source if ds < e and de > s]
        write_hits = [(max(s, ws), min(e, we)) for ws, we in write_spans if ws < e and we > s]
        d2h_us = sum(x[1] - x[0] for x in _merge_intervals(d2h_hits))
        io_write_us = sum(x[1] - x[0] for x in _merge_intervals(write_hits))

        matched_step: Optional[int] = None
        mid = 0.5 * (s + e)
        for sid, (ss, se) in step_by_id.items():
            if ss <= mid <= se:
                matched_step = sid
                break

        records.append(
            CheckpointSaveRecord(
                start_us=s,
                end_us=e,
                dur_us=e - s,
                call_site=cname,
                d2h_us=d2h_us,
                io_write_us=io_write_us,
                step_id=matched_step,
            )
        )

    durs = [r.dur_us for r in records]
    result.checkpoint_profile = CheckpointProfile(
        save_count=len(records),
        total_save_us=sum(durs),
        min_save_us=min(durs),
        median_save_us=statistics.median(durs),
        max_save_us=max(durs),
        total_d2h_us=sum(r.d2h_us for r in records),
        total_io_write_us=sum(r.io_write_us for r in records),
        profiled_step_count=profiled_step_count,
        saves_per_step_ratio=round(len(records) / profiled_step_count, 2) if profiled_step_count > 0 else 0.0,
        saves=records,
    )


_BWD_MARKERS = (
    "backward",
    "bwd",
    "dgrad",
    "wgrad",
    "kbackward",
    "kbwd",
    "autograd::engine::evaluate_function",
)
_TENSOR_CORE_KERNEL_MARKERS = (
    "tensorop",
    "hmma",
    "imma",
    "wmma",
    "mma_",
    "xmma",
    "tf32",
    "s1688",
    "s16816",
    "h1688",
    "h16816",
    "h884",
    "hgemm",
    "bf16_gemm",
    "fp8_gemm",
    "e4m3",
    "e5m2",
    "flash_fwd",
    "flash_bwd",
    "fmha_cutlass",
    "volta_h",
    "turing_h",
    "ampere_h",
    "ampere_bf16",
    "hopper_",
    "wgmma",
    "gmma",
)
_SCALAR_SIMT_KERNEL_MARKERS = (
    "simt",
    "sgemm",
    "scudnn",
    "implicit_convolve_sgemm",
    "convolve_sgemm",
    "winograd_nonfused",
    "dgrad_alg0_engine",
    "wgrad_alg0_engine",
    "dgrad2d_grouped_direct",
)
_BWD_SUFFIX_RE = re.compile(r"(?:_?backward\d*|functionbackward\d*|bwd\d*)$", re.IGNORECASE)
_EVAL_FN_PREFIX_RE = re.compile(r"^autograd::engine::evaluate_function:\s*", re.IGNORECASE)


def _is_backward_name(name: str) -> bool:
    low = name.lower()
    return any(m in low for m in _BWD_MARKERS)


def _classify_compute_kernel_path(kname: str) -> str:
    """Classify a GPU kernel into `scalar_simt`, `tensor_core`, or `other` using generic naming conventions."""
    low = kname.lower()
    if any(m in low for m in _TENSOR_CORE_KERNEL_MARKERS) and "simt" not in low:
        return "tensor_core"
    if any(m in low for m in _SCALAR_SIMT_KERNEL_MARKERS):
        # Guard against Tensor Core kernels that happen to contain 'sgemm' alongside 'tf32'/'tensorop'/'xmma'
        if any(tc in low for tc in ("tf32", "tensorop", "hmma", "wmma", "xmma", "s1688", "s16816")):
            return "tensor_core"
        return "scalar_simt"
    return "other"


def _classify_compute_family(op_name: str, kname: str) -> Optional[Tuple[str, str]]:
    """Map any compute CPU op / GPU kernel to a canonical (family, backend) pair shared by forward & backward."""
    olow = op_name.lower()
    klow = kname.lower()

    if any(t in olow or t in klow for t in ("spconv", "sparseconv", "submconv", "indiceconv", "indice_conv", "implicit_gemm", "cumm::conv", "cumm::gemm")):
        return ("spconv", "spconv")
    if any(t in olow for t in ("scaled_dot_product_attention", "flash_attention", "efficient_attention", "sdpa")) or any(
        t in klow for t in ("flash_fwd", "flash_bwd", "fmha")
    ):
        return ("attention", "sdpa")
    if any(t in olow for t in ("convolution", "conv1d", "conv2d", "conv3d", "cudnn_conv", "miopen_conv")) or any(
        t in klow for t in ("cudnn", "convolve_", "winograd", "dgrad", "wgrad", "fprop")
    ):
        return ("conv", "cudnn")
    if any(
        t in olow
        for t in ("aten::mm", "aten::addmm", "aten::bmm", "aten::matmul", "aten::linear", "mmbackward", "addmmbackward", "bmmbackward")
    ) or any(t in klow for t in ("sgemm", "hgemm", "gemm", "cublas")):
        backend = "cutlass" if "cutlass" in klow else "cublas"
        return ("gemm", backend)

    # Generic fallback for custom compute ops hitting scalar_simt / tensor_core kernels
    kpath = _classify_compute_kernel_path(kname)
    if kpath in ("scalar_simt", "tensor_core"):
        base = _EVAL_FN_PREFIX_RE.sub("", op_name).strip()
        base = _BWD_SUFFIX_RE.sub("", base).strip(" :._")
        fam = base if base else "custom_compute"
        backend = "cutlass" if "cutlass" in klow else "generic"
        return (fam, backend)
    return None


def _infer_kernel_direction(kname: str) -> str:
    low = kname.lower()
    if any(t in low for t in ("dgrad", "wgrad", "kbackward", "kbwd", "backward", "bwd")):
        return "backward"
    if any(t in low for t in ("fprop", "kforward", "kfwd", "forward", "fwd")):
        return "forward"
    return "unknown"


def _extract_compute_path_profile(events: List[Dict[str, Any]], result: TraceLensAdapterResult) -> None:
    """Scan all GPU kernels linked to compute ops and break down scalar/SIMT vs. Tensor Core vs. total op GPU time."""
    main_pid = result.dataloader_profile.main_pid or _infer_main_pid(events)

    scopes_by_tid: Dict[Tuple[str, str], List[Tuple[float, float, str, bool, bool]]] = defaultdict(list)
    launches_by_tid: Dict[Tuple[str, str], List[Tuple[float, int]]] = defaultdict(list)
    ext_id_context: Dict[int, Tuple[str, str]] = {}
    gpu_kernels: List[Tuple[str, float, int, int]] = []
    compute_cpu_ops: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)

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
        args = ev.get("args") or {}

        if cat == "kernel":
            corr = int(args.get("correlation", -1) or -1)
            ext_id = int(args.get("External id", -1) or -1)
            gpu_kernels.append((name, dur, corr, ext_id))
            continue

        if main_pid is not None and pid and pid != main_pid:
            continue

        if cat in ("cuda_runtime", "cuda_driver"):
            corr = int(args.get("correlation", args.get("External id", -1)) or -1)
            if corr > 0:
                launches_by_tid[(pid, tid)].append((ts, corr))
            continue

        if cat in ("cpu_op", "user_annotation", "python_function"):
            is_bwd = _is_backward_name(name)
            is_cpu_op = cat == "cpu_op"
            scopes_by_tid[(pid, tid)].append((ts, end, name, is_bwd, is_cpu_op))
            ext_id = int(args.get("External id", -1) or -1)
            if ext_id > 0 and is_cpu_op:
                ext_id_context[ext_id] = (name, "backward" if is_bwd else "forward")

    if not gpu_kernels:
        return

    # Two-pointer per-thread sweep mapping each launch correlation ID to its active CPU scope stack
    corr_context: Dict[int, Tuple[str, str]] = {}
    for key, launches in launches_by_tid.items():
        scopes = scopes_by_tid.get(key, [])
        if not scopes:
            continue
        scopes.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        launches.sort(key=lambda x: x[0])

        active: List[Tuple[float, float, str, bool, bool]] = []
        si = 0
        ns = len(scopes)
        for rts, corr in launches:
            while si < ns and scopes[si][0] <= rts + 0.5:
                sc = scopes[si]
                if sc[1] >= rts - 0.5:
                    active.append(sc)
                si += 1
            if active:
                active = [sc for sc in active if sc[1] >= rts - 0.5]
            if not active:
                continue

            has_bwd = any(sc[3] for sc in active)
            # Prefer innermost compute-family cpu_op if present, else innermost cpu_op, else innermost scope
            cpu_ops_active = [sc[2] for sc in active if sc[4]]
            chosen_op = ""
            for cand in reversed(cpu_ops_active):
                if _classify_compute_family(cand, "") is not None:
                    chosen_op = cand
                    break
            if not chosen_op:
                chosen_op = cpu_ops_active[-1] if cpu_ops_active else active[-1][2]
            direction = "backward" if has_bwd else "forward"
            corr_context[corr] = (chosen_op, direction)

    # Track outermost compute CPU ops per (family, direction) for op_call_count
    for key, scopes in scopes_by_tid.items():
        scopes.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        active_bwd_end = -1.0
        for s, e, name, is_bwd, is_cpu_op in scopes:
            if is_bwd and e > active_bwd_end:
                active_bwd_end = e
            if is_cpu_op:
                fam_info = _classify_compute_family(name, "")
                if fam_info is not None:
                    d = "backward" if (is_bwd or s <= active_bwd_end) else "forward"
                    compute_cpu_ops[(fam_info[0], d)].append((s, e))

    # Aggregate all compute-family GPU kernels by (family, direction)
    fam_buckets: Dict[str, Dict[str, Any]] = {}
    for kname, kdur, corr, ext_id in gpu_kernels:
        ctx = corr_context.get(corr) if corr > 0 else None
        if ctx is None and ext_id > 0:
            ctx = ext_id_context.get(ext_id)

        op_name = ctx[0] if ctx else ""
        fam_info = _classify_compute_family(op_name, kname)
        if fam_info is None:
            continue
        family, backend = fam_info

        kdir = _infer_kernel_direction(kname)
        if ctx and ctx[1] in ("forward", "backward"):
            direction = ctx[1]
            if direction == "forward" and kdir == "backward":
                direction = "backward"
        else:
            direction = kdir

        fb = fam_buckets.get(family)
        if fb is None:
            fb = {"backend": backend, "dirs": {}, "op_names": set()}
            fam_buckets[family] = fb
        elif fb["backend"] == "generic" and backend != "generic":
            fb["backend"] = backend

        db = fb["dirs"].get(direction)
        if db is None:
            db = {
                "op_names": set(),
                "op_total_gpu_us": 0.0,
                "all_linked_kernel_count": 0,
                "scalar_kernel_count": 0,
                "scalar_total_us": 0.0,
                "scalar_by_name": defaultdict(lambda: [0, 0.0]),
                "tc_kernel_count": 0,
                "tc_total_us": 0.0,
                "other_kernel_count": 0,
                "other_total_us": 0.0,
            }
            fb["dirs"][direction] = db

        if op_name:
            db["op_names"].add(op_name)
            fb["op_names"].add(op_name)
        db["op_total_gpu_us"] += kdur
        db["all_linked_kernel_count"] += 1

        kpath = _classify_compute_kernel_path(kname)
        if kpath == "scalar_simt":
            db["scalar_kernel_count"] += 1
            db["scalar_total_us"] += kdur
            entry = db["scalar_by_name"][kname]
            entry[0] += 1
            entry[1] += kdur
        elif kpath == "tensor_core":
            db["tc_kernel_count"] += 1
            db["tc_total_us"] += kdur
        else:
            db["other_kernel_count"] += 1
            db["other_total_us"] += kdur

    if not fam_buckets:
        return

    families: List[ComputeFamilyProfile] = []
    for family, fb in fam_buckets.items():
        dir_profiles: Dict[str, Optional[ComputeDirectionProfile]] = {}
        for d in ("forward", "backward", "unknown"):
            db = fb["dirs"].get(d)
            if db is None:
                dir_profiles[d] = None
                continue
            scalar_list = [
                KernelMatchStat(
                    kernel_name=kn,
                    count=cnt,
                    total_us=tot,
                    avg_us=(tot / cnt) if cnt > 0 else 0.0,
                    exec_path="scalar_simt",
                )
                for kn, (cnt, tot) in sorted(db["scalar_by_name"].items(), key=lambda x: -x[1][1])
            ]
            raw_ops = compute_cpu_ops.get((family, d), [])
            op_call_count = len(_keep_outermost_intervals(raw_ops))
            dir_profiles[d] = ComputeDirectionProfile(
                direction=d,
                op_names=sorted(db["op_names"]),
                op_call_count=op_call_count,
                op_total_gpu_us=db["op_total_gpu_us"],
                all_linked_kernel_count=db["all_linked_kernel_count"],
                scalar_simt_kernel_count=db["scalar_kernel_count"],
                scalar_simt_total_us=db["scalar_total_us"],
                scalar_simt_kernels=scalar_list,
                tensor_core_kernel_count=db["tc_kernel_count"],
                tensor_core_total_us=db["tc_total_us"],
                other_kernel_count=db["other_kernel_count"],
                other_kernel_total_us=db["other_total_us"],
            )

        parts = [p for p in dir_profiles.values() if p is not None]
        families.append(
            ComputeFamilyProfile(
                family=family,
                backend=fb["backend"],
                forward=dir_profiles["forward"],
                backward=dir_profiles["backward"],
                unknown=dir_profiles["unknown"],
                total_scalar_simt_kernel_count=sum(p.scalar_simt_kernel_count for p in parts),
                total_scalar_simt_us=sum(p.scalar_simt_total_us for p in parts),
                total_tensor_core_us=sum(p.tensor_core_total_us for p in parts),
                total_family_gpu_us=sum(p.op_total_gpu_us for p in parts),
                op_names=sorted(fb["op_names"]),
            )
        )

    families.sort(key=lambda f: (f.total_scalar_simt_us, f.total_family_gpu_us), reverse=True)
    result.compute_path_profile = ComputePathProfile(
        families=families,
        total_scalar_simt_kernel_count=sum(f.total_scalar_simt_kernel_count for f in families),
        total_scalar_simt_us=sum(f.total_scalar_simt_us for f in families),
        total_tensor_core_us=sum(f.total_tensor_core_us for f in families),
    )


_COMM_KERNEL_MARKERS = (
    "nccl",
    "rccl",
    "cross_device_reduce",
    "custom_all_reduce",
    "allreduce",
    "all_reduce",
    "allgather",
    "all_gather",
    "reducescatter",
    "reduce_scatter",
    "alltoall",
    "all_to_all",
)


def _is_comm_kernel_name(name: str) -> bool:
    low = name.lower()
    return any(m in low for m in _COMM_KERNEL_MARKERS)


def _extract_comm_kernels(events: List[Dict[str, Any]], result: TraceLensAdapterResult) -> None:
    """Aggregate GPU collective communication kernels (NCCL/RCCL/custom all-reduce) on the primary rank."""
    by_name: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])  # [count, total_us]
    total_count = 0
    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        if str(ev.get("cat", "")).lower() != "kernel":
            continue
        dur = float(ev.get("dur", 0.0) or 0.0)
        if dur <= 0:
            continue
        name = str(ev.get("name", ""))
        if not name or not _is_comm_kernel_name(name):
            continue
        clean = _normalize_frame_name(name)
        entry = by_name[clean]
        entry[0] += 1.0
        entry[1] += dur
        total_count += 1

    if not by_name:
        return

    ranked = sorted(by_name.items(), key=lambda x: -x[1][1])[:10]
    result.total_comm_kernel_count = total_count
    result.top_comm_kernels = [
        KernelMatchStat(
            kernel_name=kname,
            count=int(cnt),
            total_us=tot,
            avg_us=(tot / cnt) if cnt > 0 else 0.0,
            exec_path="comm",
        )
        for kname, (cnt, tot) in ranked
    ]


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
        result.gpu_busy_intervals = all_gpu_intervals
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
                exec_path=_classify_compute_kernel_path(kn),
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
