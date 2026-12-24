"""Native O(E log E) GPU timeline breakdown and fine-grained idle-gap attribution.

Implements a standalone pure-Python sweep-line analyzer that computes:
1. Exact GPU interval breakdown (`compute`, `exposed_comm`, `overlapped_comm`,
   `memory`, `true_idle`) for both CUDA and ROCm/HIP traces.
2. Fine-grained idle-gap attribution distinguishing:
   - `UNEXPLAINED_GPU_WAIT` (queued GPU stream waits with high `submit_latency_us`
     and `cudaStreamWaitEvent`/`hipStreamWaitEvent`),
   - `sync_drain` (explicit syncs, allocator frees, and timing-gated blocking memcpys),
   - `CPU_OP_DOMINATED` / `RUNTIME_DOMINATED` / `LAUNCH_DOMINATED` host starvation.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..core.frames import dedup_frames, is_wrapper_frame, normalize_frame_name
from ..core.intervals import merge_intervals
from ..core.kineto import (
    EXPLICIT_SYNC_NAMES as _EXPLICIT_SYNC_NAMES,
    STREAM_WAIT_NAMES as _STREAM_WAIT_NAMES,
    SYNC_CALL_NAMES,
    TIMING_GATED_MEMCPY_NAMES as _TIMING_GATED_MEMCPY_NAMES,
    is_launch_api_name as _is_launch_api,
)
from ..core.trace_index import CpuOpEvent, HostSpanEvent, RuntimeEvent, TraceSource, ensure_trace_index
from ..schema import IdleGapRecord, StepSummary


@dataclass
class TimelineResult:
    """Output of the native GPU timeline and idle-gap analyzer for a single rank."""

    step_summary: StepSummary = field(default_factory=StepSummary)
    gpu_busy_intervals: List[Tuple[float, float]] = field(default_factory=list)
    idle_gaps: List[IdleGapRecord] = field(default_factory=list)


def _prepare_py_frames(
    host_spans: List[HostSpanEvent],
) -> List[Tuple[str, str, float, float, float, str, bool]]:
    prepared: List[Tuple[str, str, float, float, float, str, bool]] = []
    for sp in host_spans:
        if sp.cat not in ("python_function", "user_annotation"):
            continue
        clean_name = normalize_frame_name(sp.name)
        if not clean_name or clean_name.startswith("ProfilerStep"):
            continue
        prepared.append((sp.pid, sp.tid, sp.ts, sp.end, sp.dur, clean_name, is_wrapper_frame(clean_name)))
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


def _pick_gap_call_site(
    active_py: List[Tuple[float, float, float, str, bool, bool]],
    start: float,
    end: float,
) -> str:
    """Pick the most specific host span explaining an idle gap `[start, end]`.

    Prefers spans from the main process (`is_main_pid=True`) that occupy at least
    30% of the gap (catching dominant inner calls like `scipy.zoom`, `gloo:all_reduce`,
    Triton compile, or `gc.collect`), falling back to strictly enclosing spans.
    """
    dur = max(1.0, end - start)
    main_spans = [pf for pf in active_py if pf[5]]
    pool = main_spans if main_spans else active_py

    dom_matches: List[Tuple[float, float, str]] = []
    enc_matches: List[Tuple[float, str]] = []
    fallback: Optional[Tuple[float, str]] = None
    for pts, pend, pdur, clean_name, is_wrap, _is_main in pool:
        ov = min(pend, end) - max(pts, start)
        if ov <= 0.0:
            continue
        is_dom = ov >= 0.30 * dur
        is_enc = pts <= start + 1.0 and pend >= end - 1.0
        if is_wrap:
            if (is_dom or is_enc) and (fallback is None or pdur < fallback[0]):
                fallback = (pdur, clean_name)
            continue
        if is_dom:
            dom_matches.append((pdur, -ov, clean_name))
        if is_enc:
            enc_matches.append((pdur, clean_name))

    if dom_matches:
        dom_matches.sort(key=lambda x: (x[0], x[1]))
        picked = dedup_frames([m[2] for m in dom_matches])[:2]
        return " -> ".join(reversed(picked))
    if enc_matches:
        enc_matches.sort(key=lambda x: x[0])
        picked = dedup_frames([m[1] for m in enc_matches])[:2]
        return " -> ".join(reversed(picked))
    return fallback[1] if fallback else "<top-level>"


def _pick_gap_cpu_op(
    active_ops: List[Tuple[float, float, float, str]],
    start: float,
    end: float,
) -> Optional[str]:
    """Pick the most specific `cpu_op` that meaningfully overlaps `[start, end]`."""
    if not active_ops:
        return None
    dur = max(1.0, end - start)
    dom: List[Tuple[float, float, str]] = []
    best_any: Optional[Tuple[float, float, str]] = None
    for ots, oend, odur, oname in active_ops:
        ov = min(oend, end) - max(ots, start)
        if ov <= 0.0:
            continue
        if ov >= 0.25 * dur:
            dom.append((odur, -ov, oname))
        if best_any is None or ov > best_any[0]:
            best_any = (ov, odur, oname)
    if dom:
        dom.sort(key=lambda x: (x[0], x[1]))
        return dom[0][2]
    if best_any is not None and (best_any[0] >= 0.10 * dur or dur <= 500.0):
        return best_any[2]
    return None


def _resolve_enclosing_py_sweep(
    targets: List[RuntimeEvent],
    prepared_py: List[Tuple[str, str, float, float, float, str, bool]],
) -> List[str]:
    results = ["<top-level>"] * len(targets)
    if not targets or not prepared_py:
        return results

    py_by_thread: Dict[Tuple[str, str], List[Tuple[float, float, float, str, bool]]] = defaultdict(list)
    for pid, tid, pts, pend, pdur, clean_name, is_wrap in prepared_py:
        py_by_thread[(pid, tid)].append((pts, pend, pdur, clean_name, is_wrap))

    targets_by_thread: Dict[Tuple[str, str], List[Tuple[float, float, int]]] = defaultdict(list)
    for idx, ev in enumerate(targets):
        targets_by_thread[(ev.pid, ev.tid)].append((ev.ts, ev.end, idx))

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
    targets: List[RuntimeEvent],
    cpu_ops: List[CpuOpEvent],
) -> List[Optional[str]]:
    results: List[Optional[str]] = [None] * len(targets)
    if not targets or not cpu_ops:
        return results

    ops_by_thread: Dict[Tuple[str, str], List[Tuple[float, float, float, str]]] = defaultdict(list)
    for op in cpu_ops:
        ops_by_thread[(op.pid, op.tid)].append((op.ts, op.end, op.dur, op.name))

    targets_by_thread: Dict[Tuple[str, str], List[Tuple[float, float, int]]] = defaultdict(list)
    for idx, ev in enumerate(targets):
        targets_by_thread[(ev.pid, ev.tid)].append((ev.ts, ev.end, idx))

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
    source: TraceSource,
    dataloader_intervals: Optional[List[Tuple[float, float]]] = None,
    rank: int = 0,
) -> TimelineResult:
    """Compute GPU timeline summary and fine-grained idle gap attribution in O(E log E)."""
    idx = ensure_trace_index(source)
    res = TimelineResult(step_summary=StepSummary(rank=rank))

    gpu_comp_intervals: List[Tuple[float, float]] = []
    gpu_comm_intervals: List[Tuple[float, float]] = []
    gpu_mem_intervals: List[Tuple[float, float]] = []
    gpu_start_corrs: List[Tuple[float, int]] = []

    for g in idx.gpu_events:
        if g.dur <= 0:
            continue
        # Strictly stay in the runtime correlation namespace (never alias `ext_id` into `corr`)
        if g.corr > 0:
            gpu_start_corrs.append((g.ts, g.corr))
        if g.is_comm:
            gpu_comm_intervals.append((g.ts, g.end))
        elif g.cat in ("gpu_memcpy", "gpu_memset"):
            gpu_mem_intervals.append((g.ts, g.end))
        else:
            gpu_comp_intervals.append((g.ts, g.end))

    sync_events: List[RuntimeEvent] = []
    wait_rt_events: List[Tuple[float, float, str]] = []
    other_rt_events: List[Tuple[float, float, str]] = []
    for rt in idx.runtime_events:
        if rt.name in SYNC_CALL_NAMES:
            sync_events.append(rt)
        elif rt.name in _STREAM_WAIT_NAMES:
            wait_rt_events.append((rt.ts, rt.end, rt.name))
        elif rt.dur > 0 and not _is_launch_api(rt.name):
            other_rt_events.append((rt.ts, rt.end, rt.name))

    all_gpu_intervals = merge_intervals(gpu_comp_intervals + gpu_comm_intervals + gpu_mem_intervals)
    if not all_gpu_intervals:
        return res

    comp_merged = merge_intervals(gpu_comp_intervals)
    comm_merged = merge_intervals(gpu_comm_intervals)

    res.gpu_busy_intervals = all_gpu_intervals
    win_start = all_gpu_intervals[0][0]
    win_end = all_gpu_intervals[-1][1]
    if dataloader_intervals:
        win_start = min(win_start, min(s for s, _ in dataloader_intervals))
        win_end = max(win_end, max(e for _, e in dataloader_intervals))

    # Extend `win_end` to capture trailing host work (e.g. end-of-step Python GC or
    # CPU post-processing) running inside the final ProfilerStep after the last GPU op.
    last_gpu_end = all_gpu_intervals[-1][1]
    trailing_step_start: Optional[float] = None
    trailing_step_end = win_end
    for sp in idx.host_spans:
        if sp.cat == "user_annotation" and sp.name.startswith("ProfilerStep"):
            if (idx.main_pid is None or sp.pid == idx.main_pid) and sp.ts <= last_gpu_end < sp.end:
                if sp.end > trailing_step_end:
                    trailing_step_start = sp.ts
                    trailing_step_end = sp.end
    for op in idx.cpu_ops:
        if op.name.startswith("ProfilerStep"):
            if (idx.main_pid is None or op.pid == idx.main_pid) and op.ts <= last_gpu_end < op.end:
                if op.end > trailing_step_end:
                    trailing_step_start = op.ts
                    trailing_step_end = op.end
    if trailing_step_start is not None and trailing_step_end > win_end + 5.0:
        active_tail_end = win_end
        for sp in idx.host_spans:
            if sp.name.startswith("ProfilerStep"):
                continue
            if idx.main_pid is not None and sp.pid != idx.main_pid:
                continue
            # Ignore outer frames wrapping the entire ProfilerStep (e.g. main()/train_loop())
            if sp.ts < trailing_step_start - 1.0:
                continue
            if sp.ts <= trailing_step_start + 1.0 and sp.end >= trailing_step_end - 1.0:
                continue
            if sp.ts < trailing_step_end and sp.end > win_end + 5.0:
                cand = min(sp.end, trailing_step_end)
                if cand > active_tail_end:
                    active_tail_end = cand
        for op in idx.cpu_ops:
            if op.name.startswith("ProfilerStep"):
                continue
            if idx.main_pid is not None and op.pid != idx.main_pid:
                continue
            if op.ts < trailing_step_start - 1.0:
                continue
            if op.ts <= trailing_step_start + 1.0 and op.end >= trailing_step_end - 1.0:
                continue
            if op.ts < trailing_step_end and op.end > win_end + 5.0:
                cand = min(op.end, trailing_step_end)
                if cand > active_tail_end:
                    active_tail_end = cand
        win_end = max(win_end, active_tail_end)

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
            all_gpu_intervals,
            gpu_start_corrs,
            idx.runtime_by_corr,
            sync_events,
            wait_rt_events,
            other_rt_events,
            idx.cpu_ops,
            idx.host_spans,
            main_pid=idx.main_pid,
        )
    return res


def _classify_gaps_sweep(
    raw_gaps: List[Tuple[int, float, float]],
    gpu_busy_intervals: List[Tuple[float, float]],
    gpu_start_corrs: List[Tuple[float, int]],
    runtime_by_corr: Dict[int, Tuple[float, float, str]],
    sync_events: List[RuntimeEvent],
    wait_rt_events: List[Tuple[float, float, str]],
    other_rt_events: List[Tuple[float, float, str]],
    cpu_ops: List[CpuOpEvent],
    host_spans: List[HostSpanEvent],
    main_pid: Optional[str] = None,
) -> List[IdleGapRecord]:
    """Classify all sorted, non-overlapping GPU idle gaps in O(G + E log E)."""
    prepared_py = _prepare_py_frames(host_spans)
    sync_py = _resolve_enclosing_py_sweep(sync_events, prepared_py)
    sync_op = _resolve_overlapping_ops_sweep(sync_events, cpu_ops)

    sorted_sync = sorted(
        (
            (se.ts, se.end, se.name, sync_op[i], sync_py[i])
            for i, se in enumerate(sync_events)
        ),
        key=lambda x: x[0],
    )
    sorted_py = sorted(
        (
            (pts, pend, pdur, clean_name, is_wrap, (main_pid is None or pid == main_pid))
            for pid, _tid, pts, pend, pdur, clean_name, is_wrap in prepared_py
        ),
        key=lambda x: (x[0], -x[2]),
    )
    sorted_ops = sorted(
        ((op.ts, op.end, op.dur, op.name) for op in cpu_ops),
        key=lambda x: x[0],
    )
    sorted_gpu_starts = sorted(gpu_start_corrs, key=lambda x: x[0])
    sorted_wait_rt = sorted(wait_rt_events, key=lambda x: x[0])
    wait_rt_starts = [w[0] for w in sorted_wait_rt]
    sorted_other_rt = sorted(other_rt_events, key=lambda x: x[0])
    busy_ends = [b[1] for b in gpu_busy_intervals]

    active_sync: List[Tuple[float, float, str, Optional[str], str]] = []
    active_py: List[Tuple[float, float, float, str, bool, bool]] = []
    active_ops: List[Tuple[float, float, float, str]] = []
    active_other_rt: List[Tuple[float, float, str]] = []
    si = pi = ci = gi = ri = 0
    ns, np, nc = len(sorted_sync), len(sorted_py), len(sorted_ops)
    ng, nr = len(sorted_gpu_starts), len(sorted_other_rt)

    records: List[IdleGapRecord] = []
    for gap_id, start, end in raw_gaps:
        dur = end - start

        # Locate the launch of a GPU event starting at `end` (scan all concurrent hits within tolerance)
        while gi < ng and sorted_gpu_starts[gi][0] < end - 1.0:
            gi += 1
        next_launch: Optional[Tuple[float, float, str]] = None
        gj = gi
        while gj < ng and sorted_gpu_starts[gj][0] <= end + 2.0:
            cand_launch = runtime_by_corr.get(sorted_gpu_starts[gj][1])
            if cand_launch is not None:
                next_launch = cand_launch
                break
            gj += 1

        while si < ns and sorted_sync[si][0] < end:
            if sorted_sync[si][1] >= start - 50.0:
                active_sync.append(sorted_sync[si])
            si += 1
        if active_sync:
            active_sync = [se for se in active_sync if se[1] >= start - 50.0]

        while pi < np and sorted_py[pi][0] < end:
            if sorted_py[pi][1] > start:
                active_py.append(sorted_py[pi])
            pi += 1
        if active_py:
            active_py = [pf for pf in active_py if pf[1] > start]

        while ci < nc and sorted_ops[ci][0] <= end:
            if sorted_ops[ci][1] >= start:
                active_ops.append(sorted_ops[ci])
            ci += 1
        if active_ops:
            active_ops = [op for op in active_ops if op[1] >= start]

        while ri < nr and sorted_other_rt[ri][0] <= end:
            if sorted_other_rt[ri][1] >= start:
                active_other_rt.append(sorted_other_rt[ri])
            ri += 1
        if active_other_rt:
            active_other_rt = [r for r in active_other_rt if r[1] >= start]

        covering_py = _pick_gap_call_site(active_py, start, end) if active_py else "<top-level>"
        covering_op = _pick_gap_cpu_op(active_ops, start, end)

        # Case A: Queued GPU stream wait — host already enqueued the next kernel,
        # so the GPU stalled on an upstream stream/event dependency (`submit_latency` dominates).
        submit_latency_us = 0.0
        if next_launch is not None:
            l_ts, l_end, _l_name = next_launch
            submit_latency_us = max(0.0, end - l_end)
            if dur >= 50.0 and submit_latency_us >= 0.50 * dur:
                # Binary-search for a StreamWaitEvent submitted near/before the launch (even if queued >200us ahead)
                wait_rt_name: Optional[str] = None
                w_idx = bisect_right(wait_rt_starts, l_ts + 50.0) - 1
                if w_idx >= 0 and sorted_wait_rt[w_idx][1] >= l_ts - 5_000.0:
                    wait_rt_name = sorted_wait_rt[w_idx][2]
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
        # Find the immediately preceding GPU busy interval (if any) to prevent sync bleed across kernels
        prev_busy_start: Optional[float] = None
        b_idx = bisect_right(busy_ends, start + 1e-6) - 1
        if b_idx >= 0 and gpu_busy_intervals[b_idx][1] <= start + 1e-6:
            prev_busy_start = gpu_busy_intervals[b_idx][0]

        matched_sync = None
        for se in active_sync:
            if se[0] >= end:
                continue
            if se[1] <= start and prev_busy_start is not None and prev_busy_start >= se[1]:
                # An entire GPU busy interval ran after this sync finished -> cannot blame this later gap
                continue
            ov = max(0.0, min(se[1], end) - max(se[0], start))
            if se[2] in _TIMING_GATED_MEMCPY_NAMES:
                se_dur = se[1] - se[0]
                if se_dur < 50.0 or ov < 0.30 * dur:
                    continue
            elif dur > 5_000.0 and ov < 0.25 * dur:
                # A brief sync finishing right before a long (>5ms) host CPU stall
                # (e.g. scipy preprocessing, Gloo sync, DataLoader sleep) did not cause
                # the entire multi-millisecond stall after it returned.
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
