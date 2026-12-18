"""Native multi-rank distributed analyzer (straggler detection, overlap, collective skew).

Provides fast, clock-offset-proof multi-rank GPU temporal breakdown, straggler
identification, comm-comp overlap, and collective skew analysis in pure Python.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..core.frames import normalize_frame_name
from ..core.intervals import merge_intervals
from ..core.kineto import GPU_CATS as _GPU_CATS, is_comm_kernel_name
from ..core.loader import load_raw_trace
from ..core.trace_index import TraceIndex, TraceSource, ensure_trace_index
from ..schema import KernelMatchStat, StragglerInfo

_STEP_RE = re.compile(r"ProfilerStep\s*#\s*(\d+)")


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


@dataclass
class DistributedResult:
    """Output of multi-rank straggler, comm-comp overlap, and collective skew analysis."""

    straggler_info: StragglerInfo = field(default_factory=StragglerInfo)
    temporal_by_rank: Dict[int, Dict[str, float]] = field(default_factory=dict)


def _summarize_rank_gpu(
    source: TraceSource,
) -> Tuple[Dict[str, float], Dict[str, List[float]], int]:
    """Single-pass GPU timeline + per-collective duration list + ProfilerStep count for one rank."""
    comp_iv: List[Tuple[float, float]] = []
    comm_iv: List[Tuple[float, float]] = []
    mem_iv: List[Tuple[float, float]] = []
    comm_durs_by_name: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    step_count = 0

    if isinstance(source, TraceIndex):
        step_count = len(source.capabilities.profiler_steps)
        for g in source.gpu_events:
            if g.dur <= 0:
                continue
            if g.is_comm:
                comm_iv.append((g.ts, g.end))
                comm_durs_by_name[normalize_frame_name(g.name)].append((g.ts, g.dur))
            elif g.cat in ("gpu_memcpy", "gpu_memset"):
                mem_iv.append((g.ts, g.end))
            else:
                comp_iv.append((g.ts, g.end))
    else:
        steps_seen = set()
        for ev in source:
            if not isinstance(ev, dict) or ev.get("ph") != "X":
                continue
            cat = str(ev.get("cat") or "").lower()
            name = str(ev.get("name") or "")
            if cat in ("user_annotation", "cpu_op") and name.startswith("ProfilerStep"):
                m = _STEP_RE.match(name)
                if m:
                    steps_seen.add(int(m.group(1)))
                continue
            if cat not in _GPU_CATS:
                continue
            dur = _safe_float(ev.get("dur"))
            if dur is None or dur <= 0.0:
                continue
            ts = _safe_float(ev.get("ts"))
            if ts is None:
                continue
            end = ts + dur
            if cat == "kernel" and is_comm_kernel_name(name):
                comm_iv.append((ts, end))
                comm_durs_by_name[normalize_frame_name(name)].append((ts, dur))
            elif cat in ("gpu_memcpy", "gpu_memset"):
                mem_iv.append((ts, end))
            else:
                comp_iv.append((ts, end))
        step_count = len(steps_seen)

    all_busy = merge_intervals(comp_iv + comm_iv + mem_iv)
    if not all_busy:
        return (
            {
                "total_us": 0.0,
                "compute_us": 0.0,
                "exposed_comm_us": 0.0,
                "overlapped_comm_us": 0.0,
                "idle_us": 0.0,
                "overlap_pct": 0.0,
            },
            {},
            step_count,
        )

    comp_m = merge_intervals(comp_iv)
    comm_m = merge_intervals(comm_iv)
    total_us = max(0.0, all_busy[-1][1] - all_busy[0][0])
    busy_us = sum(e - s for s, e in all_busy)
    comp_us = sum(e - s for s, e in comp_m)
    total_comm_us = sum(e - s for s, e in comm_m)
    comp_comm_union = sum(e - s for s, e in merge_intervals(comp_m + comm_m))
    exposed_comm_us = max(0.0, comp_comm_union - comp_us)
    overlapped_comm_us = max(0.0, total_comm_us - exposed_comm_us)
    overlap_pct = (overlapped_comm_us / total_comm_us * 100.0) if total_comm_us > 0 else 0.0

    ordered_durs: Dict[str, List[float]] = {
        cname: [d for _t, d in sorted(items, key=lambda x: x[0])]
        for cname, items in comm_durs_by_name.items()
    }
    return (
        {
            "total_us": total_us,
            "compute_us": comp_us,
            "exposed_comm_us": exposed_comm_us,
            "overlapped_comm_us": overlapped_comm_us,
            "idle_us": max(0.0, total_us - busy_us),
            "overlap_pct": round(overlap_pct, 2),
        },
        ordered_durs,
        step_count,
    )


def _align_collective_sequences(rank_lists: List[List[float]]) -> List[List[float]]:
    """Align per-rank collective sequences when async profiler start/stop adds 1..4 extra calls."""
    min_calls = min(len(lst) for lst in rank_lists)
    if min_calls == 0:
        return []
    # Reference: shortest sequence (first one if tied)
    ref = min(rank_lists, key=len)
    aligned: List[List[float]] = []
    for lst in rank_lists:
        slack = len(lst) - min_calls
        if slack == 0:
            aligned.append(lst)
            continue
        max_off = min(slack, 4)
        best_off = 0
        best_err = float("inf")
        for off in range(max_off + 1):
            err = sum(abs(lst[off + i] - ref[i]) for i in range(min_calls))
            if err < best_err:
                best_err = err
                best_off = off
        aligned.append(lst[best_off : best_off + min_calls])
    return aligned


def analyze_distributed(
    rank_files: Dict[int, str],
    preloaded_events: Optional[Dict[int, TraceSource]] = None,
) -> DistributedResult:
    """Analyze multi-rank stragglers, comm-comp overlap, and clock-offset-proof collective skew."""
    res = DistributedResult()
    if len(rank_files) <= 1:
        return res

    res.straggler_info.analyzed = True
    pre = preloaded_events or {}
    per_rank_comm_durs: Dict[int, Dict[str, List[float]]] = {}
    step_counts: List[int] = []

    for rank in sorted(rank_files.keys()):
        if rank in pre:
            events = pre[rank]
        else:
            raw = load_raw_trace(rank_files[rank])
            events = raw.get("traceEvents", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        tb, comm_durs, sc = _summarize_rank_gpu(events)
        if sc > 0:
            step_counts.append(sc)
        res.temporal_by_rank[rank] = tb
        res.straggler_info.per_rank_step_us[rank] = tb["total_us"]
        if tb["exposed_comm_us"] > 0 or tb["overlapped_comm_us"] > 0:
            res.straggler_info.comm_comp_overlap_pct_by_rank[rank] = tb["overlap_pct"]
        per_rank_comm_durs[rank] = comm_durs

    # 1. Straggler detection:
    # A straggler rank either does significantly more compute than peers OR spends
    # significantly less total collective time waiting at barriers while having elevated
    # non-comm time (compute + CPU/DataLoader idle).
    active_tbs = [tb for tb in res.temporal_by_rank.values() if tb["total_us"] > 0]
    if len(active_tbs) >= 2:
        med_comp = statistics.median(tb["compute_us"] for tb in active_tbs)
        med_total_comm = statistics.median(tb["exposed_comm_us"] + tb["overlapped_comm_us"] for tb in active_tbs)
        med_non_comm = statistics.median(tb["compute_us"] + tb["idle_us"] for tb in active_tbs)
        candidates: List[Tuple[float, int]] = []
        for rank, tb in res.temporal_by_rank.items():
            if tb["total_us"] <= 0:
                continue
            comp_excess = tb["compute_us"] - med_comp
            total_comm = tb["exposed_comm_us"] + tb["overlapped_comm_us"]
            non_comm_excess = (tb["compute_us"] + tb["idle_us"]) - med_non_comm
            is_slow_compute = med_comp > 0 and tb["compute_us"] >= med_comp * 1.10 and comp_excess >= 2_000.0
            is_late_barrier = (
                med_total_comm >= 5_000.0
                and total_comm <= med_total_comm * 0.70
                and non_comm_excess >= 2_000.0
            )
            if is_slow_compute or is_late_barrier:
                candidates.append((max(non_comm_excess, comp_excess), rank))
        candidates.sort(key=lambda x: -x[0])
        res.straggler_info.potential_straggler_ranks = [r for _, r in candidates]

    # 2. Clock-offset-proof collective skew (aligned for async start/stop, normalized per step)
    all_coll_names = set()
    for cmap in per_rank_comm_durs.values():
        all_coll_names.update(cmap.keys())

    step_divisor = max(1, int(statistics.median(step_counts))) if step_counts else 1
    worst_skew_us = 0.0
    worst_name: Optional[str] = None
    for cname in sorted(all_coll_names):
        rank_lists = [cmap[cname] for cmap in per_rank_comm_durs.values() if cname in cmap and cmap[cname]]
        if len(rank_lists) < 2:
            continue
        aligned = _align_collective_sequences(rank_lists)
        if not aligned:
            continue
        n_calls = len(aligned[0])
        skew_sum = 0.0
        for idx in range(n_calls):
            durs = [lst[idx] for lst in aligned]
            skew_sum += max(durs) - min(durs)
        per_step_skew = skew_sum / step_divisor
        if per_step_skew > worst_skew_us:
            worst_skew_us = per_step_skew
            worst_name = cname

    res.straggler_info.max_comm_skew_us = worst_skew_us
    res.straggler_info.worst_collective_name = worst_name
    return res


def extract_comm_kernels(source: TraceSource) -> Tuple[int, List[KernelMatchStat]]:
    """Aggregate GPU collective communication kernels on the analyzed rank."""
    idx = ensure_trace_index(source)
    by_name: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
    total_count = 0
    for g in idx.gpu_events:
        if not g.is_comm or g.dur <= 0 or not g.name:
            continue
        clean = normalize_frame_name(g.name)
        entry = by_name[clean]
        entry[0] += 1.0
        entry[1] += g.dur
        total_count += 1

    if not by_name:
        return 0, []

    ranked = sorted(by_name.items(), key=lambda x: -x[1][1])[:10]
    stats = [
        KernelMatchStat(
            kernel_name=kname,
            count=int(cnt),
            total_us=tot,
            avg_us=(tot / cnt) if cnt > 0 else 0.0,
            exec_path="comm",
        )
        for kname, (cnt, tot) in ranked
    ]
    return total_count, stats
