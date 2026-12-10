"""Native multi-rank distributed analyzer (straggler detection, overlap, collective skew).

Provides fast, clock-offset-proof multi-rank GPU temporal breakdown, straggler
identification, comm-comp overlap, and collective skew analysis in pure Python.
"""

from __future__ import annotations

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


@dataclass
class DistributedResult:
    """Output of multi-rank straggler, comm-comp overlap, and collective skew analysis."""

    straggler_info: StragglerInfo = field(default_factory=StragglerInfo)
    temporal_by_rank: Dict[int, Dict[str, float]] = field(default_factory=dict)


def _summarize_rank_gpu(
    source: TraceSource,
) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    """Single-pass GPU timeline + per-collective kernel duration list for one rank."""
    comp_iv: List[Tuple[float, float]] = []
    comm_iv: List[Tuple[float, float]] = []
    mem_iv: List[Tuple[float, float]] = []
    comm_durs_by_name: Dict[str, List[Tuple[float, float]]] = defaultdict(list)

    if isinstance(source, TraceIndex):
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
        for ev in source:
            if not isinstance(ev, dict) or ev.get("ph") != "X":
                continue
            cat = str(ev.get("cat", "")).lower()
            if cat not in _GPU_CATS:
                continue
            dur = float(ev.get("dur", 0.0) or 0.0)
            if dur <= 0:
                continue
            ts = float(ev.get("ts", 0.0) or 0.0)
            end = ts + dur
            name = str(ev.get("name", ""))
            if cat == "kernel" and is_comm_kernel_name(name):
                comm_iv.append((ts, end))
                comm_durs_by_name[normalize_frame_name(name)].append((ts, dur))
            elif cat in ("gpu_memcpy", "gpu_memset"):
                mem_iv.append((ts, end))
            else:
                comp_iv.append((ts, end))

    all_busy = merge_intervals(comp_iv + comm_iv + mem_iv)
    if not all_busy:
        return {"total_us": 0.0, "compute_us": 0.0, "exposed_comm_us": 0.0, "overlapped_comm_us": 0.0, "idle_us": 0.0, "overlap_pct": 0.0}, {}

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
    )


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

    for rank in sorted(rank_files.keys()):
        if rank in pre:
            events = pre[rank]
        else:
            raw = load_raw_trace(rank_files[rank])
            events = raw.get("traceEvents", [])
        tb, comm_durs = _summarize_rank_gpu(events)
        res.temporal_by_rank[rank] = tb
        res.straggler_info.per_rank_step_us[rank] = tb["total_us"]
        if tb["exposed_comm_us"] > 0 or tb["overlapped_comm_us"] > 0:
            res.straggler_info.comm_comp_overlap_pct_by_rank[rank] = tb["overlap_pct"]
        per_rank_comm_durs[rank] = comm_durs

    # 1. Straggler detection:
    # A straggler rank either does significantly more compute than peers OR spends
    # significantly less time waiting inside collectives (arrives late to barriers).
    comp_vals = [tb["compute_us"] for tb in res.temporal_by_rank.values() if tb["total_us"] > 0]
    comm_vals = [tb["exposed_comm_us"] for tb in res.temporal_by_rank.values() if tb["total_us"] > 0]
    if len(comp_vals) >= 2:
        med_comp = statistics.median(comp_vals)
        med_comm = statistics.median(comm_vals) if comm_vals else 0.0
        candidates: List[Tuple[float, int]] = []
        for rank, tb in res.temporal_by_rank.items():
            if tb["total_us"] <= 0:
                continue
            comp_excess = tb["compute_us"] - med_comp
            is_slow_compute = med_comp > 0 and tb["compute_us"] >= med_comp * 1.10 and comp_excess >= 2_000.0
            is_late_barrier = med_comm >= 5_000.0 and tb["exposed_comm_us"] <= med_comm * 0.70 and comp_excess >= 0.0
            if is_slow_compute or is_late_barrier:
                candidates.append((tb["compute_us"], rank))
        candidates.sort(key=lambda x: -x[0])
        res.straggler_info.potential_straggler_ranks = [r for _, r in candidates]

    # 2. Clock-offset-proof collective skew:
    # At each aligned collective barrier across ranks, fast ranks wait inside the collective
    # kernel while the straggler finishes compute, so (max_dur - min_dur) directly measures skew.
    all_coll_names = set()
    for cmap in per_rank_comm_durs.values():
        all_coll_names.update(cmap.keys())

    worst_skew_us = 0.0
    worst_name: Optional[str] = None
    for cname in sorted(all_coll_names):
        rank_lists = [cmap[cname] for cmap in per_rank_comm_durs.values() if cname in cmap and cmap[cname]]
        if len(rank_lists) < 2:
            continue
        min_calls = min(len(lst) for lst in rank_lists)
        skew_sum = 0.0
        for idx in range(min_calls):
            durs = [lst[idx] for lst in rank_lists]
            skew_sum += max(durs) - min(durs)
        if skew_sum > worst_skew_us:
            worst_skew_us = skew_sum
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
