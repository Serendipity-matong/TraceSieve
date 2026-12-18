"""Native O(E log E) CPU-op -> Runtime -> GPU-kernel tree and call-site aggregator.

Replaces external Trace2Tree / kernel-launcher aggregation with a standalone
per-thread sweep-line that:
1. Assigns every GPU kernel launch to its *innermost* enclosing `cpu_op`
   (preventing parent/child op double-counting such as `aten::linear` + `aten::mm`).
2. Resolves `nn.Module -> file.py(line): func` Python call sites cleanly.
3. Aggregates shapes (`Input Dims`), per-kernel breakdowns, and GPU event spans.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..core.frames import is_wrapper_frame, normalize_frame_name
from ..core.kineto import classify_compute_kernel_path, infer_bound_type, is_launch_runtime_name
from ..core.trace_index import TraceSource, ensure_trace_index
from ..schema import KernelMatchStat, OpAggregateRecord


@dataclass
class OpTreeResult:
    """Output of the native op-to-kernel tree builder for a single rank."""

    op_aggregates: List[OpAggregateRecord] = field(default_factory=list)
    op_gpu_events: Dict[Tuple[str, str], List[Tuple[float, float, int]]] = field(default_factory=dict)


def _pick_call_site_from_active(
    active_frames: List[Tuple[float, float, float, str, bool, bool]],
    end: float,
) -> str:
    """Pick `nn.Module -> innermost_user_frame` from an active sweep-line stack.

    Each stack tuple is `(ts, end, dur, clean_name, is_wrapper, is_module)`.
    """
    innermost_py: Optional[Tuple[float, str]] = None
    enclosing_mod: Optional[Tuple[float, str]] = None
    fallback: Optional[Tuple[float, str]] = None

    for _ts, fend, fdur, clean_name, is_wrap, is_mod in active_frames:
        if fend < end - 1.0:
            continue
        if is_wrap:
            if fallback is None or fdur < fallback[0]:
                fallback = (fdur, clean_name)
        elif is_mod:
            if enclosing_mod is None or fdur < enclosing_mod[0]:
                enclosing_mod = (fdur, clean_name)
        else:
            if innermost_py is None or fdur < innermost_py[0]:
                innermost_py = (fdur, clean_name)

    if enclosing_mod and innermost_py:
        return f"{enclosing_mod[1]} -> {innermost_py[1]}"
    if innermost_py:
        return innermost_py[1]
    if enclosing_mod:
        return enclosing_mod[1]
    if fallback:
        return fallback[1]
    return "<top-level>"


def _resolve_call_sites_sweep(
    targets: List[Tuple[Any, Any, float, float, int]],
    py_frames_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, float, str, bool, bool]]],
) -> Dict[int, str]:
    """Resolve `nn.Module -> file.py(line): fn` call sites for target events in O((N + P) log(N + P))."""
    call_sites: Dict[int, str] = {}
    if not targets or not py_frames_by_thread:
        return call_sites

    targets_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, int]]] = defaultdict(list)
    for pid, tid, ts, end, target_id in targets:
        targets_by_thread[(pid, tid)].append((ts, end, target_id))

    for tkey, t_list in targets_by_thread.items():
        p_list = py_frames_by_thread.get(tkey)
        if not p_list:
            continue
        p_list.sort(key=lambda x: (x[0], -x[2]))
        t_list.sort(key=lambda x: x[0])

        active: List[Tuple[float, float, float, str, bool, bool]] = []
        pi = 0
        np = len(p_list)
        for ts, end, target_id in t_list:
            while pi < np and p_list[pi][0] <= ts + 1.0:
                if p_list[pi][1] >= ts - 1.0:
                    active.append(p_list[pi])
                pi += 1
            if active:
                active = [pf for pf in active if pf[1] >= ts - 1.0]
            if active:
                call_sites[target_id] = _pick_call_site_from_active(active, end)

    return call_sites


def build_op_tree(source: TraceSource) -> OpTreeResult:
    """Build native `(op_name, call_site)` GPU kernel aggregates from a `TraceIndex` or raw events."""
    idx = ensure_trace_index(source)

    gpu_by_corr: Dict[int, List[Tuple[int, float, float, int, str]]] = defaultdict(list)
    gpu_by_ext: Dict[int, List[Tuple[int, float, float, int, str]]] = defaultdict(list)
    for g_idx, g in enumerate(idx.gpu_events):
        # Keep `corr` strictly in the runtime correlation namespace (never alias `ext_id` into `corr`)
        rec = (g_idx, g.ts, g.dur, g.corr if g.corr > 0 else 0, g.name)
        if g.corr > 0:
            gpu_by_corr[g.corr].append(rec)
        if g.ext_id > 0:
            gpu_by_ext[g.ext_id].append(rec)

    if not gpu_by_corr and not gpu_by_ext:
        return OpTreeResult()

    # Deduplicate runtime launches per correlation ID (prefer non-driver launch calls)
    best_rt_by_corr: Dict[int, Tuple[int, str, str, float, float, float, str]] = {}
    for rt in idx.runtime_events:
        if rt.corr <= 0 or rt.corr not in gpu_by_corr:
            continue
        is_driver = rt.cat == "cuda_driver"
        is_launch = is_launch_runtime_name(rt.name)
        prio = (2 if not is_driver else 0) + (1 if is_launch else 0)
        prev = best_rt_by_corr.get(rt.corr)
        if prev is None or prio > prev[0]:
            best_rt_by_corr[rt.corr] = (prio, rt.pid, rt.tid, rt.ts, rt.end, rt.dur, rt.name)

    rt_launches_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, float, str, int]]] = defaultdict(list)
    for corr, (_prio, pid, tid, ts, end, dur, name) in best_rt_by_corr.items():
        rt_launches_by_thread[(pid, tid)].append((ts, end, dur, name, corr))

    cpu_ops = [
        (op.pid, op.tid, op.ts, op.end, op.dur, op.name, op.shape_str, op.ext_id)
        for op in idx.cpu_ops
    ]

    py_frames_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, float, str, bool, bool]]] = defaultdict(list)
    for sp in idx.host_spans:
        if sp.cat not in ("python_function", "user_annotation"):
            continue
        if sp.cat == "python_function" or sp.name.startswith("nn.Module:") or "loss" in sp.name.lower():
            clean_name = normalize_frame_name(sp.name)
            if clean_name and not clean_name.startswith("ProfilerStep"):
                py_frames_by_thread[(sp.pid, sp.tid)].append(
                    (
                        sp.ts,
                        sp.end,
                        sp.dur,
                        clean_name,
                        is_wrapper_frame(clean_name),
                        clean_name.startswith("nn.Module:"),
                    )
                )

    # 1. Assign each runtime launch (that produced GPU work) to its INNERMOST enclosing cpu_op
    ops_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, float, int]]] = defaultdict(list)
    for op_idx, (pid, tid, ts, end, dur, _name, _sh, _ext) in enumerate(cpu_ops):
        ops_by_thread[(pid, tid)].append((ts, end, dur, op_idx))

    op_matched_gpu: Dict[int, List[Tuple[int, float, float, int, str]]] = defaultdict(list)
    assigned_corrs: set[int] = set()
    assigned_gpu_idxs: set[int] = set()
    # Runtime launches with no enclosing cpu_op (e.g., GPU-only traces or raw driver launches)
    orphan_launches: List[Tuple[Any, Any, float, float, float, str, int]] = []

    for tkey, launches in rt_launches_by_thread.items():
        valid_launches = [l for l in launches if l[4] in gpu_by_corr]
        if not valid_launches:
            continue
        valid_launches.sort(key=lambda x: x[0])
        t_ops = ops_by_thread.get(tkey)
        if not t_ops:
            for rts, rend, rdur, rname, corr in valid_launches:
                if corr in assigned_corrs:
                    continue
                orphan_launches.append((tkey[0], tkey[1], rts, rend, rdur, rname, corr))
                assigned_corrs.add(corr)
                assigned_gpu_idxs.update(r[0] for r in gpu_by_corr[corr])
            continue

        t_ops.sort(key=lambda x: (x[0], -x[2]))
        active_ops: List[Tuple[float, float, float, int]] = []
        oi = 0
        n_ops = len(t_ops)

        for rts, rend, rdur, rname, corr in valid_launches:
            if corr in assigned_corrs:
                continue
            while oi < n_ops and t_ops[oi][0] <= rts + 0.5:
                if t_ops[oi][1] >= rts - 0.5:
                    active_ops.append(t_ops[oi])
                oi += 1
            if active_ops:
                active_ops = [op for op in active_ops if op[1] >= rts - 0.5]

            # Innermost enclosing cpu_op (prefer strict containment of [rts, rend], then +-0.5us tolerance)
            strict_enclosing = [op for op in active_ops if op[0] <= rts and op[1] >= rend]
            candidates = strict_enclosing or [op for op in active_ops if op[1] >= rend - 0.5]
            if candidates:
                innermost = min(candidates, key=lambda x: x[2])
                op_matched_gpu[innermost[3]].extend(gpu_by_corr[corr])
                assigned_corrs.add(corr)
                assigned_gpu_idxs.update(r[0] for r in gpu_by_corr[corr])
            else:
                orphan_launches.append((tkey[0], tkey[1], rts, rend, rdur, rname, corr))
                assigned_corrs.add(corr)
                assigned_gpu_idxs.update(r[0] for r in gpu_by_corr[corr])

    # 2. Fallback External-id link for traces without cuda_runtime launch events
    if gpu_by_ext:
        ops_by_ext: Dict[int, List[int]] = defaultdict(list)
        for op_idx, (_pid, _tid, _ts, _end, _dur, _name, _sh, ext_id) in enumerate(cpu_ops):
            if ext_id > 0:
                ops_by_ext[ext_id].append(op_idx)
        for ext_id, gpu_recs in gpu_by_ext.items():
            # Deduplicate by GpuEvent index (never mix External id with runtime correlation IDs)
            unlinked = [g for g in gpu_recs if g[0] not in assigned_gpu_idxs]
            if not unlinked:
                continue
            cand_ops = ops_by_ext.get(ext_id)
            if not cand_ops:
                continue
            # Assign to innermost (shortest-duration) cpu_op sharing this External id
            best_op_idx = min(cand_ops, key=lambda i: cpu_ops[i][4])
            op_matched_gpu[best_op_idx].extend(unlinked)
            assigned_gpu_idxs.update(g[0] for g in unlinked)

    # 3. Resolve Python/nn.Module call sites only for ops & orphan launches that actually ran GPU kernels
    targets: List[Tuple[Any, Any, float, float, int]] = []
    for op_idx in op_matched_gpu:
        pid, tid, ts, end, _dur, _name, _sh, _ext = cpu_ops[op_idx]
        targets.append((pid, tid, ts, end, op_idx))

    orphan_base_id = len(cpu_ops)
    for o_i, (pid, tid, rts, rend, _rdur, _rname, _corr) in enumerate(orphan_launches):
        targets.append((pid, tid, rts, rend, orphan_base_id + o_i))

    call_sites = _resolve_call_sites_sweep(targets, py_frames_by_thread)

    # 4. Group by (op_name, call_site) and build OpAggregateRecord entries
    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _accumulate(
        op_name: str,
        call_site: str,
        cpu_dur: float,
        shape_str: str,
        gpu_recs: List[Tuple[int, float, float, int, str]],
    ) -> None:
        key = (op_name, call_site)
        g = grouped.get(key)
        if g is None:
            g = {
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
            grouped[key] = g

        g["call_count"] += 1
        if shape_str:
            g["shapes"].add(shape_str)
        g["total_cpu_us"] += cpu_dur
        for _g_idx, gts, gdur, corr, gname in gpu_recs:
            g["total_gpu_us"] += gdur
            g["total_kernel_launches"] += 1
            g["gpu_events"].append((gts, gdur, corr))
            if gname:
                kstat = g["kernel_stats"][gname]
                kstat[0] += 1
                kstat[1] += gdur
                if len(g["sample_kernels"]) < 3:
                    g["sample_kernels"].add(gname[:80])

    for op_idx, gpu_recs in op_matched_gpu.items():
        _pid, _tid, _ts, _end, dur, op_name, shape_str, _ext = cpu_ops[op_idx]
        _accumulate(op_name, call_sites.get(op_idx, "<top-level>"), dur, shape_str, gpu_recs)

    for o_i, (_pid, _tid, _rts, _rend, rdur, rname, corr) in enumerate(orphan_launches):
        _accumulate(rname, call_sites.get(orphan_base_id + o_i, "<top-level>"), rdur, "", gpu_by_corr[corr])

    res = OpTreeResult()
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
        res.op_aggregates.append(
            OpAggregateRecord(
                op_name=g["op_name"],
                call_site=g["call_site"],
                call_count=count,
                unique_shape_count=len(shapes_sorted),
                sample_shapes=shapes_sorted[:6],
                total_cpu_us=g["total_cpu_us"],
                total_gpu_us=g["total_gpu_us"],
                mean_gpu_us=(g["total_gpu_us"] / count) if count > 0 else 0.0,
                total_kernel_launches=g["total_kernel_launches"],
                bound_type=g["bound_type"],
                sample_kernels=sorted(g["sample_kernels"]),
                kernel_breakdown=k_breakdown,
            )
        )
        res.op_gpu_events[key] = g["gpu_events"]

    return res
