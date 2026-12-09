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
from ..extractors.common import classify_compute_kernel_path, format_shape, infer_bound_type
from ..schema import KernelMatchStat, OpAggregateRecord

_RUNTIME_CATS = frozenset({"cuda_runtime", "cuda_driver", "hip_runtime"})
_GPU_CATS = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})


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


def build_op_tree(events: List[Dict[str, Any]]) -> OpTreeResult:
    """Build native `(op_name, call_site)` GPU kernel aggregates from raw Kineto trace events."""
    gpu_by_corr: Dict[int, List[Tuple[float, float, int, str]]] = defaultdict(list)
    gpu_by_ext: Dict[int, List[Tuple[float, float, int, str]]] = defaultdict(list)
    # Runtime launches: (pid, tid, ts, end, dur, name, corr)
    rt_launches_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, float, str, int]]] = defaultdict(list)
    # CPU ops: (pid, tid, ts, end, dur, name, shape_str, ext_id)
    cpu_ops: List[Tuple[Any, Any, float, float, float, str, str, int]] = []
    # Python / module frames by thread: (ts, end, dur, clean_name, is_wrapper, is_module)
    py_frames_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, float, str, bool, bool]]] = defaultdict(list)

    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        dur = float(ev.get("dur", 0.0) or 0.0)
        if dur < 0:
            continue
        ts = float(ev.get("ts", 0.0) or 0.0)
        end = ts + dur
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        args = ev.get("args") or {}

        if cat in _GPU_CATS:
            corr = int(args.get("correlation", -1) or -1)
            ext_id = int(args.get("External id", -1) or -1)
            rec = (ts, dur, corr if corr > 0 else ext_id, name)
            if corr > 0:
                gpu_by_corr[corr].append(rec)
            if ext_id > 0:
                gpu_by_ext[ext_id].append(rec)
        elif cat in _RUNTIME_CATS:
            corr = int(args.get("correlation", args.get("External id", -1)) or -1)
            if corr > 0:
                rt_launches_by_thread[(ev.get("pid"), ev.get("tid"))].append((ts, end, dur, name, corr))
        elif cat == "cpu_op":
            shape_str = format_shape(args.get("Input Dims"))
            ext_id = int(args.get("External id", -1) or -1)
            cpu_ops.append((ev.get("pid"), ev.get("tid"), ts, end, dur, name, shape_str, ext_id))
        elif cat in ("python_function", "user_annotation"):
            if cat == "python_function" or name.startswith("nn.Module:") or "loss" in name.lower():
                clean_name = normalize_frame_name(name)
                if clean_name and not clean_name.startswith("ProfilerStep"):
                    py_frames_by_thread[(ev.get("pid"), ev.get("tid"))].append(
                        (
                            ts,
                            end,
                            dur,
                            clean_name,
                            is_wrapper_frame(clean_name),
                            clean_name.startswith("nn.Module:"),
                        )
                    )

    if not gpu_by_corr and not gpu_by_ext:
        return OpTreeResult()

    # 1. Assign each runtime launch (that produced GPU work) to its INNERMOST enclosing cpu_op
    ops_by_thread: Dict[Tuple[Any, Any], List[Tuple[float, float, float, int]]] = defaultdict(list)
    for op_idx, (pid, tid, ts, end, dur, _name, _sh, _ext) in enumerate(cpu_ops):
        ops_by_thread[(pid, tid)].append((ts, end, dur, op_idx))

    op_matched_gpu: Dict[int, List[Tuple[float, float, int, str]]] = defaultdict(list)
    assigned_corrs: set[int] = set()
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
                orphan_launches.append((tkey[0], tkey[1], rts, rend, rdur, rname, corr))
                assigned_corrs.add(corr)
            continue

        t_ops.sort(key=lambda x: (x[0], -x[2]))
        active_ops: List[Tuple[float, float, float, int]] = []
        oi = 0
        n_ops = len(t_ops)

        for rts, rend, rdur, rname, corr in valid_launches:
            while oi < n_ops and t_ops[oi][0] <= rts + 0.5:
                if t_ops[oi][1] >= rts - 0.5:
                    active_ops.append(t_ops[oi])
                oi += 1
            if active_ops:
                active_ops = [op for op in active_ops if op[1] >= rts - 0.5]

            # Innermost enclosing cpu_op (smallest duration containing launch start)
            if active_ops:
                innermost = min(active_ops, key=lambda x: x[2])
                op_matched_gpu[innermost[3]].extend(gpu_by_corr[corr])
                assigned_corrs.add(corr)
            else:
                orphan_launches.append((tkey[0], tkey[1], rts, rend, rdur, rname, corr))
                assigned_corrs.add(corr)

    # 2. Fallback External-id link for traces without cuda_runtime launch events
    if gpu_by_ext:
        ops_by_ext: Dict[int, List[int]] = defaultdict(list)
        for op_idx, (_pid, _tid, _ts, _end, _dur, _name, _sh, ext_id) in enumerate(cpu_ops):
            if ext_id > 0:
                ops_by_ext[ext_id].append(op_idx)
        for ext_id, gpu_recs in gpu_by_ext.items():
            # Skip GPU kernels already linked via runtime correlation
            unlinked = [g for g in gpu_recs if g[2] not in assigned_corrs]
            if not unlinked:
                continue
            cand_ops = ops_by_ext.get(ext_id)
            if not cand_ops:
                continue
            # Assign to innermost (shortest-duration) cpu_op sharing this External id
            best_op_idx = min(cand_ops, key=lambda i: cpu_ops[i][4])
            op_matched_gpu[best_op_idx].extend(unlinked)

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
        gpu_recs: List[Tuple[float, float, int, str]],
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
        for gts, gdur, corr, gname in gpu_recs:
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
