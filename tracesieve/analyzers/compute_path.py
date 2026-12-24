"""Generic GPU compute execution-path extractor (scalar/SIMT vs. Tensor Core across all backends)."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from ..core.intervals import keep_outermost_intervals
from ..core.kineto import classify_compute_kernel_path, is_launch_runtime_name
from ..core.trace_index import TraceSource, ensure_trace_index
from ..schema import (
    ComputeDirectionProfile,
    ComputeFamilyProfile,
    ComputePathProfile,
    KernelMatchStat,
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
_BWD_SUFFIX_RE = re.compile(r"(?:_?backward\d*|functionbackward\d*|bwd\d*)$", re.IGNORECASE)
_EVAL_FN_PREFIX_RE = re.compile(r"^autograd::engine::evaluate_function:\s*", re.IGNORECASE)


def _is_backward_name(name: str) -> bool:
    low = name.lower()
    return any(m in low for m in _BWD_MARKERS)


_NON_CONV_CUDNN_TOKENS = (
    "bn_",
    "batch_norm",
    "batchnorm",
    "pooling",
    "rnn",
    "lstm",
    "gru",
    "softmax",
    "sdpa",
    "fmha",
    "layernorm",
)


_CK_PREFIX_RE = re.compile(r"(?<![a-z0-9])ck_")
_ROCM_TRACE_MARKERS = (
    "cijk_",
    "_zn2ck",
    "xdl_cshuffle",
    "__hip_",
    "igemm_",
    "miopen",
    "rccl",
    "rocblas",
    "hipblas",
)


def _is_ck_kernel(klow: str) -> bool:
    return (
        "ck::" in klow
        or "_zn2ck" in klow
        or "xdl_cshuffle" in klow
        or bool(_CK_PREFIX_RE.search(klow))
    )


def _detect_rocm_trace(idx: Any) -> bool:
    for rt in idx.runtime_events:
        if rt.cat == "hip_runtime" or rt.name.lower().startswith("hip"):
            return True
    for g in idx.gpu_events:
        klow = g.name.lower()
        if any(m in klow for m in _ROCM_TRACE_MARKERS):
            return True
    for op in idx.cpu_ops:
        olow = op.name.lower()
        if "miopen" in olow or "rocm" in olow:
            return True
    return False


def _classify_compute_family(
    op_name: str,
    kname: str,
    *,
    is_rocm: bool = False,
) -> Optional[Tuple[str, str]]:
    """Map any compute CPU op / GPU kernel to a canonical (family, backend) pair shared by forward & backward."""
    olow = op_name.lower()
    klow = kname.lower()

    if any(
        t in olow or t in klow
        for t in (
            "spconv",
            "sparseconv",
            "submconv",
            "indiceconv",
            "indice_conv",
            "cumm::conv",
            "cumm::gemm",
        )
    ):
        return ("spconv", "spconv")
    if any(
        t in olow for t in ("scaled_dot_product_attention", "flash_attention", "efficient_attention", "sdpa")
    ) or any(t in klow for t in ("flash_fwd", "flash_bwd", "fmha")):
        return ("attention", "sdpa")
    is_non_conv_cudnn = any(t in klow for t in _NON_CONV_CUDNN_TOKENS)
    if any(t in olow for t in ("convolution", "conv1d", "conv2d", "conv3d", "cudnn_conv", "miopen_conv")) or (
        not is_non_conv_cudnn
        and any(
            t in klow
            for t in (
                "scudnn",
                "cudnn_conv",
                "miopen",
                "igemm_",
                "convolve_",
                "winograd",
                "dgrad",
                "wgrad",
                "fprop",
                "implicit_gemm",
            )
        )
    ):
        if _is_ck_kernel(klow):
            conv_backend = "ck"
        elif "miopen" in olow or "miopen" in klow or "igemm_" in klow or is_rocm:
            conv_backend = "miopen"
        else:
            conv_backend = "cudnn"
        return ("conv", conv_backend)
    if any(
        t in olow
        for t in (
            "aten::mm",
            "aten::addmm",
            "aten::bmm",
            "aten::matmul",
            "aten::linear",
            "mmbackward",
            "addmmbackward",
            "bmmbackward",
        )
    ) or any(t in klow for t in ("sgemm", "hgemm", "gemm", "cublas", "rocblas", "hipblas", "cijk_")):
        if _is_ck_kernel(klow):
            backend = "ck"
        elif any(t in klow for t in ("rocblas", "hipblas", "cijk_", "tensile")) or "rocm" in olow or "rocm" in klow:
            backend = "rocblas"
        elif "cutlass" in klow:
            backend = "cutlass"
        elif is_rocm:
            backend = "rocblas"
        else:
            backend = "cublas"
        return ("gemm", backend)

    kpath = classify_compute_kernel_path(kname)
    if kpath in ("scalar_simt", "tensor_core"):
        base = _EVAL_FN_PREFIX_RE.sub("", op_name).strip()
        base = _BWD_SUFFIX_RE.sub("", base).strip(" :._")
        fam = base if base else "custom_compute"
        backend = "ck" if _is_ck_kernel(klow) else ("cutlass" if "cutlass" in klow else "generic")
        return (fam, backend)
    return None


def _infer_kernel_direction(kname: str) -> str:
    low = kname.lower()
    if any(t in low for t in ("dgrad", "wgrad", "kbackward", "kbwd", "backward", "bwd", "_wrw_", "igemm_wrw")):
        return "backward"
    if any(t in low for t in ("fprop", "kforward", "kfwd", "forward", "fwd")):
        return "forward"
    return "unknown"


def extract_compute_path_profile(
    source: TraceSource,
    main_pid: Optional[str] = None,
) -> ComputePathProfile:
    """Scan all GPU kernels linked to compute ops and break down scalar/SIMT vs. Tensor Core vs. total GPU time."""
    idx = ensure_trace_index(source)
    resolved_main = main_pid or idx.main_pid
    is_rocm_trace = _detect_rocm_trace(idx)

    gpu_kernels = [
        (g.name, g.dur, g.corr, g.ext_id)
        for g in idx.gpu_events
        if g.cat == "kernel" and g.dur > 0 and not g.is_comm
    ]
    if not gpu_kernels:
        return ComputePathProfile()

    # Scope tuple: (ts, end, name, is_bwd, is_cpu_op, ext_id)
    scopes_by_tid: Dict[Tuple[str, str], List[Tuple[float, float, str, bool, bool, int]]] = defaultdict(list)
    launches_by_tid: Dict[Tuple[str, str], List[Tuple[float, int]]] = defaultdict(list)
    ext_id_context: Dict[int, Tuple[str, str, bool]] = {}  # ext_id -> (op_name, direction, is_compute_family)
    compute_cpu_ops: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)

    # Deduplicate runtime launches per correlation ID (prefer non-driver launch calls)
    # and allow dur == 0 launches (matching trace_index.py / op_tree.py).
    best_rt_by_corr: Dict[int, Tuple[int, str, str, float]] = {}
    for rt in idx.runtime_events:
        if rt.dur < 0 or rt.corr <= 0:
            continue
        if resolved_main is not None and rt.pid and rt.pid != resolved_main:
            continue
        # Skip CUDA/HIP graph replay launches so replayed kernels fall back to kernel-name classification
        if "graphlaunch" in rt.name.lower():
            continue
        prio = (2 if rt.cat != "cuda_driver" else 0) + (1 if is_launch_runtime_name(rt.name) else 0)
        prev = best_rt_by_corr.get(rt.corr)
        if prev is None or prio > prev[0]:
            best_rt_by_corr[rt.corr] = (prio, rt.pid, rt.tid, rt.ts)

    for corr, (_prio, pid, tid, rts) in best_rt_by_corr.items():
        launches_by_tid[(pid, tid)].append((rts, corr))

    for op in idx.cpu_ops:
        if op.dur <= 0:
            continue
        if resolved_main is not None and op.pid and op.pid != resolved_main:
            continue
        is_bwd = _is_backward_name(op.name)
        scopes_by_tid[(op.pid, op.tid)].append((op.ts, op.end, op.name, is_bwd, True, op.ext_id))

    for sp in idx.host_spans:
        if sp.dur <= 0 or sp.cat not in ("user_annotation", "python_function"):
            continue
        if resolved_main is not None and sp.pid and sp.pid != resolved_main:
            continue
        scopes_by_tid[(sp.pid, sp.tid)].append((sp.ts, sp.end, sp.name, _is_backward_name(sp.name), False, -1))

    corr_context: Dict[int, Tuple[str, str]] = {}
    for key, launches in launches_by_tid.items():
        scopes = scopes_by_tid.get(key, [])
        if not scopes:
            continue
        scopes.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        launches.sort(key=lambda x: x[0])

        active: List[Tuple[float, float, str, bool, bool, int]] = []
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
            cpu_ops_active = [sc[2] for sc in active if sc[4]]
            if not cpu_ops_active:
                # Never assign arbitrary python_function/user_annotation wrapper names as chosen_op
                continue
            chosen_op = ""
            for cand in reversed(cpu_ops_active):
                if _classify_compute_family(cand, "") is not None:
                    chosen_op = cand
                    break
            if not chosen_op:
                chosen_op = cpu_ops_active[-1]
            direction = "backward" if has_bwd else "forward"
            corr_context[corr] = (chosen_op, direction)

    for key, scopes in scopes_by_tid.items():
        scopes.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        active_bwd_end = -1.0
        for s, e, name, is_bwd, is_cpu_op, ext_id in scopes:
            if is_bwd and e > active_bwd_end:
                active_bwd_end = e
            if is_cpu_op:
                fam_info = _classify_compute_family(name, "")
                d = "backward" if (is_bwd or s <= active_bwd_end) else "forward"
                if fam_info is not None:
                    compute_cpu_ops[(fam_info[0], d)].append((s, e))
                if ext_id > 0:
                    is_comp = fam_info is not None
                    prev = ext_id_context.get(ext_id)
                    if prev is None or (is_comp and not prev[2]) or (is_comp == prev[2] and d == "backward" and prev[1] != "backward"):
                        ext_id_context[ext_id] = (name, d, is_comp)

    fam_buckets: Dict[str, Dict[str, Any]] = {}
    for kname, kdur, corr, ext_id in gpu_kernels:
        ctx = corr_context.get(corr) if corr > 0 else None
        if ctx is None and ext_id > 0:
            ext_ctx = ext_id_context.get(ext_id)
            if ext_ctx is not None:
                ctx = (ext_ctx[0], ext_ctx[1])

        op_name = ctx[0] if ctx else ""
        fam_info = _classify_compute_family(op_name, kname, is_rocm=is_rocm_trace)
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
            fb = {"backend": backend, "backend_us": defaultdict(float), "dirs": {}, "op_names": set()}
            fam_buckets[family] = fb
        fb["backend_us"][backend] += kdur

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

        kpath = classify_compute_kernel_path(kname)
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
        return ComputePathProfile()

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
            op_call_count = len(keep_outermost_intervals(raw_ops))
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
        b_us: Dict[str, float] = fb["backend_us"]
        non_generic = [(b, u) for b, u in b_us.items() if b != "generic"]
        chosen_backend = (
            max(non_generic, key=lambda x: x[1])[0]
            if non_generic
            else fb["backend"]
        )
        families.append(
            ComputeFamilyProfile(
                family=family,
                backend=chosen_backend,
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
    return ComputePathProfile(
        families=families,
        total_scalar_simt_kernel_count=sum(f.total_scalar_simt_kernel_count for f in families),
        total_scalar_simt_us=sum(f.total_scalar_simt_us for f in families),
        total_tensor_core_us=sum(f.total_tensor_core_us for f in families),
    )
