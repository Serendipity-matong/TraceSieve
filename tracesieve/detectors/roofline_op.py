"""Critical-path-weighted heavy compute / memory-bound operator detector."""

from __future__ import annotations

from typing import List

from ..core.kineto import is_comm_kernel_name
from ..schema import Finding, OpAggregateRecord, UnifiedTraceIR
from .base import BaseDetector, classify_severity, is_scalar_family_significant


_RUNTIME_LAUNCH_WRAPPERS = (
    "cudagraphlaunch",
    "hipgraphlaunch",
    "cugraphlaunch",
    "cuda_graph_launch",
    "hip_graph_launch",
    "culaunchkernel",
    "culaunchcooperativekernel",
    "cudalaunchkernel",
    "cudalaunchcooperativekernel",
    "hiplaunchkernel",
    "hipextlaunchkernel",
    "hipmodulelaunchkernel",
    "hipextmodulelaunchkernel",
    "hiplaunchcooperativekernel",
)


def _is_runtime_launch_wrapper(op_name: str) -> bool:
    """Return True for CUDA/HIP runtime kernel or graph launch APIs (not model operators)."""
    if "::" in op_name:
        return False
    low = op_name.lower()
    return any(tok in low for tok in _RUNTIME_LAUNCH_WRAPPERS)


def _is_comm_op(op: OpAggregateRecord) -> bool:
    """Return True for collective communication ops/kernels already handled by StragglerCommDetector."""
    low = op.op_name.lower()
    if low.startswith(("c10d::", "nccl:", "rccl:")) or is_comm_kernel_name(low):
        return True
    if op.kernel_breakdown and op.total_gpu_us > 0:
        comm_us = sum(k.total_us for k in op.kernel_breakdown if is_comm_kernel_name(k.kernel_name))
        if comm_us >= 0.5 * op.total_gpu_us:
            return True
    return False


class RooflineOpDetector(BaseDetector):
    name = "roofline_op"

    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        total_us = ir.step_summary.total_time_us
        if not ir.op_aggregates or total_us <= 0:
            return []

        cp_active = ir.critical_path.succeeded
        cp_dur_us = ir.critical_path.total_cp_duration_us if cp_active else 0.0
        cp_is_full_window = cp_active and cp_dur_us >= 0.75 * total_us

        # Match ScalarComputePathDetector's exact window_us and top-3 selection
        cp_window_us = max(total_us, ir.compute_path_profile.total_scalar_simt_us)
        claimed_families = [
            fam for fam in ir.compute_path_profile.families if is_scalar_family_significant(fam, cp_window_us)
        ][:3]
        claimed_kernels = {
            k.kernel_name
            for fam in claimed_families
            for dp in (fam.forward, fam.backward, fam.unknown)
            if dp is not None
            for k in dp.scalar_simt_kernels
        }

        scored = []
        for op in ir.op_aggregates:
            # Skip CUDA/HIP runtime launch wrappers and collective communication ops
            if _is_runtime_launch_wrapper(op.op_name) or _is_comm_op(op):
                continue
            # Avoid duplicating ops whose own kernels are dominated by scalar/SIMT already claimed by SCALAR_COMPUTE_PATH
            if claimed_families and op.kernel_breakdown and op.total_gpu_us > 0:
                scalar_us = sum(k.total_us for k in op.kernel_breakdown if k.exec_path == "scalar_simt")
                matched_claimed = any(k.kernel_name in claimed_kernels for k in op.kernel_breakdown)
                if scalar_us >= 0.5 * op.total_gpu_us or (matched_claimed and scalar_us >= 0.3 * op.total_gpu_us):
                    continue
            # Skip non-critical-path ops only when CP covers the full window and proved they are hidden
            if cp_is_full_window and op.cp_gpu_us <= 0 and op.total_gpu_us > 0:
                continue

            use_cp = cp_active and op.cp_gpu_us > 0
            if use_cp and cp_dur_us > 0 and not cp_is_full_window:
                # Multi-step trace: normalize 1-step CP op time against 1-step CP window
                eff_gpu_us = op.cp_gpu_us
                denom_us = cp_dur_us
            elif use_cp:
                eff_gpu_us = op.cp_gpu_us
                denom_us = total_us
            else:
                eff_gpu_us = op.total_gpu_us
                denom_us = total_us

            share = eff_gpu_us / denom_us if denom_us > 0 else 0.0
            if share >= 0.08:
                scored.append((eff_gpu_us, denom_us, share, use_cp, op))

        scored.sort(key=lambda x: x[0], reverse=True)
        findings: List[Finding] = []
        for idx, (eff_gpu_us, denom_us, share, use_cp, op) in enumerate(scored[:2], start=1):
            # Conservative speedup factor: 25% for memory-bound fusion, 15% for compute/generic tuning
            factor = 0.25 if op.bound_type == "memory" else 0.15
            est_gain_ms = (eff_gpu_us * factor) / 1000.0
            if est_gain_ms < 0.2:
                continue

            if op.bound_type == "memory":
                bound_label = "memory"
                recs = [
                    "Operator is likely memory-bandwidth bound; fuse adjacent elementwise/norm/activation ops with `torch.compile` or Triton (e.g., Liger-Kernel).",
                    "Check for unnecessary layout conversions (`.contiguous()`, transpose/cat copies) around this call site.",
                ]
            elif op.bound_type == "compute":
                bound_label = "compute"
                recs = [
                    "Operator is compute-intensive; verify BF16/FP8 Tensor Core utilization and alignment of matrix dimensions (multiples of 8/16/64).",
                    "For Attention/SDPA ops, confirm FlashAttention / cuDNN SDPA backend is active rather than math fallback.",
                ]
            else:
                bound_label = "GPU"
                recs = [
                    "Profile this operator with Nsight Compute (`ncu`) to determine whether it is memory-bandwidth, compute, or latency bound.",
                    "Inspect tensor shapes, dtype (FP32 vs BF16/FP16), and kernel implementation for fusion or faster backend opportunities.",
                ]

            findings.append(
                Finding(
                    id=f"ROOFLINE_OP_{idx}",
                    category="ROOFLINE_OP",
                    title=f"Hot {bound_label} operator `{op.op_name}` at `{op.call_site}` ({share*100:.1f}% of step)",
                    severity=classify_severity(est_gain_ms, denom_us / 1000.0),
                    estimated_step_gain_ms=round(est_gain_ms, 2),
                    critical_path_backed=use_cp,
                    summary=(
                        f"`{op.op_name}` ran {op.call_count}x ({op.total_kernel_launches} kernels), "
                        f"taking {op.total_gpu_us/1000:.2f}ms GPU time"
                        + (f" ({op.cp_gpu_us/1000:.2f}ms on critical path)." if use_cp else ".")
                    ),
                    evidence={
                        "op_name": op.op_name,
                        "call_site": op.call_site,
                        "bound_type": op.bound_type,
                        "call_count": op.call_count,
                        "total_kernel_launches": op.total_kernel_launches,
                        "step_share_pct": round(share * 100.0, 1),
                        "unique_shapes": op.unique_shape_count,
                        "sample_shapes": op.sample_shapes,
                        "total_gpu_ms": round(op.total_gpu_us / 1000.0, 2),
                        "cp_gpu_ms": round(op.cp_gpu_us / 1000.0, 2),
                        "sample_kernels": op.sample_kernels,
                        "kernel_breakdown": [
                            {
                                "kernel_name": k.kernel_name,
                                "count": k.count,
                                "total_ms": round(k.total_us / 1000.0, 2),
                                "exec_path": k.exec_path,
                            }
                            for k in op.kernel_breakdown[:6]
                        ],
                    },
                    root_cause=(
                        f"Dominant `{bound_label}` operator accounts for a large fraction of "
                        + ("critical-path " if use_cp else "")
                        + "GPU execution time."
                    ),
                    recommendations=recs,
                )
            )
        return findings
