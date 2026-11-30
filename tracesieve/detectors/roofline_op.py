"""Critical-path-weighted heavy compute / memory-bound operator detector."""

from __future__ import annotations

from typing import List

from ..schema import Finding, UnifiedTraceIR
from .base import BaseDetector, classify_severity


class RooflineOpDetector(BaseDetector):
    name = "roofline_op"

    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        total_us = ir.step_summary.total_time_us
        if not ir.op_aggregates or total_us <= 0:
            return []

        cp_active = ir.critical_path.succeeded
        spconv_claimed = ir.spconv_profile.total_simt_kernel_count > 0
        scored = []
        for op in ir.op_aggregates:
            # Avoid duplicating spconv forward/backward ops already merged into SPCONV_FP32_SIMT
            if spconv_claimed and _is_spconv_aggregate(op.op_name, op.sample_kernels):
                continue
            # Skip non-critical-path ops when HTA Critical Path succeeded and proved they are hidden
            if cp_active and op.cp_gpu_us <= 0 and op.total_gpu_us > 0:
                continue
            eff_gpu_us = op.cp_gpu_us if (cp_active and op.cp_gpu_us > 0) else op.total_gpu_us
            share = eff_gpu_us / total_us
            if share >= 0.08:
                scored.append((eff_gpu_us, op))

        scored.sort(key=lambda x: x[0], reverse=True)
        findings: List[Finding] = []
        for idx, (eff_gpu_us, op) in enumerate(scored[:2], start=1):
            # Conservative speedup factor: 25% for memory-bound fusion, 15% for compute-bound precision/kernel tuning
            factor = 0.25 if op.bound_type == "memory" else 0.15
            est_gain_ms = (eff_gpu_us * factor) / 1000.0
            if est_gain_ms < 0.2:
                continue

            recs = (
                [
                    "Operator is likely memory-bandwidth bound; fuse adjacent elementwise/norm/activation ops with `torch.compile` or Triton (e.g., Liger-Kernel).",
                    "Check for unnecessary layout conversions (`.contiguous()`, transpose/cat copies) around this call site.",
                ]
                if op.bound_type == "memory"
                else [
                    "Operator is compute-intensive; verify BF16/FP8 Tensor Core utilization and alignment of matrix dimensions (multiples of 8/16/64).",
                    "For Attention/SDPA ops, confirm FlashAttention / cuDNN SDPA backend is active rather than math fallback.",
                ]
            )

            findings.append(
                Finding(
                    id=f"ROOFLINE_OP_{idx}",
                    category="ROOFLINE_OP",
                    title=f"Hot {op.bound_type or 'GPU'} operator `{op.op_name}` at `{op.call_site}` ({eff_gpu_us/total_us*100:.1f}% of step)",
                    severity=classify_severity(est_gain_ms, ir.step_summary.total_time_ms),
                    estimated_step_gain_ms=round(est_gain_ms, 2),
                    critical_path_backed=cp_active and op.cp_gpu_us > 0,
                    summary=(
                        f"`{op.op_name}` ran {op.call_count}x ({op.total_kernel_launches} kernels), "
                        f"taking {op.total_gpu_us/1000:.2f}ms GPU time"
                        + (f" ({op.cp_gpu_us/1000:.2f}ms on critical path)." if (cp_active and op.cp_gpu_us > 0) else ".")
                    ),
                    evidence={
                        "op_name": op.op_name,
                        "call_site": op.call_site,
                        "bound_type": op.bound_type,
                        "call_count": op.call_count,
                        "unique_shapes": op.unique_shape_count,
                        "sample_shapes": op.sample_shapes,
                        "total_gpu_ms": round(op.total_gpu_us / 1000.0, 2),
                        "cp_gpu_ms": round(op.cp_gpu_us / 1000.0, 2),
                        "sample_kernels": op.sample_kernels,
                    },
                    root_cause=(
                        f"Dominant `{op.bound_type or 'GPU'}` operator accounts for a large fraction of "
                        + ("critical-path " if cp_active else "")
                        + "GPU execution time."
                    ),
                    recommendations=recs,
                )
            )
        return findings


def _is_spconv_aggregate(op_name: str, sample_kernels: List[str]) -> bool:
    low = op_name.lower()
    if any(k in low for k in ("spconv", "sparseconv", "submconv", "indice_conv", "implicit_gemm")):
        return True
    for kn in sample_kernels:
        klow = kn.lower()
        if "cumm::conv" in klow or "cumm::gemm" in klow or "simt_f32" in klow or "spconv" in klow:
            return True
    return False
