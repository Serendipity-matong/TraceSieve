"""Unified P0 detector for spconv/cumm FP32 SIMT kernels across forward & backward."""

from __future__ import annotations

from typing import Any, Dict, List

from ..schema import Finding, Severity, SpconvDirectionProfile, UnifiedTraceIR
from .base import BaseDetector, classify_severity


def _fmt_dur(us: float) -> str:
    if us >= 1_000_000.0:
        return f"{us / 1e6:.2f}s"
    return f"{us / 1000.0:.2f}ms"


def _direction_evidence(dp: SpconvDirectionProfile) -> Dict[str, Any]:
    return {
        "op_names": dp.op_names,
        "op_call_count": dp.op_call_count,
        "op_total_gpu_ms": round(dp.op_total_gpu_us / 1000.0, 2),
        "all_linked_kernel_count": dp.all_linked_kernel_count,
        "simt_kernel_count": dp.simt_kernel_count,
        "simt_total_ms": round(dp.simt_total_us / 1000.0, 2),
        "simt_share_of_op_gpu_pct": round(dp.simt_share_of_op_gpu_pct, 1),
        "tensor_core_kernel_count": dp.tensor_core_kernel_count,
        "tensor_core_total_ms": round(dp.tensor_core_total_us / 1000.0, 2),
        "other_kernel_count": dp.other_kernel_count,
        "other_kernel_total_ms": round(dp.other_kernel_total_us / 1000.0, 2),
        "simt_kernels": [
            {
                "kernel_name": k.kernel_name,
                "count": k.count,
                "total_ms": round(k.total_us / 1000.0, 2),
                "avg_ms": round(k.avg_us / 1000.0, 3),
            }
            for k in dp.simt_kernels
        ],
    }


class SpconvSimtDetector(BaseDetector):
    name = "spconv_fp32_simt"

    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        sp = ir.spconv_profile
        if not sp.detected or sp.total_simt_kernel_count <= 0:
            return []

        window_us = max(ir.step_summary.total_time_us, sp.total_spconv_gpu_us, sp.total_simt_us)
        simt_share = (sp.total_simt_us / window_us) if window_us > 0 else 0.0
        if sp.total_simt_us < 5_000.0 and simt_share < 0.02:
            return []

        fwd = sp.forward
        bwd = sp.backward
        unk = sp.unknown
        fwd_has_simt = fwd is not None and fwd.simt_kernel_count > 0
        bwd_has_simt = bwd is not None and bwd.simt_kernel_count > 0

        # Conservative 40% reduction on matched FP32 SIMT GPU kernel time when switching to TF32 Tensor Cores
        est_gain_ms = round((0.40 * sp.total_simt_us) / 1000.0, 2)

        if (
            sp.total_simt_us >= 200_000.0
            or simt_share >= 0.10
            or (fwd_has_simt and bwd_has_simt and sp.total_simt_us >= 50_000.0)
        ):
            severity = Severity.P0
        else:
            severity = classify_severity(est_gain_ms, max(ir.step_summary.total_time_ms, window_us / 1000.0))

        if fwd_has_simt and bwd_has_simt:
            assert fwd is not None and bwd is not None
            title = (
                f"spconv forward & backward both hit FP32 SIMT kernels "
                f"({_fmt_dur(fwd.simt_total_us)} fwd + {_fmt_dur(bwd.simt_total_us)} bwd SIMT)"
            )
        elif fwd_has_simt and fwd is not None:
            title = f"spconv forward hit FP32 SIMT kernels ({_fmt_dur(fwd.simt_total_us)} SIMT)"
        elif bwd_has_simt and bwd is not None:
            title = f"spconv backward hit FP32 SIMT kernels ({_fmt_dur(bwd.simt_total_us)} SIMT)"
        else:
            title = f"spconv hit FP32 SIMT kernels ({_fmt_dur(sp.total_simt_us)} SIMT)"

        dir_phrases: List[str] = []
        evidence: Dict[str, Any] = {
            "total_simt_kernel_count": sp.total_simt_kernel_count,
            "total_simt_ms": round(sp.total_simt_us / 1000.0, 2),
            "total_spconv_gpu_ms": round(sp.total_spconv_gpu_us / 1000.0, 2),
            "simt_window_share_pct": round(simt_share * 100.0, 1),
        }

        for label, dp in (("forward", fwd), ("backward", bwd), ("unknown", unk)):
            if dp is None or (dp.all_linked_kernel_count == 0 and dp.simt_kernel_count == 0):
                continue
            evidence[label] = _direction_evidence(dp)
            if dp.simt_kernel_count > 0:
                dir_phrases.append(
                    f"{label}: {_fmt_dur(dp.simt_total_us)} in {dp.simt_kernel_count} FP32 SIMT kernel(s) "
                    f"out of {_fmt_dur(dp.op_total_gpu_us)} total linked spconv GPU time "
                    f"({dp.simt_share_of_op_gpu_pct:.1f}%)"
                )

        evidence["measurement_caveat"] = (
            "Kernel names identify the dispatched execution path (FP32 SIMT vs. Tensor Core); "
            "actual Tensor Core utilization must be measured with hardware performance counters (e.g., Nsight Compute / ncu)."
        )

        summary = (
            f"Matched {sp.total_simt_kernel_count} `cumm`/`spconv` FP32 SIMT kernel call(s) totaling "
            f"{_fmt_dur(sp.total_simt_us)} ({simt_share * 100:.1f}% of window; total linked spconv GPU time "
            f"{_fmt_dur(sp.total_spconv_gpu_us)}). "
            + "; ".join(dir_phrases)
            + ". Note: trace kernel names confirm the FP32 SIMT path, while actual Tensor Core utilization requires hardware counters."
        )

        return [
            Finding(
                id="SPCONV_FP32_SIMT_1",
                category="SPCONV_FP32_SIMT",
                title=title,
                severity=severity,
                estimated_step_gain_ms=est_gain_ms,
                critical_path_backed=False,
                summary=summary,
                evidence=evidence,
                root_cause=(
                    "Sparse convolution kernels dispatched onto the scalar FP32 SIMT path (`cumm::conv::main::Simt_f32...`) "
                    "instead of TF32/FP16/BF16 Tensor Core kernels. Trace kernel names identify the execution path; "
                    "actual Tensor Core utilization should be verified with hardware counters (`ncu`)."
                ),
                recommendations=[
                    "On supported GPUs (Ampere+ / Hopper) and `spconv` versions, enable `spconv_constants.SPCONV_ALLOW_TF32 = True` (and check `torch.backends.cuda.matmul.allow_tf32` / `cudnn.allow_tf32` as appropriate).",
                    "Run a controlled A/B comparison with identical inputs and identical checkpoint save settings before vs. after toggling TF32: check separately whether forward and backward switch to TF32 Tensor Core kernels, measure GPU time reduction on each side, and verify numerical accuracy / convergence.",
                    "After confirming the kernel name switches off `Simt_f32`, profile with Nsight Compute (`ncu`) hardware counters to verify actual Tensor Core utilization.",
                ],
            )
        ]
