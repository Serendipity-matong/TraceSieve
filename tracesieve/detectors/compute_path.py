"""Generic GPU compute execution-path detector (non-Tensor-Core scalar / SIMT compute kernels).

Works across all compute backends (cuBLAS SGEMM, cuDNN scalar Conv, CUTLASS / cumm / spconv SIMT,
SDPA math fallback, etc.) by grouping related forward & backward operators per compute family,
separating total linked operator GPU time from matched scalar/SIMT kernel time, and listing every
matched kernel's name, count, and duration.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..schema import ComputeDirectionProfile, ComputeFamilyProfile, Finding, Severity, UnifiedTraceIR
from .base import BaseDetector, classify_severity


def _fmt_dur(us: float) -> str:
    if us >= 1_000_000.0:
        return f"{us / 1e6:.2f}s"
    return f"{us / 1000.0:.2f}ms"


def _direction_evidence(dp: ComputeDirectionProfile) -> Dict[str, Any]:
    return {
        "op_names": dp.op_names,
        "op_call_count": dp.op_call_count,
        "op_total_gpu_ms": round(dp.op_total_gpu_us / 1000.0, 2),
        "all_linked_kernel_count": dp.all_linked_kernel_count,
        "scalar_simt_kernel_count": dp.scalar_simt_kernel_count,
        "scalar_simt_total_ms": round(dp.scalar_simt_total_us / 1000.0, 2),
        "scalar_simt_share_of_op_gpu_pct": round(dp.scalar_simt_share_of_op_gpu_pct, 1),
        "tensor_core_kernel_count": dp.tensor_core_kernel_count,
        "tensor_core_total_ms": round(dp.tensor_core_total_us / 1000.0, 2),
        "other_kernel_count": dp.other_kernel_count,
        "other_kernel_total_ms": round(dp.other_kernel_total_us / 1000.0, 2),
        "matched_kernels": [
            {
                "kernel_name": k.kernel_name,
                "count": k.count,
                "total_ms": round(k.total_us / 1000.0, 2),
                "avg_ms": round(k.avg_us / 1000.0, 3),
            }
            for k in dp.scalar_simt_kernels
        ],
    }


def _backend_precision_hint(fam: ComputeFamilyProfile) -> str:
    if fam.backend == "spconv":
        return (
            "For `spconv`/`cumm` on supported GPUs (Ampere+ / Hopper) and spconv versions, "
            "check `spconv_constants.SPCONV_ALLOW_TF32 = True` or mixed-precision (BF16/FP16) inputs."
        )
    if fam.backend == "cublas":
        return (
            "For PyTorch/cuBLAS matmul/linear ops, check `torch.backends.cuda.matmul.allow_tf32 = True` "
            "(or `torch.set_float32_matmul_precision('high')`) and mixed-precision (`torch.amp.autocast`)."
        )
    if fam.backend == "cudnn":
        return (
            "For PyTorch/cuDNN convolutions, check `torch.backends.cudnn.allow_tf32 = True`, "
            "`torch.amp.autocast` (BF16/FP16), and channel alignment (multiples of 8/16) for Tensor Core eligibility."
        )
    if fam.backend == "sdpa":
        return (
            "For Attention/SDPA ops, verify why FlashAttention or Memory-Efficient Attention was bypassed "
            "(e.g., FP32 inputs, custom attention mask, or unsupported head_dim) and switch to BF16/FP16."
        )
    return (
        "Check whether inputs/weights can use BF16/FP16 (`torch.amp.autocast`) or TF32 Tensor Core paths "
        "on supported GPUs, and verify tensor dimension alignment."
    )


class ScalarComputePathDetector(BaseDetector):
    name = "scalar_compute_path"

    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        cp = ir.compute_path_profile
        if not cp.families or cp.total_scalar_simt_kernel_count <= 0:
            return []

        window_us = max(ir.step_summary.total_time_us, cp.total_scalar_simt_us)
        findings: List[Finding] = []

        # Rank affected compute families by matched scalar/SIMT GPU time
        eligible = [f for f in cp.families if f.total_scalar_simt_kernel_count > 0]
        eligible.sort(key=lambda f: f.total_scalar_simt_us, reverse=True)

        for idx, fam in enumerate(eligible[:3], start=1):
            fam_window = max(window_us, fam.total_family_gpu_us)
            share = (fam.total_scalar_simt_us / fam_window) if fam_window > 0 else 0.0
            # Require meaningful impact (>= 5% of window and >= 5ms, or >= 50ms absolute)
            if not ((share >= 0.05 and fam.total_scalar_simt_us >= 5_000.0) or fam.total_scalar_simt_us >= 50_000.0):
                continue

            fwd = fam.forward
            bwd = fam.backward
            unk = fam.unknown
            fwd_hit = fwd is not None and fwd.scalar_simt_kernel_count > 0
            bwd_hit = bwd is not None and bwd.scalar_simt_kernel_count > 0
            unk_hit = unk is not None and unk.scalar_simt_kernel_count > 0

            # Conservative 40% reduction estimate on matched scalar/SIMT compute kernel time
            est_gain_ms = round((0.40 * fam.total_scalar_simt_us) / 1000.0, 2)

            if (
                fam.total_scalar_simt_us >= 200_000.0
                or share >= 0.10
                or (fwd_hit and bwd_hit and fam.total_scalar_simt_us >= 50_000.0)
            ):
                severity = Severity.P0
            else:
                severity = classify_severity(est_gain_ms, max(ir.step_summary.total_time_ms, fam_window / 1000.0))

            if fwd_hit and bwd_hit:
                assert fwd is not None and bwd is not None
                if unk_hit and unk is not None:
                    dur_label = (
                        f"{_fmt_dur(fam.total_scalar_simt_us)} total: "
                        f"{_fmt_dur(fwd.scalar_simt_total_us)} fwd + "
                        f"{_fmt_dur(bwd.scalar_simt_total_us)} bwd + "
                        f"{_fmt_dur(unk.scalar_simt_total_us)} unattributed"
                    )
                else:
                    dur_label = f"{_fmt_dur(fwd.scalar_simt_total_us)} fwd + {_fmt_dur(bwd.scalar_simt_total_us)} bwd"
                title = (
                    f"`{fam.family}` forward & backward both hit non-Tensor-Core scalar/SIMT kernels "
                    f"({dur_label})"
                )
            elif fwd_hit and fwd is not None:
                dur_label = (
                    f"{_fmt_dur(fam.total_scalar_simt_us)} total: "
                    f"{_fmt_dur(fwd.scalar_simt_total_us)} fwd + {_fmt_dur(unk.scalar_simt_total_us)} unattributed"
                    if (unk_hit and unk is not None)
                    else _fmt_dur(fwd.scalar_simt_total_us)
                )
                title = f"`{fam.family}` forward hit non-Tensor-Core scalar/SIMT kernels ({dur_label})"
            elif bwd_hit and bwd is not None:
                dur_label = (
                    f"{_fmt_dur(fam.total_scalar_simt_us)} total: "
                    f"{_fmt_dur(bwd.scalar_simt_total_us)} bwd + {_fmt_dur(unk.scalar_simt_total_us)} unattributed"
                    if (unk_hit and unk is not None)
                    else _fmt_dur(bwd.scalar_simt_total_us)
                )
                title = f"`{fam.family}` backward hit non-Tensor-Core scalar/SIMT kernels ({dur_label})"
            else:
                title = (
                    f"`{fam.family}` hit non-Tensor-Core scalar/SIMT kernels "
                    f"({_fmt_dur(fam.total_scalar_simt_us)})"
                )

            evidence: Dict[str, Any] = {
                "compute_family": fam.family,
                "backend": fam.backend,
                "total_scalar_simt_kernel_count": fam.total_scalar_simt_kernel_count,
                "total_scalar_simt_ms": round(fam.total_scalar_simt_us / 1000.0, 2),
                "total_family_gpu_ms": round(fam.total_family_gpu_us / 1000.0, 2),
                "scalar_simt_window_share_pct": round(share * 100.0, 1),
            }
            dir_phrases: List[str] = []
            for label, dp in (("forward", fwd), ("backward", bwd), ("unknown", unk)):
                if dp is None or (dp.all_linked_kernel_count == 0 and dp.scalar_simt_kernel_count == 0):
                    continue
                evidence[label] = _direction_evidence(dp)
                if dp.scalar_simt_kernel_count > 0:
                    dir_phrases.append(
                        f"{label}: {_fmt_dur(dp.scalar_simt_total_us)} across {dp.scalar_simt_kernel_count} "
                        f"scalar/SIMT kernel(s) out of {_fmt_dur(dp.op_total_gpu_us)} total linked GPU time "
                        f"({dp.scalar_simt_share_of_op_gpu_pct:.1f}%)"
                    )

            evidence["measurement_caveat"] = (
                "Kernel names identify the dispatched execution path (scalar/SIMT vs. Tensor Core); "
                "actual Tensor Core utilization must be measured with hardware performance counters "
                "(e.g., Nsight Compute / ncu)."
            )

            summary = (
                f"Compute family `{fam.family}` ({fam.backend}) dispatched {fam.total_scalar_simt_kernel_count} "
                f"non-Tensor-Core scalar/SIMT kernel call(s) totaling {_fmt_dur(fam.total_scalar_simt_us)} "
                f"({share * 100:.1f}% of window; total linked family GPU time {_fmt_dur(fam.total_family_gpu_us)}). "
                + "; ".join(dir_phrases)
                + ". Note: trace kernel names identify execution path only; actual Tensor Core utilization requires hardware counters."
            )

            findings.append(
                Finding(
                    id=f"SCALAR_COMPUTE_PATH_{idx}",
                    category="SCALAR_COMPUTE_PATH",
                    title=title,
                    severity=severity,
                    estimated_step_gain_ms=est_gain_ms,
                    critical_path_backed=False,
                    summary=summary,
                    evidence=evidence,
                    root_cause=(
                        f"Heavy compute kernels in `{fam.family}` executed on a scalar/SIMT path "
                        f"(non-Tensor-Core) rather than TF32/BF16/FP16 Tensor Core kernels. "
                        f"Kernel names identify the execution path; hardware counters (`ncu`) are required to measure actual Tensor Core utilization."
                    ),
                    recommendations=[
                        _backend_precision_hint(fam),
                        "Run a controlled A/B comparison with identical inputs and identical checkpoint save settings before vs. after changing precision/TF32 flags: verify separately on forward and backward whether kernel names switch to Tensor Core kernels, measure exact GPU time delta, and validate numerical accuracy.",
                        "Verify actual Tensor Core utilization with hardware counters (e.g., Nsight Compute / `ncu`) after confirming the execution path switch.",
                    ],
                )
            )

        return findings
