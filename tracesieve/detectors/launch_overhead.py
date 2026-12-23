"""CPU dispatch / kernel launch overhead (GPU starvation) detector.

Captures workloads where the GPU spends a large fraction of the step idle waiting
for the host CPU to enqueue kernels (e.g., small models like BERT-small, eager
Python framework overhead, or fragmented small kernels), excluding gaps already
attributed to explicit Host-Device synchronization or DataLoader starvation.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Dict, List

from ..schema import Finding, UnifiedTraceIR
from .base import BaseDetector, classify_severity, filter_non_sync_idle_gaps

_STARVATION_LABELS = frozenset(
    {"CPU_OP_DOMINATED", "LAUNCH_DOMINATED", "RUNTIME_DOMINATED", "UNTRACED_DOMINATED"}
)


class LaunchOverheadDetector(BaseDetector):
    name = "launch_overhead"

    def __init__(
        self,
        min_idle_share: float = 0.15,
        min_idle_us: float = 500.0,
    ):
        self.min_idle_share = min_idle_share
        self.min_idle_us = min_idle_us

    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        total_us = ir.step_summary.total_time_us
        if total_us <= 0 or not ir.idle_gaps:
            return []

        starved_gaps, starved_us, cp_starved_us, eff_us, cp_backed = filter_non_sync_idle_gaps(
            ir, _STARVATION_LABELS
        )
        if not starved_gaps:
            return []

        share = starved_us / total_us
        if share < self.min_idle_share or starved_us < self.min_idle_us:
            return []

        est_gain_ms = (0.60 * eff_us) / 1000.0

        coarse_gaps = [g for g in starved_gaps if g.dur_us >= 50_000.0]
        coarse_us = sum(g.dur_us for g in coarse_gaps)
        is_coarse_host_stall = bool(coarse_gaps) and coarse_us >= 0.50 * starved_us

        by_label_us: Dict[str, float] = defaultdict(float)
        by_culprit_us: Dict[str, float] = defaultdict(float)
        culprit_pool = coarse_gaps if is_coarse_host_stall else starved_gaps
        for g in starved_gaps:
            by_label_us[g.label] += g.dur_us
        for g in culprit_pool:
            culprit = g.call_stack or g.covering_cpu_op or "<untraced python/host>"
            by_culprit_us[culprit] += g.dur_us

        top_culprits = [
            f"{name} ({dur/1000:.2f}ms)"
            for name, dur in sorted(by_culprit_us.items(), key=lambda x: -x[1])[:4]
        ]
        breakdown_ms = {
            k: round(v / 1000.0, 2)
            for k, v in sorted(by_label_us.items(), key=lambda x: -x[1])
        }
        median_gap_us = round(statistics.median(g.dur_us for g in starved_gaps), 1)

        # Check whether operator shapes are predominantly static (safe for CUDA Graphs / reduce-overhead)
        static_shape_friendly = _is_mostly_static_shapes(ir)

        if is_coarse_host_stall:
            title = (
                f"Long host CPU blocking stalls leaving GPU idle "
                f"({coarse_us/1000:.2f}ms across {len(coarse_gaps)} stalls, {share*100:.1f}% of step)"
            )
            summary = (
                f"Detected {len(coarse_gaps)} long (>=50ms) host CPU blocking stalls totaling "
                f"{coarse_us/1000:.2f}ms (out of {starved_us/1000:.2f}ms non-sync idle, {share*100:.1f}% of window); "
                f"top host blockers: {', '.join(top_culprits[:2])}."
            )
            root_cause = (
                "A small number of long host-side blocking calls (e.g., runtime JIT compilation, "
                "CPU preprocessing/IO, CPU collectives like Gloo, or Python GC) stalled the main thread "
                "for tens of milliseconds to seconds while the GPU sat idle."
            )
            recs = [
                "Inspect the top host blocking call sites and move them off the hot step (e.g., pre-compile/warm up JIT kernels before timing, offload CPU preprocessing to async workers, or switch CPU collectives to GPU NCCL/RCCL).",
                "Avoid triggering synchronous Python GC or heavy host-side metadata builds inside the step loop.",
            ]
            anti_recs = [
                "Do not expect static CUDA Graphs or `torch.compile` alone to eliminate long (>=50ms) host CPU blocking stalls; remove or offload the blocking host call first.",
            ]
        elif static_shape_friendly:
            title = (
                f"CPU dispatch / launch starvation leaving GPU idle "
                f"({starved_us/1000:.2f}ms, {share*100:.1f}% of step)"
            )
            summary = (
                f"Detected {len(starved_gaps)} host-starved GPU idle gaps totaling "
                f"{starved_us/1000:.2f}ms ({share*100:.1f}% of window, median gap {median_gap_us}us), "
                f"not caused by explicit sync drains or DataLoader waits."
            )
            root_cause = (
                "The host CPU cannot enqueue GPU kernels fast enough to keep the CUDA stream "
                "saturated — typical of small-model eager execution, heavy Python/dispatcher "
                "overhead, or many microsecond-scale kernels."
            )
            recs = [
                "Enable `torch.compile(model, mode='reduce-overhead')` to fuse small ops and automatically capture CUDA Graphs.",
                "Capture the steady-state forward/backward loop in static CUDA Graphs (`torch.cuda.CUDAGraph`) to eliminate per-kernel CPU launch latency.",
                "Increase per-GPU micro-batch size or fuse lightweight Python/optimizer steps (e.g., `fused=True` in `AdamW`) so GPU kernels outlast CPU dispatch.",
            ]
            anti_recs = []
        else:
            title = (
                f"CPU dispatch / launch starvation leaving GPU idle "
                f"({starved_us/1000:.2f}ms, {share*100:.1f}% of step)"
            )
            summary = (
                f"Detected {len(starved_gaps)} host-starved GPU idle gaps totaling "
                f"{starved_us/1000:.2f}ms ({share*100:.1f}% of window, median gap {median_gap_us}us), "
                f"not caused by explicit sync drains or DataLoader waits."
            )
            root_cause = (
                "The host CPU cannot enqueue GPU kernels fast enough to keep the CUDA stream "
                "saturated — typical of small-model eager execution, heavy Python/dispatcher "
                "overhead, or many microsecond-scale kernels."
            )
            recs = [
                "Dynamic input shapes are present: standardize/bucket tensor shapes first (padding + masking or length bucketing) before enabling CUDA Graphs.",
                "Try `torch.compile(model, dynamic=True)` to reduce Python dispatch overhead without excessive recompilations.",
                "Use fused optimizer/norm/elementwise kernels (`AdamW(fused=True)`, Triton fusion) to cut total kernel launch count.",
            ]
            anti_recs = [
                "Avoid raw static CUDA Graph capture until dynamic shapes are bucketed or padded, otherwise graph capture will fail or thrash.",
            ]

        return [
            Finding(
                id="LAUNCH_OVERHEAD_1",
                category="LAUNCH_OVERHEAD",
                title=title,
                severity=classify_severity(est_gain_ms, ir.step_summary.total_time_ms),
                estimated_step_gain_ms=round(est_gain_ms, 2),
                critical_path_backed=cp_backed,
                summary=summary,
                evidence={
                    "starved_idle_ms": round(starved_us / 1000.0, 2),
                    "starved_idle_pct": round(share * 100.0, 1),
                    "gap_count": len(starved_gaps),
                    "median_gap_us": median_gap_us,
                    "breakdown_ms": breakdown_ms,
                    "top_culprit_ops": top_culprits,
                    "static_shape_friendly": static_shape_friendly,
                    "is_coarse_host_stall": is_coarse_host_stall,
                    "coarse_stall_count": len(coarse_gaps),
                    "coarse_stall_ms": round(coarse_us / 1000.0, 2),
                },
                root_cause=root_cause,
                recommendations=recs,
                anti_recommendations=anti_recs,
            )
        ]


def _is_mostly_static_shapes(ir: UnifiedTraceIR) -> bool:
    """Return True if tracked repeated ops show low shape dynamism (friendly to CUDA Graphs).

    Ignore unattributed ``<top-level>`` / ``<unknown>`` buckets because without Python stacks
    (``with_stack=False``) static ops from different layers collapse into one aggregate.
    """
    repeated = [
        o
        for o in ir.op_aggregates
        if o.call_site
        and o.call_site not in ("<top-level>", "<unknown>")
        and o.call_count >= 8
        and o.unique_shape_count > 0
    ]
    if not repeated:
        return True
    dynamic_ops = [
        o for o in repeated if o.unique_shape_count >= 3 and (o.unique_shape_count / o.call_count) >= 0.2
    ]
    return len(dynamic_ops) == 0
