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

from ..schema import Finding, IdleGapRecord, UnifiedTraceIR
from .base import BaseDetector, classify_severity

_STARVATION_LABELS = frozenset(
    {"CPU_OP_DOMINATED", "LAUNCH_DOMINATED", "UNTRACED_DOMINATED"}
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

        ckpt_spans = [(s.start_us, s.end_us) for s in ir.checkpoint_profile.saves]
        starved_gaps: List[IdleGapRecord] = []
        for g in ir.idle_gaps:
            if g.drain_type == "sync_drain" or g.sync_call_name is not None:
                continue
            if g.label not in _STARVATION_LABELS:
                continue
            cov = (g.covering_cpu_op or "").lower()
            stk = (g.call_stack or "").lower()
            if "dataloader" in cov or "dataloader" in stk:
                continue
            if ckpt_spans and _overlaps_spans(g.start_us, g.end_us, ckpt_spans):
                continue
            starved_gaps.append(g)

        if not starved_gaps:
            return []

        starved_us = sum(g.dur_us for g in starved_gaps)
        share = starved_us / total_us
        if share < self.min_idle_share or starved_us < self.min_idle_us:
            return []

        cp_starved_us = sum(g.dur_us for g in starved_gaps if g.on_critical_path)
        cp_backed = ir.critical_path.succeeded and cp_starved_us > 0
        # Guard against partial-window CP graphs undercounting global starvation
        eff_us = cp_starved_us if (cp_backed and cp_starved_us >= 0.25 * starved_us) else starved_us
        est_gain_ms = (0.60 * eff_us) / 1000.0

        by_label_us: Dict[str, float] = defaultdict(float)
        by_culprit_us: Dict[str, float] = defaultdict(float)
        for g in starved_gaps:
            by_label_us[g.label] += g.dur_us
            culprit = g.covering_cpu_op or g.call_stack or "<untraced python/host>"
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

        if static_shape_friendly:
            recs = [
                "Enable `torch.compile(model, mode='reduce-overhead')` to fuse small ops and automatically capture CUDA Graphs.",
                "Capture the steady-state forward/backward loop in static CUDA Graphs (`torch.cuda.CUDAGraph`) to eliminate per-kernel CPU launch latency.",
                "Increase per-GPU micro-batch size or fuse lightweight Python/optimizer steps (e.g., `fused=True` in `AdamW`) so GPU kernels outlast CPU dispatch.",
            ]
            anti_recs = []
        else:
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
                title=(
                    f"CPU dispatch / launch starvation leaving GPU idle "
                    f"({starved_us/1000:.2f}ms, {share*100:.1f}% of step)"
                ),
                severity=classify_severity(est_gain_ms, ir.step_summary.total_time_ms),
                estimated_step_gain_ms=round(est_gain_ms, 2),
                critical_path_backed=cp_backed,
                summary=(
                    f"Detected {len(starved_gaps)} host-starved GPU idle gaps totaling "
                    f"{starved_us/1000:.2f}ms ({share*100:.1f}% of window, median gap {median_gap_us}us), "
                    f"not caused by explicit sync drains or DataLoader waits."
                ),
                evidence={
                    "starved_idle_ms": round(starved_us / 1000.0, 2),
                    "starved_idle_pct": round(share * 100.0, 1),
                    "gap_count": len(starved_gaps),
                    "median_gap_us": median_gap_us,
                    "breakdown_ms": breakdown_ms,
                    "top_culprit_ops": top_culprits,
                    "static_shape_friendly": static_shape_friendly,
                },
                root_cause=(
                    "The host CPU cannot enqueue GPU kernels fast enough to keep the CUDA stream "
                    "saturated — typical of small-model eager execution, heavy Python/dispatcher "
                    "overhead, or many microsecond-scale kernels."
                ),
                recommendations=recs,
                anti_recommendations=anti_recs,
            )
        ]


def _is_mostly_static_shapes(ir: UnifiedTraceIR) -> bool:
    """Return True if tracked repeated ops show low shape dynamism (friendly to CUDA Graphs)."""
    repeated = [o for o in ir.op_aggregates if o.call_count >= 8 and o.unique_shape_count > 0]
    if not repeated:
        return True
    dynamic_ops = [
        o for o in repeated if o.unique_shape_count >= 3 and (o.unique_shape_count / o.call_count) >= 0.2
    ]
    return len(dynamic_ops) == 0


def _overlaps_spans(start_us: float, end_us: float, spans: List[tuple[float, float]]) -> bool:
    dur = end_us - start_us
    if dur <= 0:
        return False
    ov = 0.0
    for s, e in spans:
        if e <= start_us or s >= end_us:
            continue
        ov += min(end_us, e) - max(start_us, s)
    return ov >= 0.5 * dur
