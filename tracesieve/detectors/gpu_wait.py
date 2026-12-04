"""Queued GPU stream-wait and unattributed idle-gap detector.

Surfaces high-impact GPU idle periods that are NOT caused by CPU launch starvation
or synchronous host-device drains — most notably queued GPU waits behind
`cudaStreamWaitEvent`/`hipStreamWaitEvent` (cross-stream, cross-rank, or sliced
prior-step dependencies) and large unattributed idle gaps so major GPU idleness
never disappears silently from the diagnosis report.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from ..core.intervals import overlaps_any_span
from ..schema import Finding, IdleGapRecord, UnifiedTraceIR
from .base import BaseDetector, classify_severity

_WAIT_LABELS = frozenset({"UNEXPLAINED_GPU_WAIT", "UNATTRIBUTED"})


class GpuWaitDetector(BaseDetector):
    name = "gpu_wait"

    def __init__(self, min_idle_share: float = 0.15, min_idle_us: float = 500.0):
        self.min_idle_share = min_idle_share
        self.min_idle_us = min_idle_us

    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        total_us = ir.step_summary.total_time_us
        if total_us <= 0 or not ir.idle_gaps:
            return []

        ckpt_spans = [(s.start_us, s.end_us) for s in ir.checkpoint_profile.saves]
        wait_gaps: List[IdleGapRecord] = []
        for g in ir.idle_gaps:
            if g.drain_type == "sync_drain" or g.sync_call_name is not None:
                continue
            if g.label not in _WAIT_LABELS:
                continue
            cov = (g.covering_cpu_op or "").lower()
            stk = (g.call_stack or "").lower()
            if "dataloader" in cov or "dataloader" in stk:
                continue
            if ckpt_spans and overlaps_any_span(g.start_us, g.end_us, ckpt_spans):
                continue
            wait_gaps.append(g)

        if not wait_gaps:
            return []

        wait_us = sum(g.dur_us for g in wait_gaps)
        share = wait_us / total_us
        if share < self.min_idle_share or wait_us < self.min_idle_us:
            return []

        cp_wait_us = sum(g.dur_us for g in wait_gaps if g.on_critical_path)
        cp_backed = ir.critical_path.succeeded and cp_wait_us > 0
        eff_us = cp_wait_us if (cp_backed and cp_wait_us >= 0.25 * wait_us) else wait_us
        est_gain_ms = (0.50 * eff_us) / 1000.0

        submit_latency_us = sum(g.submit_latency_us for g in wait_gaps)
        by_rt_us: Dict[str, float] = defaultdict(float)
        by_site_us: Dict[str, float] = defaultdict(float)
        for g in wait_gaps:
            if g.top_runtime:
                by_rt_us[g.top_runtime] += g.dur_us
            site = g.call_stack or g.covering_cpu_op or "<unattributed>"
            by_site_us[site] += g.dur_us

        top_rt = max(by_rt_us.items(), key=lambda x: x[1])[0] if by_rt_us else None
        is_stream_wait = bool(
            (top_rt and ("streamwaitevent" in top_rt.lower() or "eventwait" in top_rt.lower()))
            or submit_latency_us >= 0.50 * wait_us
        )
        top_sites = [
            f"{site} ({dur/1000:.2f}ms)"
            for site, dur in sorted(by_site_us.items(), key=lambda x: -x[1])[:3]
        ]

        if is_stream_wait:
            rt_suffix = f"; `{top_rt}`" if top_rt else ""
            title = (
                f"Queued GPU stream wait leaving GPU idle "
                f"({wait_us/1000:.2f}ms, {share*100:.1f}% of step{rt_suffix})"
            )
            summary = (
                f"Detected {len(wait_gaps)} GPU queue-wait gap(s) totaling {wait_us/1000:.2f}ms "
                f"({share*100:.1f}% of window; submit-to-start latency {submit_latency_us/1000:.2f}ms)"
                + (f", preceded by `{top_rt}`." if top_rt else ".")
                + " Kernels were already enqueued on the host, so the GPU stalled waiting on an upstream stream/event dependency rather than CPU launch overhead."
            )
            root_cause = (
                "Enqueued GPU kernels waited on an external or cross-stream dependency (`cudaStreamWaitEvent`/`hipStreamWaitEvent` "
                "or queued stream barrier). Common causes include producer-consumer imbalance across compute/transfer/communication streams, "
                "waiting on an upstream collective or pipeline stage, or a sliced trace window whose leading stream waits on an unprofiled prior step."
            )
            recs = [
                "Inspect the producer stream or rank behind `cudaStreamWaitEvent`/`hipStreamWaitEvent` (e.g., communication stream, async H2D/D2H copy stream, or upstream pipeline stage).",
                "Avoid issuing synchronous host operations (e.g., blocking D2H copies or stream syncs) on a stream already stalled behind an upstream event, as that blocks the host CPU thread as well.",
                "If this trace was sliced to a single iteration, check whether a leading `StreamWaitEvent` is simply waiting for the previous unprofiled step to finish rather than a steady-state bottleneck.",
            ]
            anti_recs = [
                "Do NOT misdiagnose this as CPU launch starvation — host kernels were already submitted (`submit_latency` dominates), so CUDA Graphs alone will not eliminate an upstream stream/event wait.",
            ]
        else:
            title = (
                f"Unattributed GPU idle gap ({wait_us/1000:.2f}ms, {share*100:.1f}% of step)"
            )
            summary = (
                f"Detected {len(wait_gaps)} unattributed GPU idle gap(s) totaling {wait_us/1000:.2f}ms "
                f"({share*100:.1f}% of window) with no matching host launch or sync event."
            )
            root_cause = (
                "The GPU remained idle across a large gap with no host-side launch or synchronization event recorded — "
                "typical of inter-request serving pauses, untraced host work (e.g., Python/C++ threads outside profiler scope), or trace capture boundaries."
            )
            recs = [
                "Check whether the trace spans idle time between serving requests or profiler warmup/teardown boundaries.",
                "Enable `with_stack=True` and CPU activity profiling across worker threads to expose any untraced host stalls.",
            ]
            anti_recs = []

        return [
            Finding(
                id="GPU_QUEUE_WAIT_1",
                category="GPU_QUEUE_WAIT",
                title=title,
                severity=classify_severity(est_gain_ms, ir.step_summary.total_time_ms),
                estimated_step_gain_ms=round(est_gain_ms, 2),
                critical_path_backed=cp_backed,
                summary=summary,
                evidence={
                    "wait_idle_ms": round(wait_us / 1000.0, 2),
                    "wait_idle_pct": round(share * 100.0, 1),
                    "gap_count": len(wait_gaps),
                    "submit_latency_ms": round(submit_latency_us / 1000.0, 2),
                    "top_runtime": top_rt,
                    "is_stream_wait": is_stream_wait,
                    "top_covering_sites": top_sites,
                    "critical_path_wait_ms": round(cp_wait_us / 1000.0, 2),
                },
                root_cause=root_cause,
                recommendations=recs,
                anti_recommendations=anti_recs,
            )
        ]
