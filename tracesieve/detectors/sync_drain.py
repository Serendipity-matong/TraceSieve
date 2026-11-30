"""Implicit / explicit Host-Device synchronization drain detector."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from ..schema import Finding, IdleGapRecord, UnifiedTraceIR
from .base import BaseDetector, classify_severity


class SyncDrainDetector(BaseDetector):
    name = "sync_drain"

    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        ckpt_spans = [(s.start_us, s.end_us) for s in ir.checkpoint_profile.saves]
        sync_gaps = [
            g
            for g in ir.idle_gaps
            if (g.drain_type == "sync_drain" or g.sync_call_name is not None)
            and not _is_inside_spans(g.start_us, g.end_us, ckpt_spans)
        ]
        if not sync_gaps:
            return []

        by_key: Dict[str, List[IdleGapRecord]] = defaultdict(list)
        for g in sync_gaps:
            call = g.sync_call_name or "cudaSync"
            site = g.call_stack or g.covering_cpu_op or "<unknown>"
            by_key[f"{call} @ {site}"].append(g)

        total_ms = ir.step_summary.total_time_ms
        findings: List[Finding] = []
        ranked = sorted(by_key.items(), key=lambda kv: sum(x.dur_us for x in kv[1]), reverse=True)

        for idx, (group_key, gaps) in enumerate(ranked[:3], start=1):
            total_us = sum(g.dur_us for g in gaps)
            cp_us = sum(g.dur_us for g in gaps if g.on_critical_path)
            cp_backed = ir.critical_path.succeeded and cp_us > 0
            eff_us = cp_us if cp_backed else total_us
            est_gain_ms = (0.85 * eff_us) / 1000.0
            if est_gain_ms < 0.1:
                continue

            sync_name = gaps[0].sync_call_name or "Device/Stream Sync"
            call_stack = gaps[0].call_stack or gaps[0].covering_cpu_op or "<unknown>"
            is_alloc = "Free" in sync_name or "Malloc" in sync_name

            recs = (
                [
                    "Dynamic tensor shapes are likely causing PyTorch Caching Allocator fragmentation and triggering synchronous `cudaFree`/`cudaMalloc`.",
                    "Stabilize tensor shapes (padding/bucketing) or tune `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.",
                ]
                if is_alloc
                else [
                    "Eliminate host-device blocking ops inside the training step: `.item()`, `.cpu()`, `if tensor > 0:`, `torch.nonzero()`, or boolean-mask indexing (`x[mask]`).",
                    "Replace dynamic boolean-mask filtering with fixed-shape masked arithmetic (`torch.where` / loss masking) to keep execution asynchronous.",
                    "If logging scalar metrics (e.g., loss), sync only every N steps or use async D2H copy on a separate stream.",
                ]
            )

            findings.append(
                Finding(
                    id=f"SYNC_DRAIN_{idx}",
                    category="SYNC_DRAIN",
                    title=f"Host-Device sync drain via `{sync_name}` ({len(gaps)}x, {total_us/1000:.2f}ms idle)",
                    severity=classify_severity(est_gain_ms, total_ms),
                    estimated_step_gain_ms=round(est_gain_ms, 2),
                    critical_path_backed=cp_backed,
                    summary=(
                        f"`{sync_name}` drained the GPU queue {len(gaps)} times at `{call_stack}`, "
                        f"causing {total_us/1000:.2f}ms of GPU idle bubbles."
                    ),
                    evidence={
                        "sync_call": sync_name,
                        "call_stack": call_stack,
                        "count": len(gaps),
                        "total_idle_ms": round(total_us / 1000.0, 2),
                        "critical_path_idle_ms": round(cp_us / 1000.0, 2),
                    },
                    root_cause=(
                        "Synchronous CUDA runtime calls block the CPU launch thread until all queued "
                        "GPU kernels drain, destroying CPU-GPU asynchronous pipelining."
                    ),
                    recommendations=recs,
                )
            )

        return findings


def _is_inside_spans(start_us: float, end_us: float, spans: List[tuple[float, float]]) -> bool:
    dur = end_us - start_us
    if dur <= 0 or not spans:
        return False
    ov = 0.0
    for s, e in spans:
        if e <= start_us or s >= end_us:
            continue
        ov += min(end_us, e) - max(start_us, s)
    return ov >= 0.5 * dur
