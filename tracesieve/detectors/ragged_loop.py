"""Dynamic-Shape / Ragged Loop anti-pattern detector.

Targets a notorious bottleneck in autonomous driving (e.g., Occ4D / BEV / point-cloud)
and multimodal training: variable-length tensors force Python `for`-loops (`single_loss`,
per-sample refine/patch) that launch hundreds of tiny, varying-shape kernels, starving
the GPU and breaking static CUDA Graph / torch.compile optimizations.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from ..core.intervals import merge_intervals, overlaps_any_span
from ..schema import Finding, OpAggregateRecord, UnifiedTraceIR
from .base import BaseDetector, classify_severity


class RaggedLoopDetector(BaseDetector):
    name = "ragged_loop"

    def __init__(
        self,
        min_calls: int = 8,
        min_unique_shapes: int = 3,
        max_mean_gpu_us: float = 150.0,
        min_shape_diversity: float = 0.2,
    ):
        self.min_calls = min_calls
        self.min_unique_shapes = min_unique_shapes
        self.max_mean_gpu_us = max_mean_gpu_us
        self.min_shape_diversity = min_shape_diversity

    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        if not ir.op_aggregates:
            return []

        # Group qualifying dynamic-shape micro-ops by Python call site so loop-level impact is clear.
        # Skip unattributed "<top-level>"/"<unknown>" buckets: when traces lack Python stacks
        # (with_stack=False), distinct static layers collapse into one bucket and would falsely
        # look like a dynamic-shape loop.
        by_site: Dict[str, List[OpAggregateRecord]] = defaultdict(list)
        for op in ir.op_aggregates:
            if not op.call_site or op.call_site in ("<top-level>", "<unknown>"):
                continue
            if op.call_count < self.min_calls:
                continue
            if op.unique_shape_count < self.min_unique_shapes:
                continue
            diversity = op.unique_shape_count / max(op.call_count, 1)
            is_tiny_kernel = op.mean_gpu_us <= self.max_mean_gpu_us
            is_cpu_heavy = op.total_cpu_us > op.total_gpu_us * 1.15
            if diversity >= self.min_shape_diversity and (is_tiny_kernel or is_cpu_heavy):
                by_site[op.call_site].append(op)

        if not by_site:
            return []

        # Index non-sync/non-checkpoint/non-DataLoader idle gaps by best-matching call site (at most 1 site per gap)
        ckpt_spans = merge_intervals([(s.start_us, s.end_us) for s in ir.checkpoint_profile.saves])
        dl_spans = merge_intervals(ir.dataloader_profile.main_wait_spans)
        idle_by_site_us: Dict[str, float] = defaultdict(float)
        cp_idle_by_site_us: Dict[str, float] = defaultdict(float)
        for gap in ir.idle_gaps:
            if gap.drain_type == "sync_drain" or gap.sync_call_name is not None:
                continue
            if gap.label not in ("CPU_OP_DOMINATED", "LAUNCH_DOMINATED", "UNTRACED_DOMINATED"):
                continue
            if "dataloader" in (gap.covering_cpu_op or "").lower() or "dataloader" in (gap.call_stack or "").lower():
                continue
            if overlaps_any_span(gap.start_us, gap.end_us, ckpt_spans, is_merged=True) or overlaps_any_span(gap.start_us, gap.end_us, dl_spans, is_merged=True):
                continue
            stack = gap.call_stack or gap.covering_cpu_op or ""
            if not stack:
                continue
            best_site = None
            best_score = -1
            for site in by_site:
                if site != "<top-level>" and site in stack:
                    score = 10_000 + len(site)
                else:
                    site_leaf = site.split("->")[-1].strip()
                    if site_leaf and site_leaf != "<top-level>" and site_leaf in stack:
                        score = len(site_leaf)
                    else:
                        continue
                if score > best_score:
                    best_score = score
                    best_site = site
            if best_site is not None:
                idle_by_site_us[best_site] += gap.dur_us
                if gap.on_critical_path:
                    cp_idle_by_site_us[best_site] += gap.dur_us

        findings: List[Finding] = []
        total_ms = ir.step_summary.total_time_ms

        ranked_sites = sorted(
            by_site.items(),
            key=lambda kv: sum(o.total_cpu_us + o.total_gpu_us for o in kv[1]) + idle_by_site_us.get(kv[0], 0.0),
            reverse=True,
        )

        for idx, (site, ops) in enumerate(ranked_sites[:3], start=1):
            total_calls = sum(o.call_count for o in ops)
            total_launches = sum(o.total_kernel_launches for o in ops)
            total_cpu_us = sum(o.total_cpu_us for o in ops)
            total_gpu_us = sum(o.total_gpu_us for o in ops)
            cp_gpu_us = sum(o.cp_gpu_us for o in ops)
            max_unique_shapes = max(o.unique_shape_count for o in ops)
            site_idle_us = idle_by_site_us.get(site, 0.0)
            site_cp_idle_us = cp_idle_by_site_us.get(site, 0.0)

            # Conservative estimate of recoverable step time:
            # ~70% of dispatch overhead/idle + ~35% of tiny-kernel GPU time via batched parallelization
            cp_backed = ir.critical_path.succeeded and (cp_gpu_us > 0 or site_cp_idle_us > 0)
            effective_idle_us = (
                site_cp_idle_us
                if (cp_backed and site_cp_idle_us >= 0.25 * site_idle_us and site_cp_idle_us > 0)
                else site_idle_us
            )
            effective_gpu_us = (
                cp_gpu_us
                if (cp_backed and cp_gpu_us >= 0.25 * total_gpu_us and cp_gpu_us > 0)
                else total_gpu_us
            )
            dispatch_overhead_us = max(effective_idle_us, max(0.0, total_cpu_us - total_gpu_us))
            est_gain_ms = (0.70 * dispatch_overhead_us + 0.35 * effective_gpu_us) / 1000.0

            if est_gain_ms < 0.05:
                continue

            sample_ops = [
                f"{o.op_name} ({o.call_count}x, {o.unique_shape_count} shapes, avg {o.mean_gpu_us:.1f}us)"
                for o in sorted(ops, key=lambda x: x.call_count, reverse=True)[:4]
            ]
            sample_shapes = []
            for o in ops:
                for sh in o.sample_shapes:
                    if sh not in sample_shapes and len(sample_shapes) < 5:
                        sample_shapes.append(sh)

            findings.append(
                Finding(
                    id=f"RAGGED_LOOP_{idx}",
                    category="RAGGED_LOOP",
                    title=f"Dynamic-shape sequential loop launching fragmented kernels at `{site}`",
                    severity=classify_severity(est_gain_ms, total_ms),
                    estimated_step_gain_ms=round(est_gain_ms, 2),
                    critical_path_backed=cp_backed,
                    summary=(
                        f"Call site `{site}` invoked {total_calls} dynamic-shape op calls "
                        f"({total_launches} GPU launches, up to {max_unique_shapes} distinct shapes) "
                        f"with total CPU {total_cpu_us/1000:.2f}ms vs GPU {total_gpu_us/1000:.2f}ms "
                        f"and {site_idle_us/1000:.2f}ms attributed idle bubbles."
                    ),
                    evidence={
                        "call_site": site,
                        "total_op_calls": total_calls,
                        "total_kernel_launches": total_launches,
                        "max_unique_shapes": max_unique_shapes,
                        "sample_shapes": sample_shapes,
                        "top_ops": sample_ops,
                        "cpu_time_ms": round(total_cpu_us / 1000.0, 2),
                        "gpu_time_ms": round(total_gpu_us / 1000.0, 2),
                        "attributed_idle_ms": round(site_idle_us / 1000.0, 2),
                    },
                    root_cause=(
                        "Variable-length (ragged) inputs force a Python sequential loop (e.g., per-sample "
                        "refine/patch or single_loss), causing high CPU dispatch overhead, tiny GPU kernels "
                        "with poor SM occupancy, and frequent GPU starvation gaps."
                    ),
                    recommendations=[
                        "Vectorize the loop by batching variable-length items via Ragged Patch + Padding + boolean Mask.",
                        "If sample lengths have a heavy long tail, apply Bucket Padding (length bucketing) or cap max length to bound padding compute/memory overhead.",
                        "For extreme sparsity or attention-like ops, consider PyTorch NestedTensor (jagged layout) or varlen kernels with `cu_seqlens`.",
                        "Once tensor shapes are regularized/padded, follow up with `torch.compile` or Triton kernel fusion for further speedup.",
                    ],
                    anti_recommendations=[
                        "Do NOT blindly wrap this dynamic-shape loop in static CUDA Graphs — shape changes will invalidate graph capture.",
                        "Do NOT apply default `torch.compile` before fixing shape dynamism — it will trigger repeated recompilations/guard failures.",
                    ],
                )
            )

        return findings
