"""Periodic model checkpoint save overhead detector (D2H state_dict copy + disk serialization)."""

from __future__ import annotations

from typing import List

from ..schema import Finding, Severity, UnifiedTraceIR
from .base import BaseDetector, classify_severity


class CheckpointOverheadDetector(BaseDetector):
    name = "checkpoint_overhead"

    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        cp = ir.checkpoint_profile
        total_us = ir.step_summary.total_time_us
        if cp.save_count <= 0:
            return []

        window_us = max(total_us, cp.total_save_us)
        share = (cp.total_save_us / window_us) if window_us > 0 else 0.0
        # Trigger when checkpoint saves exceed 100ms total or 5% of the analyzed window
        if cp.total_save_us < 100_000.0 and share < 0.05:
            return []

        every_iter = cp.profiled_step_count > 0 and cp.saves_per_step_ratio >= 0.8
        total_s = cp.total_save_us / 1e6
        min_s = cp.min_save_us / 1e6
        max_s = cp.max_save_us / 1e6
        med_s = cp.median_save_us / 1e6

        # Reducing frequent checkpointing (e.g. from every iter to every 10+ iters) reclaims most save time
        reclaim_ratio = 0.90 if every_iter else 0.75
        est_gain_ms = round((cp.total_save_us * reclaim_ratio) / 1000.0, 2)

        if share >= 0.15 or (every_iter and cp.median_save_us >= 300_000.0):
            severity = Severity.P0
        else:
            severity = classify_severity(est_gain_ms, max(ir.step_summary.total_time_ms, total_s * 1000.0))

        step_phrase = (
            f"across {cp.profiled_step_count} profiled iteration(s) "
            f"({'every iteration' if every_iter else f'{cp.saves_per_step_ratio:.2f} saves/iter'})"
            if cp.profiled_step_count > 0
            else "in the profiled window"
        )
        range_phrase = (
            f"{min_s:.2f}s–{max_s:.2f}s/save"
            if cp.save_count > 1
            else f"{total_s:.2f}s"
        )

        call_sites = sorted({s.call_site for s in cp.saves if s.call_site})[:5]
        breakdown_parts: List[str] = []
        if cp.total_d2h_us > 0:
            breakdown_parts.append(f"D2H copy {cp.total_d2h_us / 1000:.1f}ms")
        if cp.total_io_write_us > 0:
            breakdown_parts.append(f"serialization/write {cp.total_io_write_us / 1000:.1f}ms")
        if cp.total_gpu_idle_us > 0:
            breakdown_parts.append(f"GPU idle during saves {cp.total_gpu_idle_us / 1e6:.2f}s")
        breakdown_str = f" ({', '.join(breakdown_parts)})" if breakdown_parts else ""

        return [
            Finding(
                id="CHECKPOINT_OVERHEAD_1",
                category="CHECKPOINT_OVERHEAD",
                title=(
                    f"Frequent checkpoint saves consuming {total_s:.2f}s "
                    f"({cp.save_count}x, {range_phrase})"
                ),
                severity=severity,
                estimated_step_gain_ms=est_gain_ms,
                critical_path_backed=False,
                summary=(
                    f"Observed {cp.save_count} model checkpoint save(s) {step_phrase}, "
                    f"taking {range_phrase} (median {med_s:.2f}s, total {total_s:.2f}s, "
                    f"{share * 100:.1f}% of window){breakdown_str}."
                ),
                evidence={
                    "save_count": cp.save_count,
                    "profiled_step_count": cp.profiled_step_count,
                    "saves_per_step_ratio": cp.saves_per_step_ratio,
                    "per_save_min_s": round(min_s, 2),
                    "per_save_median_s": round(med_s, 2),
                    "per_save_max_s": round(max_s, 2),
                    "total_save_s": round(total_s, 2),
                    "window_share_pct": round(share * 100.0, 1),
                    "total_d2h_ms": round(cp.total_d2h_us / 1000.0, 2),
                    "total_io_write_ms": round(cp.total_io_write_us / 1000.0, 2),
                    "total_gpu_idle_s": round(cp.total_gpu_idle_us / 1e6, 2),
                    "call_sites": call_sites,
                },
                root_cause=(
                    "Synchronous checkpoint saving copies model/optimizer state from GPU to host CPU (D2H) "
                    "and serializes it to storage on the main training thread, stalling subsequent iterations."
                ),
                recommendations=[
                    "Lower checkpoint save frequency (e.g., every N iterations or per epoch rather than every iteration) if training fault-tolerance requirements permit.",
                    "Offload disk serialization to an async checkpoint writer (e.g., `torch.distributed.checkpoint.async_save` or pinned host staging + background writer thread) so training overlaps with storage I/O.",
                    "When running A/B benchmarks for other optimizations (such as `SPCONV_ALLOW_TF32`), keep checkpoint save configuration identical (or disabled in both runs) to avoid confounding step-time comparisons.",
                ],
            )
        ]
