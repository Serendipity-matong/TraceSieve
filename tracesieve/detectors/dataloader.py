"""Main-process DataLoader starvation detector (with explicit Worker drilldown guidance)."""

from __future__ import annotations

from typing import List

from ..schema import Finding, UnifiedTraceIR
from .base import BaseDetector, classify_severity


class DataLoaderStarvationDetector(BaseDetector):
    name = "dataloader_starvation"

    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        total_us = ir.step_summary.total_time_us
        if total_us <= 0:
            return []

        # Combine explicit DataLoader.__next__ duration & idle gaps attributed to DataLoader
        dl_idle_us = sum(
            g.dur_us
            for g in ir.idle_gaps
            if (
                (g.covering_cpu_op and "dataloader" in g.covering_cpu_op.lower())
                or (g.call_stack and "dataloader" in g.call_stack.lower())
            )
        )
        dl_cp_idle_us = sum(
            g.dur_us
            for g in ir.idle_gaps
            if g.on_critical_path
            and (
                (g.covering_cpu_op and "dataloader" in g.covering_cpu_op.lower())
                or (g.call_stack and "dataloader" in g.call_stack.lower())
            )
        )

        # Effective starvation time: prefer measured GPU idle during DataLoader wait, fallback to raw wait
        wait_us = max(dl_idle_us, min(ir.dataloader_wait_us, ir.step_summary.true_idle_us))
        if wait_us < 1000.0 and (wait_us / total_us) < 0.05:
            return []

        raw_cp_us = max(dl_cp_idle_us, ir.dataloader_cp_us)
        cp_backed = ir.critical_path.succeeded and raw_cp_us > 0
        # Guard against partial-window CP graphs undercounting full-window DataLoader starvation
        if cp_backed and raw_cp_us >= 0.25 * wait_us:
            eff_us = min(raw_cp_us, total_us)
        else:
            eff_us = min(wait_us, total_us)
        est_gain_ms = (0.85 * eff_us) / 1000.0

        return [
            Finding(
                id="DATALOADER_STARVATION_1",
                category="DATALOADER_STARVATION",
                title=f"DataLoader starvation blocking main process ({wait_us/1000:.2f}ms GPU idle)",
                severity=classify_severity(est_gain_ms, ir.step_summary.total_time_ms),
                estimated_step_gain_ms=round(est_gain_ms, 2),
                critical_path_backed=cp_backed,
                summary=(
                    f"Main training thread stalled inside DataLoader (`__next__`) {ir.dataloader_call_count}x "
                    f"(wait {ir.dataloader_wait_us/1000:.2f}ms, GPU starved {wait_us/1000:.2f}ms, "
                    f"{wait_us/total_us*100:.1f}% of window)."
                ),
                evidence={
                    "dataloader_calls": ir.dataloader_call_count,
                    "dataloader_wait_ms": round(ir.dataloader_wait_us / 1000.0, 2),
                    "gpu_starved_ms": round(wait_us / 1000.0, 2),
                    "window_share_pct": round(wait_us / total_us * 100.0, 1),
                    "visibility_note": "PyTorch Profiler JSON only traces the main process; DataLoader worker subprocess internals are not recorded in Kineto JSON.",
                },
                root_cause=(
                    "Upstream DataLoader workers failed to deliver the next batch before the GPU finished "
                    "the previous step, leaving the main process blocked on `Queue.get()` / IPC wait."
                ),
                recommendations=[
                    "Enable `pin_memory=True`, `persistent_workers=True`, `prefetch_factor>=2`, and overlap H2D with `non_blocking=True`.",
                    "Pin per-worker threads (`OMP_NUM_THREADS=1`, `cv2.setNumThreads(0)`, `torch.set_num_threads(1)`) to eliminate CPU thread oversubscription.",
                    "To distinguish Storage IO wait vs. CPU video/image decoding vs. `collate_fn` pickle overhead vs. round-robin long-tail samples, capture a multi-process trace with `nsys profile --trace=cuda,nvtx,osrt --sample=process-tree` and inspect worker PIDs.",
                ],
            )
        ]
