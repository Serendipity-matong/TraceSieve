"""DataLoader main-process starvation & worker-side fetch/I/O bottleneck detector."""

from __future__ import annotations

from typing import Any, Dict, List

from ..core.intervals import merge_intervals, overlaps_any_span
from ..schema import DataLoaderProfile, Finding, Severity, UnifiedTraceIR
from .base import BaseDetector, classify_severity


class DataLoaderStarvationDetector(BaseDetector):
    name = "dataloader_starvation"

    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        findings: List[Finding] = []
        dl = ir.dataloader_profile

        main_finding = self._detect_main_starvation(ir, dl)
        if main_finding is not None:
            findings.append(main_finding)

        worker_finding = self._detect_worker_bottleneck(ir, dl, main_starved=main_finding is not None)
        if worker_finding is not None:
            findings.append(worker_finding)

        return findings

    def _detect_main_starvation(self, ir: UnifiedTraceIR, dl: DataLoaderProfile) -> Finding | None:
        total_us = ir.step_summary.total_time_us
        if total_us <= 0:
            return None

        # Count idle gaps attributed to main-process DataLoader wait either geometrically
        # (overlapping `main_wait_spans`, preserving inner-frame call stacks like `scipy.zoom`)
        # or by name fallback when `main_wait_spans` is absent.
        dl_spans = merge_intervals(dl.main_wait_spans)
        dl_idle_us = 0.0
        dl_cp_idle_us = 0.0
        for g in ir.idle_gaps:
            in_dl_span = bool(dl_spans and overlaps_any_span(g.start_us, g.end_us, dl_spans, is_merged=True))
            if in_dl_span or _is_main_dl_gap(g.covering_cpu_op, g.call_stack):
                dl_idle_us += g.dur_us
                if g.on_critical_path:
                    dl_cp_idle_us += g.dur_us

        # Effective main-thread GPU starvation time:
        # Prefer exact geometric GPU-idle overlap computed on deduplicated main wait intervals
        # (never inflated by outer `__next__` wrappers or total wait when GPU was busy).
        if dl.main_gpu_idle_us is not None:
            wait_us = dl.main_gpu_idle_us
        elif ir.idle_gaps:
            wait_us = dl_idle_us
        else:
            wait_us = min(ir.dataloader_wait_us, ir.step_summary.true_idle_us)

        share = wait_us / total_us
        # Require meaningful main-thread GPU starvation (>= 5% of window and >= 1ms, or >= 15ms absolute)
        if not ((share >= 0.05 and wait_us >= 1000.0) or wait_us >= 15_000.0):
            return None

        raw_cp_us = max(dl_cp_idle_us, ir.dataloader_cp_us)
        cp_backed = ir.critical_path.succeeded and raw_cp_us > 0
        if cp_backed and raw_cp_us >= 0.25 * wait_us:
            eff_us = min(raw_cp_us, wait_us, total_us)
        else:
            eff_us = min(wait_us, total_us)
        est_gain_ms = (0.85 * eff_us) / 1000.0

        evidence: Dict[str, Any] = {
            "main_wait_count": ir.dataloader_call_count,
            "main_wait_ms": round(ir.dataloader_wait_us / 1000.0, 2),
            "gpu_starved_ms": round(wait_us / 1000.0, 2),
            "window_share_pct": round(share * 100.0, 1),
        }
        if dl.main_wait_batch_ids:
            evidence["main_wait_batch_ids"] = dl.main_wait_batch_ids[:10]

        if dl.worker_batch_count > 0:
            has_io = (dl.slowest_batch is not None and dl.slowest_batch.io_read_us > 0) or any(
                op.get("is_io_read") for op in dl.top_worker_inner_ops
            )
            evidence["worker_count"] = len(dl.worker_pids)
            evidence["worker_fetch_range_ms"] = [
                round(dl.worker_fetch_min_us / 1000.0, 2),
                round(dl.worker_fetch_max_us / 1000.0, 2),
            ]
            evidence["has_io_read"] = has_io
            evidence["get_data_info_share_max_pct"] = dl.get_data_info_share_max_pct
            recs = _worker_aware_recommendations(dl)
        else:
            evidence["visibility_note"] = (
                "PyTorch Profiler JSON only traces the main process; DataLoader worker subprocess "
                "internals are not recorded in this file."
            )
            recs = [
                "Enable `pin_memory=True`, `persistent_workers=True`, `prefetch_factor>=2`, and overlap H2D with `non_blocking=True`.",
                "Pin per-worker threads (`OMP_NUM_THREADS=1`, `cv2.setNumThreads(0)`, `torch.set_num_threads(1)`) to eliminate CPU thread oversubscription.",
                "To distinguish Storage IO wait vs. CPU video/image decoding vs. `collate_fn` pickle overhead vs. round-robin long-tail samples, capture a multi-process trace with `nsys profile --trace=cuda,nvtx,osrt --sample=process-tree` or merge worker timing traces.",
            ]

        return Finding(
            id="DATALOADER_STARVATION_1",
            category="DATALOADER_STARVATION",
            title=f"DataLoader starvation blocking main process ({wait_us/1000:.2f}ms GPU idle)",
            severity=classify_severity(est_gain_ms, ir.step_summary.total_time_ms),
            estimated_step_gain_ms=round(est_gain_ms, 2),
            critical_path_backed=cp_backed,
            summary=(
                f"Main training thread stalled waiting for DataLoader {ir.dataloader_call_count}x "
                f"(deduped main wait {ir.dataloader_wait_us/1000:.2f}ms, GPU starved {wait_us/1000:.2f}ms, "
                f"{share*100:.1f}% of window)."
            ),
            evidence=evidence,
            root_cause=(
                "Upstream DataLoader workers failed to deliver the next batch before the GPU finished "
                "the previous step, leaving the main process blocked waiting on the batch queue."
            ),
            recommendations=recs,
        )

    def _detect_worker_bottleneck(
        self,
        ir: UnifiedTraceIR,
        dl: DataLoaderProfile,
        main_starved: bool,
    ) -> Finding | None:
        """Detect slow DataLoader worker batch preparation (even when main-thread fetch is fast)."""
        if dl.worker_batch_count <= 0:
            return None
        # Trigger if max worker batch >= 500ms or median >= 200ms
        if dl.worker_fetch_max_us < 500_000.0 and dl.worker_fetch_median_us < 200_000.0:
            return None

        min_s = dl.worker_fetch_min_us / 1000_000.0
        med_s = dl.worker_fetch_median_us / 1000_000.0
        max_s = dl.worker_fetch_max_us / 1000_000.0
        num_workers = max(len(dl.worker_pids), 1)
        slowest = dl.slowest_batch

        # Severity reflects how severe worker latency is (seconds-scale reads = P0)
        if dl.worker_fetch_max_us >= 2_000_000.0 or dl.worker_fetch_median_us >= 1_000_000.0:
            severity = Severity.P0
        else:
            severity = Severity.P1

        # Steady-state per-step pipeline risk if prefetch drains (amortized across workers)
        est_gain_ms = round((dl.worker_fetch_median_us / num_workers) / 1000.0, 2)

        gpu_idle_note = (
            f", actual GPU idle overlap {dl.main_gpu_idle_us/1000:.2f}ms"
            if dl.main_gpu_idle_us is not None
            else ""
        )
        main_note = (
            f"main-thread wait was already observed ({dl.main_wait_us/1000:.2f}ms across {dl.main_wait_count} batches{gpu_idle_note})"
            if main_starved
            else f"main-thread batch fetch was fast during this window ({dl.main_wait_us/1000:.2f}ms across {dl.main_wait_count} batches{gpu_idle_note}, masked by prefetch)"
        )

        slowest_desc = ""
        slowest_ev: Dict[str, Any] = {}
        if slowest is not None:
            bid_str = f"Batch {slowest.batch_id}" if slowest.batch_id is not None else "Slowest batch"
            slowest_desc = (
                f" {bid_str} (worker `{slowest.worker_pid}`) took {slowest.fetch_us/1e6:.2f}s"
            )
            if slowest.get_data_info_us > 0:
                slowest_desc += (
                    f" (`get_data_info`: {slowest.get_data_info_us/1e6:.2f}s / {slowest.get_data_info_pct:.1f}%)"
                )
            if slowest.hotspot_chain:
                slowest_desc += f", hotspot chain: `{slowest.hotspot_chain}`"
                if slowest.top_inner_us > 0:
                    slowest_desc += f" (leaf self-time: {slowest.top_inner_us/1e6:.2f}s)"
            elif slowest.top_inner_op and slowest.top_inner_us > 0:
                slowest_desc += f", dominated by `{slowest.top_inner_op}` ({slowest.top_inner_us/1e6:.2f}s self)"
            slowest_desc += "."

            slowest_ev = {
                "batch_id": slowest.batch_id,
                "worker_pid": slowest.worker_pid,
                "fetch_s": round(slowest.fetch_us / 1e6, 2),
                "get_data_info_s": round(slowest.get_data_info_us / 1e6, 2),
                "get_data_info_pct": round(slowest.get_data_info_pct, 1),
                "collate_ms": round(slowest.collate_us / 1000.0, 2),
                "io_read_s": round(slowest.io_read_us / 1e6, 2),
                "top_inner_op": slowest.top_inner_op,
                "top_inner_self_s": round(slowest.top_inner_us / 1e6, 2),
                "hotspot_chain": slowest.hotspot_chain,
            }

        gdi_range_str = (
            f" with {dl.get_data_info_share_min_pct:.0f}%–{dl.get_data_info_share_max_pct:.0f}% spent in `dataset/get_data_info`"
            if dl.get_data_info_share_max_pct > 0
            else ""
        )

        return Finding(
            id="DATALOADER_WORKER_BOTTLENECK_1",
            category="DATALOADER_WORKER_BOTTLENECK",
            title=(
                f"Slow DataLoader worker reads ({min_s:.2f}s–{max_s:.2f}s/batch"
                + (
                    "; main-thread fetch fast in this window"
                    if not main_starved
                    else ""
                )
                + ")"
            ),
            severity=severity,
            estimated_step_gain_ms=est_gain_ms,
            critical_path_backed=False,
            summary=(
                f"Across {len(dl.worker_pids)} worker(s) and {dl.worker_batch_count} fetched batch(es), "
                f"worker batch fetch took {min_s:.2f}s–{max_s:.2f}s (median {med_s:.2f}s){gdi_range_str}.{slowest_desc} "
                f"Note: {main_note}."
            ),
            evidence={
                "main_pid": dl.main_pid,
                "main_starved": main_starved,
                "main_wait_count": dl.main_wait_count,
                "main_wait_ms": round(dl.main_wait_us / 1000.0, 2),
                "main_gpu_idle_ms": round(dl.main_gpu_idle_us / 1000.0, 2) if dl.main_gpu_idle_us is not None else None,
                "worker_count": len(dl.worker_pids),
                "worker_pids": dl.worker_pids,
                "worker_batch_count": dl.worker_batch_count,
                "worker_fetch_min_s": round(min_s, 2),
                "worker_fetch_median_s": round(med_s, 2),
                "worker_fetch_max_s": round(max_s, 2),
                "get_data_info_share_pct_range": [
                    dl.get_data_info_share_min_pct,
                    dl.get_data_info_share_max_pct,
                ],
                "collate_total_ms": round(dl.collate_total_us / 1000.0, 2),
                "slowest_batch": slowest_ev,
                "top_worker_inner_ops": dl.top_worker_inner_ops,
            },
            root_cause=_infer_worker_root_cause(dl),
            recommendations=_worker_aware_recommendations(dl),
        )


def _is_main_dl_gap(covering_op: str | None, call_stack: str | None) -> bool:
    combined = f"{covering_op or ''} {call_stack or ''}".lower()
    if not combined.strip():
        return False
    if "worker" in combined or "get_data_info" in combined or "collate" in combined:
        return False
    return "dataloader" in combined or "main dataloader wait" in combined


def _infer_worker_root_cause(dl: DataLoaderProfile) -> str:
    has_io = (dl.slowest_batch is not None and dl.slowest_batch.io_read_us > 0) or any(
        op.get("is_io_read") for op in dl.top_worker_inner_ops
    )
    if has_io and dl.get_data_info_share_max_pct >= 50.0:
        return (
            "DataLoader worker bottleneck is dominated by synchronous file/storage I/O inside "
            "`dataset/get_data_info` (e.g., `BufferedReader.read`), creating multi-second batch "
            "fetch latency and heavy long-tail variance across workers."
        )
    if dl.get_data_info_share_max_pct >= 50.0:
        return (
            "DataLoader worker batch preparation spends a large share of time in `dataset/get_data_info` "
            "(no direct file-read leaf frames were verified inside `get_data_info`; inspect `get_data_info` "
            "internals to separate storage I/O from deserialization/decoding/CPU preprocessing)."
        )
    return (
        "DataLoader workers take hundreds of milliseconds to seconds per batch; once prefetch "
        "buffers drain or GPU speed improves, workers will directly starve the training loop."
    )


def _worker_aware_recommendations(dl: DataLoaderProfile) -> List[str]:
    recs: List[str] = []
    has_io = (dl.slowest_batch is not None and dl.slowest_batch.io_read_us > 0) or any(
        op.get("is_io_read") for op in dl.top_worker_inner_ops
    )
    if has_io:
        recs.append(
            "Eliminate per-sample small/random file reads inside `get_data_info` (`BufferedReader.read`): "
            "pack sample metadata/infos into a contiguous LMDB, Parquet, WebDataset shard, or memory-mapped index."
        )
        recs.append(
            "Stage hot dataset shards or metadata index onto local NVMe SSD / RAM disk (`/dev/shm`) "
            "to avoid remote NAS/OSS read spikes and multi-second long tails."
        )
    if dl.get_data_info_share_max_pct >= 50.0:
        recs.append(
            "Preload or lazily shard compact index metadata into memory once at worker startup "
            "(with copy-on-write / shared Arrow/NumPy buffers to avoid per-worker RAM blowup)."
        )
    recs.append(
        "Avoid round-robin head-of-line blocking from slow batches by balancing sample sizes or "
        "decoupling async I/O prefetch threads inside workers, then tune `num_workers` and `prefetch_factor`."
    )
    return recs
