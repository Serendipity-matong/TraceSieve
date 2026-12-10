"""Multi-rank straggler & exposed collective communication bottleneck detector."""

from __future__ import annotations

from typing import List

from ..schema import Finding, UnifiedTraceIR
from .base import BaseDetector, classify_severity


class StragglerCommDetector(BaseDetector):
    name = "straggler_comm"

    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        findings: List[Finding] = []
        total_us = ir.step_summary.total_time_us
        exposed_comm_us = ir.step_summary.exposed_comm_us
        s = ir.straggler_info

        # 1. Exposed communication / low overlap (require >= 10% share AND >= 0.5ms absolute floor)
        if total_us > 0 and (exposed_comm_us / total_us) >= 0.10 and exposed_comm_us >= 500.0:
            est_gain_ms = (0.50 * exposed_comm_us) / 1000.0
            overlap_pct = s.comm_comp_overlap_pct_by_rank.get(ir.primary_rank)
            top_comm = s.top_comm_kernels[0] if s.top_comm_kernels else None
            is_latency_bound_small_msg = (
                top_comm is not None and top_comm.count >= 100 and top_comm.avg_us < 200.0
            )

            top_comm_phrase = ""
            if top_comm is not None:
                top_comm_phrase = (
                    f" Top collective kernel: `{top_comm.kernel_name}` "
                    f"({top_comm.count}x, {top_comm.total_us / 1000:.2f}ms total, avg {top_comm.avg_us:.1f}us/call)."
                )

            evidence = {
                "exposed_comm_ms": round(exposed_comm_us / 1000.0, 2),
                "exposed_comm_pct": round(exposed_comm_us / total_us * 100.0, 1),
                "overlapped_comm_ms": round(ir.step_summary.overlapped_comm_us / 1000.0, 2),
                "comm_comp_overlap_pct": overlap_pct,
                "total_comm_kernel_count": s.total_comm_kernel_count,
                "top_comm_kernels": [
                    {
                        "kernel_name": k.kernel_name,
                        "count": k.count,
                        "total_ms": round(k.total_us / 1000.0, 2),
                        "avg_us": round(k.avg_us, 1),
                    }
                    for k in s.top_comm_kernels[:5]
                ],
                "potential_straggler_ranks": s.potential_straggler_ranks,
                "comm_comp_overlap_pct_by_rank": s.comm_comp_overlap_pct_by_rank,
                "max_comm_skew_ms": round(s.max_comm_skew_us / 1000.0, 2),
                "worst_collective": s.worst_collective_name or (top_comm.kernel_name if top_comm else None),
            }
            if not s.analyzed:
                evidence["visibility_note"] = (
                    "Single-rank trace: per-kernel collective breakdown is measured on this rank; "
                    "upload multi-rank traces to quantify cross-rank straggler skew."
                )

            if is_latency_bound_small_msg:
                root_cause = (
                    "High frequency of microsecond-scale collective kernels indicates latency-bound small-message "
                    "communication overhead (e.g., frequent ring AllReduces per layer) rather than pure bandwidth saturation."
                )
                recs = [
                    "Reduce collective frequency or participating TP group size (e.g., lower TP degree + higher DP/EP) where memory permits.",
                    "Enable low-latency custom/IPC all-reduce or NVLS/tree collectives if your interconnect and TP size support them, instead of falling back to ring LL kernels.",
                    "Fuse/coalesce adjacent small collectives or overlap communication with compute (async TP / gradient bucketing).",
                ]
            else:
                root_cause = (
                    "Collective communication is either poorly overlapped with computation, "
                    "or fast ranks are idling inside NCCL waiting for a slower straggler rank (sync skew)."
                )
                recs = [
                    "Check straggler ranks first: if one rank enters NCCL late, fix its DataLoader/variable-length load imbalance before tuning NCCL.",
                    "Enable gradient bucketing / async comm overlap (DDP `bucket_cap_mb`, FSDP2 prefetch/backward overlap, or Megatron `--overlap-grad-reduce`).",
                    "Inspect NCCL topology (NVLink vs PCIe/RDMA) and verify collective message sizes aren't fragmented into tiny all-reduces.",
                ]

            cp_comm_backed = (
                ir.critical_path.succeeded
                and ir.critical_path.bound_breakdown_pct.get("gpu_communication", 0.0) > 0.0
            )
            findings.append(
                Finding(
                    id="STRAGGLER_COMM_1",
                    category="STRAGGLER_COMM",
                    title=f"High exposed communication ({exposed_comm_us/1000:.2f}ms, {exposed_comm_us/total_us*100:.1f}% of step)",
                    severity=classify_severity(est_gain_ms, ir.step_summary.total_time_ms),
                    estimated_step_gain_ms=round(est_gain_ms, 2),
                    critical_path_backed=cp_comm_backed,
                    summary=(
                        f"Exposed (non-overlapped) collective communication consumes {exposed_comm_us/1000:.2f}ms "
                        f"({exposed_comm_us/total_us*100:.1f}% of total window)"
                        + (f", comm-comp overlap = {overlap_pct:.1f}%." if overlap_pct is not None else ".")
                        + top_comm_phrase
                    ),
                    evidence=evidence,
                    root_cause=root_cause,
                    recommendations=recs,
                )
            )
        if s.analyzed and s.potential_straggler_ranks and s.max_comm_skew_us >= 2000.0:
            est_gain_ms = (0.70 * s.max_comm_skew_us) / 1000.0
            findings.append(
                Finding(
                    id="STRAGGLER_COMM_SKEW",
                    category="STRAGGLER_COMM",
                    title=f"Multi-rank straggler skew detected on rank(s) {s.potential_straggler_ranks}",
                    severity=classify_severity(est_gain_ms, ir.step_summary.total_time_ms),
                    estimated_step_gain_ms=round(est_gain_ms, 2),
                    critical_path_backed=False,
                    summary=(
                        f"Multi-rank analysis identified potential straggler rank(s) {s.potential_straggler_ranks}; "
                        f"collective skew reached {s.max_comm_skew_us/1000:.2f}ms."
                    ),
                    evidence={
                        "potential_straggler_ranks": s.potential_straggler_ranks,
                        "max_comm_skew_ms": round(s.max_comm_skew_us / 1000.0, 2),
                        "worst_collective": s.worst_collective_name,
                    },
                    root_cause="Imbalanced compute/data loading across ranks causes fast ranks to block inside collective barriers.",
                    recommendations=[
                        "Inspect the flagged straggler rank's DataLoader latency and per-sample sequence/patch lengths.",
                        "Use length-balanced distributed samplers or dynamic micro-batch balancing across ranks.",
                    ],
                )
            )

        return findings
