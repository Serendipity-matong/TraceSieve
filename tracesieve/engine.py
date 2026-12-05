"""Core TraceSieve fusion orchestrator: combines HTA macro views with TraceLens micro views."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from .adapters import run_hta_analysis, run_tracelens_analysis
from .core.intervals import interval_overlap_us
from .core.loader import discover_trace_files, pick_steady_state_step, probe_capabilities
from .detectors import DEFAULT_DETECTORS, BaseDetector
from .schema import (
    ComparisonMetricDiff,
    ComparisonReport,
    DiagnosisReport,
    Finding,
    Severity,
    UnifiedTraceIR,
)

_SEVERITY_ORDER = {Severity.P0: 0, Severity.P1: 1, Severity.P2: 2}


def analyze_trace(
    trace_path: str | Path,
    rank: Optional[int] = None,
    step: Optional[int] = None,
    annotation: Optional[str] = None,
    use_hta: bool = True,
    detectors: Optional[List[BaseDetector]] = None,
) -> DiagnosisReport:
    """Analyze a single PyTorch Kineto trace file or multi-rank trace directory."""
    rank_files = discover_trace_files(trace_path)
    primary_rank = rank if (rank is not None and rank in rank_files) else sorted(rank_files.keys())[0]

    caps, raw_trace = probe_capabilities(rank_files, primary_rank)
    chosen_step, _ = pick_steady_state_step(caps.profiler_steps, step)

    # 1. Macro analysis via HTA (critical path + multi-rank straggler)
    hta_res = (
        run_hta_analysis(
            rank_files=rank_files,
            primary_rank=primary_rank,
            capabilities=caps,
            requested_step=chosen_step,
            annotation=annotation,
            pin_rank=(rank is not None),
        )
        if use_hta
        else None
    )

    # If HTA flagged a straggler rank and user didn't pin a rank, focus micro-analysis on that rank
    focus_rank = primary_rank
    if rank is None and hta_res and hta_res.straggler_info.potential_straggler_ranks:
        cand = hta_res.straggler_info.potential_straggler_ranks[0]
        if cand in rank_files:
            focus_rank = cand

    if focus_rank == primary_rank:
        focus_caps, focus_raw = caps, raw_trace
    else:
        focus_caps, focus_raw = probe_capabilities(rank_files, focus_rank)

    # 2. Micro analysis via TraceLens (Trace2Tree, IdleTimeAnalyser, Op+Shape agg, NCCL skew)
    tl_res = run_tracelens_analysis(
        rank_files=rank_files,
        primary_rank=focus_rank,
        capabilities=focus_caps,
        raw_trace=focus_raw,
    )
    tl_res.step_summary.step_id = chosen_step

    # 3. Fuse HTA Critical Path onto TraceLens ops, idle gaps, and DataLoader intervals
    ir = UnifiedTraceIR(
        source_paths=[rank_files[r] for r in sorted(rank_files.keys())],
        primary_rank=focus_rank,
        capabilities=focus_caps,
        step_summary=tl_res.step_summary,
        idle_gaps=tl_res.idle_gaps,
        op_aggregates=tl_res.op_aggregates,
        dataloader_profile=tl_res.dataloader_profile,
        checkpoint_profile=tl_res.checkpoint_profile,
        compute_path_profile=tl_res.compute_path_profile,
        dataloader_wait_us=tl_res.dataloader_wait_us,
        dataloader_call_count=tl_res.dataloader_call_count,
        warnings=list(tl_res.warnings),
    )

    # Compute exact GPU-idle time during main-process DataLoader waits:
    # For each main wait [s, e], idle_during_wait = (e - s) - overlap([s, e], gpu_busy_intervals).
    # This handles both mid-step overlaps with busy GPU kernels AND leading waits before the first kernel.
    if tl_res.dataloader_intervals:
        if tl_res.gpu_busy_intervals:
            ir.dataloader_profile.main_gpu_idle_us = sum(
                max(0.0, (e - s) - interval_overlap_us(s, e, tl_res.gpu_busy_intervals))
                for s, e in tl_res.dataloader_intervals
            )
        elif ir.idle_gaps:
            sorted_gaps = sorted((g.start_us, g.end_us) for g in ir.idle_gaps if g.dur_us > 0)
            ir.dataloader_profile.main_gpu_idle_us = sum(
                interval_overlap_us(s, e, sorted_gaps) for s, e in tl_res.dataloader_intervals
            )

    # Compute exact GPU-idle time during each model checkpoint save
    if ir.checkpoint_profile.saves:
        sorted_gaps = (
            sorted((g.start_us, g.end_us) for g in ir.idle_gaps if g.dur_us > 0)
            if not tl_res.gpu_busy_intervals and ir.idle_gaps
            else []
        )
        total_ckpt_idle = 0.0
        for save in ir.checkpoint_profile.saves:
            if tl_res.gpu_busy_intervals:
                save.gpu_idle_us = max(
                    0.0,
                    save.dur_us - interval_overlap_us(save.start_us, save.end_us, tl_res.gpu_busy_intervals),
                )
            elif sorted_gaps:
                save.gpu_idle_us = interval_overlap_us(save.start_us, save.end_us, sorted_gaps)
            total_ckpt_idle += save.gpu_idle_us
        ir.checkpoint_profile.total_gpu_idle_us = total_ckpt_idle

    if hta_res is not None:
        ir.critical_path = hta_res.critical_path
        ir.straggler_info = hta_res.straggler_info
        ir.warnings.extend(hta_res.warnings)

        # Backfill step_summary from HTA temporal breakdown if TraceLens timeline was empty
        if ir.step_summary.total_time_us <= 0 and focus_rank in hta_res.temporal_by_rank:
            tb = hta_res.temporal_by_rank[focus_rank]
            ir.step_summary.total_time_us = tb["total_us"]
            ir.step_summary.compute_us = tb["compute_us"]
            ir.step_summary.exposed_comm_us = tb["non_compute_us"]
            ir.step_summary.true_idle_us = tb["idle_us"]

        if hta_res.critical_path.succeeded and hta_res.critical_path.rank == focus_rank:
            _align_critical_path(ir, hta_res.cp_correlations, hta_res.critical_path.cp_intervals, tl_res)
            if hta_res.cp_data_loading_us > ir.dataloader_cp_us:
                ir.dataloader_cp_us = hta_res.cp_data_loading_us
        elif hta_res.critical_path.succeeded and hta_res.critical_path.rank != focus_rank:
            ir.warnings.append(
                f"Skipped HTA critical-path alignment because HTA ran on rank {hta_res.critical_path.rank} "
                f"while TraceLens focused on rank {focus_rank}."
            )

    if tl_res.max_comm_skew_us > 0:
        ir.straggler_info.max_comm_skew_us = tl_res.max_comm_skew_us
        ir.straggler_info.worst_collective_name = tl_res.worst_collective_name
    if tl_res.top_comm_kernels:
        ir.straggler_info.total_comm_kernel_count = tl_res.total_comm_kernel_count
        ir.straggler_info.top_comm_kernels = tl_res.top_comm_kernels

    # 4. Run pluggable bottleneck detectors on UnifiedTraceIR
    active_detectors = detectors if detectors is not None else DEFAULT_DETECTORS
    findings: List[Finding] = []
    for det in active_detectors:
        findings.extend(det.detect(ir))

    findings.sort(key=lambda f: (_SEVERITY_ORDER[f.severity], -f.estimated_step_gain_ms))
    return DiagnosisReport(ir=ir, findings=findings)


def compare_traces(
    baseline_path: str | Path,
    candidate_path: str | Path,
    baseline_label: str = "Baseline",
    candidate_label: str = "Optimized",
    use_hta: bool = True,
) -> ComparisonReport:
    """Compare two traces (e.g., before vs. after Ragged Padding optimization)."""
    base_rep = analyze_trace(baseline_path, use_hta=use_hta)
    cand_rep = analyze_trace(candidate_path, use_hta=use_hta)

    b_sum = base_rep.ir.step_summary
    c_sum = cand_rep.ir.step_summary

    b_launches = sum(o.total_kernel_launches for o in base_rep.ir.op_aggregates)
    c_launches = sum(o.total_kernel_launches for o in cand_rep.ir.op_aggregates)
    b_syncs = sum(1 for g in base_rep.ir.idle_gaps if g.drain_type == "sync_drain" or g.sync_call_name)
    c_syncs = sum(1 for g in cand_rep.ir.idle_gaps if g.drain_type == "sync_drain" or g.sync_call_name)

    metric_specs = [
        ("Total Window Time", b_sum.total_time_ms, c_sum.total_time_ms, "ms"),
        ("GPU Compute Time", b_sum.compute_us / 1000.0, c_sum.compute_us / 1000.0, "ms"),
        ("True GPU Idle Time", b_sum.true_idle_us / 1000.0, c_sum.true_idle_us / 1000.0, "ms"),
        ("Exposed Comm Time", b_sum.exposed_comm_us / 1000.0, c_sum.exposed_comm_us / 1000.0, "ms"),
        ("DataLoader Wait", base_rep.ir.dataloader_wait_us / 1000.0, cand_rep.ir.dataloader_wait_us / 1000.0, "ms"),
        ("Tracked Kernel Launches", float(b_launches), float(c_launches), "count"),
        ("Sync Drain Events", float(b_syncs), float(c_syncs), "count"),
    ]

    diffs: List[ComparisonMetricDiff] = []
    for name, bv, cv, unit in metric_specs:
        delta = cv - bv
        pct = (delta / bv * 100.0) if bv > 0 else 0.0
        diffs.append(
            ComparisonMetricDiff(
                metric=name,
                baseline=round(bv, 2),
                candidate=round(cv, 2),
                delta=round(delta, 2),
                delta_pct=round(pct, 1),
                unit=unit,
            )
        )

    base_cats = {f.category for f in base_rep.findings}
    cand_cats = {f.category for f in cand_rep.findings}

    return ComparisonReport(
        baseline_label=baseline_label,
        candidate_label=candidate_label,
        baseline_report=base_rep,
        candidate_report=cand_rep,
        metric_diffs=diffs,
        resolved_categories=sorted(base_cats - cand_cats),
        remaining_categories=sorted(base_cats & cand_cats),
        new_categories=sorted(cand_cats - base_cats),
    )


def _align_critical_path(ir: UnifiedTraceIR, cp_corrs, cp_intervals: List[Tuple[float, float]], tl_res) -> None:
    """Map HTA critical-path correlation IDs and time intervals onto TraceLens entities."""
    # 1. Align op aggregates via GPU kernel correlation IDs (offset-proof!)
    for op in ir.op_aggregates:
        key = (op.op_name, op.call_site)
        gpu_events = tl_res.op_gpu_events.get(key, [])
        cp_us = 0.0
        for gts, gdur, corr in gpu_events:
            if corr > 0 and corr in cp_corrs:
                cp_us += gdur
            elif cp_intervals and interval_overlap_us(gts, gts + gdur, cp_intervals) > 0.5 * gdur:
                cp_us += gdur
        op.cp_gpu_us = cp_us
        op.cp_ratio = (cp_us / op.total_gpu_us) if op.total_gpu_us > 0 else 0.0

    # 2. Align idle gaps via interval overlap with HTA critical path
    if cp_intervals:
        for gap in ir.idle_gaps:
            ov = interval_overlap_us(gap.start_us, gap.end_us, cp_intervals)
            gap.cp_overlap_ratio = (ov / gap.dur_us) if gap.dur_us > 0 else 0.0
            gap.on_critical_path = gap.cp_overlap_ratio >= 0.3

        # 3. Align DataLoader wait intervals with critical path
        ir.dataloader_cp_us = sum(
            interval_overlap_us(s, e, cp_intervals) for s, e in tl_res.dataloader_intervals
        )
