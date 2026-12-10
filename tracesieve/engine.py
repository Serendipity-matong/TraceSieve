"""Core TraceSieve orchestrator powered exclusively by TraceSieve's native analyzers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .analyzers import (
    OpTreeResult,
    analyze_critical_path,
    analyze_distributed,
    analyze_timeline,
    build_op_tree,
    extract_checkpoint_profile,
    extract_comm_kernels,
    extract_compute_path_profile,
    extract_dataloader_profile,
)
from .core.intervals import interval_overlap_us
from .core.kineto import infer_main_pid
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
    enable_critical_path: bool = True,
    detectors: Optional[List[BaseDetector]] = None,
) -> DiagnosisReport:
    """Analyze a single PyTorch Kineto trace file or multi-rank trace directory."""
    rank_files = discover_trace_files(trace_path)
    primary_rank = rank if (rank is not None and rank in rank_files) else sorted(rank_files.keys())[0]

    caps, raw_trace = probe_capabilities(rank_files, primary_rank)
    primary_events = raw_trace.get("traceEvents", [])

    # 1. Multi-rank macro analysis (straggler detection, comm-comp overlap, collective skew)
    dist_res = (
        analyze_distributed(rank_files, preloaded_events={primary_rank: primary_events})
        if len(rank_files) > 1
        else None
    )

    # If multi-rank analysis flagged a straggler and user didn't pin a rank, focus micro-analysis there
    focus_rank = primary_rank
    if rank is None and dist_res and dist_res.straggler_info.potential_straggler_ranks:
        cand = dist_res.straggler_info.potential_straggler_ranks[0]
        if cand in rank_files:
            focus_rank = cand

    if focus_rank == primary_rank:
        focus_caps, focus_raw = caps, raw_trace
    else:
        focus_caps, focus_raw = probe_capabilities(rank_files, focus_rank)

    focus_events = focus_raw.get("traceEvents", [])
    chosen_step, chosen_step_idx = pick_steady_state_step(focus_caps.profiler_steps, step)

    # 2. Native single-rank analyzers (all sharing one parsed event list)
    main_pid = infer_main_pid(focus_events)
    dl_profile, dl_intervals = extract_dataloader_profile(focus_events, main_pid=main_pid)
    resolved_main_pid = dl_profile.main_pid or main_pid
    ckpt_profile = extract_checkpoint_profile(focus_events, main_pid=resolved_main_pid)
    compute_profile = extract_compute_path_profile(focus_events, main_pid=resolved_main_pid)
    comm_count, top_comm_kernels = extract_comm_kernels(focus_events)

    tl_res = analyze_timeline(
        focus_events,
        dataloader_intervals=dl_intervals,
        rank=focus_rank,
    )
    tl_res.step_summary.step_id = chosen_step
    op_res = build_op_tree(focus_events)

    # 3. Native step-scoped causal Critical Path DAG
    cp_res = (
        analyze_critical_path(
            focus_events,
            rank=focus_rank,
            annotation=annotation,
            instance_id=chosen_step_idx,
            main_pid=resolved_main_pid,
        )
        if enable_critical_path
        else None
    )

    # 4. Assemble UnifiedTraceIR
    ir = UnifiedTraceIR(
        source_paths=[rank_files[r] for r in sorted(rank_files.keys())],
        primary_rank=focus_rank,
        capabilities=focus_caps,
        step_summary=tl_res.step_summary,
        idle_gaps=tl_res.idle_gaps,
        op_aggregates=op_res.op_aggregates,
        dataloader_profile=dl_profile,
        checkpoint_profile=ckpt_profile,
        compute_path_profile=compute_profile,
        dataloader_wait_us=dl_profile.main_wait_us,
        dataloader_call_count=dl_profile.main_wait_count,
    )

    # Exact GPU-idle time during main-process DataLoader waits
    if dl_intervals:
        if tl_res.gpu_busy_intervals:
            ir.dataloader_profile.main_gpu_idle_us = sum(
                max(0.0, (e - s) - interval_overlap_us(s, e, tl_res.gpu_busy_intervals))
                for s, e in dl_intervals
            )
        elif ir.idle_gaps:
            sorted_gaps = sorted((g.start_us, g.end_us) for g in ir.idle_gaps if g.dur_us > 0)
            ir.dataloader_profile.main_gpu_idle_us = sum(
                interval_overlap_us(s, e, sorted_gaps) for s, e in dl_intervals
            )

    # Exact GPU-idle time during each model checkpoint save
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

    if dist_res is not None:
        ir.straggler_info = dist_res.straggler_info

    if top_comm_kernels:
        ir.straggler_info.total_comm_kernel_count = comm_count
        ir.straggler_info.top_comm_kernels = top_comm_kernels

    if cp_res is not None:
        ir.critical_path = cp_res.critical_path
        if cp_res.critical_path.succeeded and cp_res.critical_path.rank == focus_rank:
            _align_critical_path(
                ir,
                cp_res.cp_correlations,
                cp_res.critical_path.cp_intervals,
                op_res,
                dl_intervals,
            )
            if cp_res.cp_data_loading_us > ir.dataloader_cp_us:
                ir.dataloader_cp_us = cp_res.cp_data_loading_us
        elif cp_res.critical_path.succeeded and cp_res.critical_path.rank != focus_rank:
            ir.warnings.append(
                f"Skipped critical-path alignment because critical path ran on rank {cp_res.critical_path.rank} "
                f"while micro-analysis focused on rank {focus_rank}."
            )

    # 5. Run pluggable bottleneck detectors on UnifiedTraceIR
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
    enable_critical_path: bool = True,
) -> ComparisonReport:
    """Compare two traces (e.g., before vs. after optimization)."""
    base_rep = analyze_trace(baseline_path, enable_critical_path=enable_critical_path)
    cand_rep = analyze_trace(candidate_path, enable_critical_path=enable_critical_path)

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


def _align_critical_path(
    ir: UnifiedTraceIR,
    cp_corrs: Set[int],
    cp_intervals: List[Tuple[float, float]],
    op_res: OpTreeResult,
    dataloader_intervals: List[Tuple[float, float]],
) -> None:
    """Map critical-path correlation IDs and time intervals onto ops, idle gaps, and DataLoader waits."""
    for op in ir.op_aggregates:
        key = (op.op_name, op.call_site)
        gpu_events = op_res.op_gpu_events.get(key, [])
        cp_us = 0.0
        for gts, gdur, corr in gpu_events:
            if corr > 0 and corr in cp_corrs:
                cp_us += gdur
            elif cp_intervals and interval_overlap_us(gts, gts + gdur, cp_intervals) > 0.5 * gdur:
                cp_us += gdur
        op.cp_gpu_us = cp_us
        op.cp_ratio = (cp_us / op.total_gpu_us) if op.total_gpu_us > 0 else 0.0

    if cp_intervals:
        for gap in ir.idle_gaps:
            ov = interval_overlap_us(gap.start_us, gap.end_us, cp_intervals)
            gap.cp_overlap_ratio = (ov / gap.dur_us) if gap.dur_us > 0 else 0.0
            gap.on_critical_path = gap.cp_overlap_ratio >= 0.3

        ir.dataloader_cp_us = sum(
            interval_overlap_us(s, e, cp_intervals) for s, e in dataloader_intervals
        )
