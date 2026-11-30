"""Markdown and JSON report generators for TraceSieve."""

from __future__ import annotations

from typing import List

from .schema import ComparisonReport, DiagnosisReport, Finding, Severity

_BADGE = {
    Severity.P0: "🔴 P0",
    Severity.P1: "🟠 P1",
    Severity.P2: "🟡 P2",
}


def render_markdown_report(report: DiagnosisReport) -> str:
    """Render a stakeholder-ready Markdown diagnosis report."""
    ir = report.ir
    s = ir.step_summary
    cp = ir.critical_path
    caps = ir.capabilities

    lines: List[str] = [
        "# TraceSieve Diagnosis Report",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Source Trace(s)**: `{len(ir.source_paths)}` rank(s) (focus rank `{ir.primary_rank}`)",
        f"- **Engines Active**: HTA=`{caps.hta_available}` | TraceLens=`{caps.tracelens_available}` | Critical Path=`{cp.succeeded}`",
        f"- **Trace Features**: Shapes=`{caps.has_input_shapes}` | Python Stacks=`{caps.has_python_stacks}` | NCCL=`{caps.has_nccl_events}` | CUDA Sync=`{caps.has_cuda_sync_events}`",
        "",
        "| Metric | Value | Share |",
        "| :--- | ---: | ---: |",
        f"| Total Analyzed Window | `{s.total_time_ms:.2f} ms` | `100.0%` |",
        f"| GPU Compute Time | `{s.compute_us / 1000:.2f} ms` | `{s.compute_pct:.1f}%` |",
        f"| Exposed Communication | `{s.exposed_comm_us / 1000:.2f} ms` | `{s.exposed_comm_pct:.1f}%` |",
        f"| Overlapped Communication | `{s.overlapped_comm_us / 1000:.2f} ms` | `{(s.overlapped_comm_us / s.total_time_us * 100.0) if s.total_time_us > 0 else 0.0:.1f}%` |",
        f"| True GPU Idle Time | `{s.true_idle_us / 1000:.2f} ms` | `{s.idle_pct:.1f}%` |",
        f"| DataLoader Main-Thread Wait | `{ir.dataloader_wait_us / 1000:.2f} ms` | `{(ir.dataloader_wait_us / s.total_time_us * 100.0) if s.total_time_us > 0 else 0.0:.1f}%` |",
        "",
    ]

    if cp.succeeded and cp.bound_breakdown_pct:
        lines.extend(
            [
                "### HTA Critical Path Boundedness",
                "",
                "| Critical Path Component | Share (%) |",
                "| :--- | ---: |",
            ]
        )
        for k, v in sorted(cp.bound_breakdown_pct.items(), key=lambda x: -x[1]):
            lines.append(f"| `{k}` | `{v:.2f}%` |")
        lines.append("")

    if ir.straggler_info.analyzed and ir.straggler_info.potential_straggler_ranks:
        lines.append(
            f"- **Multi-Rank Straggler Candidates**: `{ir.straggler_info.potential_straggler_ranks}`"
            + (
                f" (max NCCL skew: `{ir.straggler_info.max_comm_skew_us / 1000:.2f} ms`)"
                if ir.straggler_info.max_comm_skew_us > 0
                else ""
            )
        )
        lines.append("")

    cp_prof = ir.compute_path_profile
    flagged_families = [
        fam for fam in cp_prof.families if fam.total_scalar_simt_kernel_count > 0
    ]
    if flagged_families:
        lines.extend(
            [
                "### Compute Execution Path Breakdown (Scalar/SIMT vs. Total Linked Op GPU Time)",
                "",
                "| Compute Family | Direction | Total Linked Op GPU | Matched Scalar/SIMT Kernels | Scalar/SIMT GPU Time | Scalar Share | Tensor Core GPU Time |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for fam in flagged_families[:4]:
            for label, dp in (("Forward", fam.forward), ("Backward", fam.backward), ("Unknown", fam.unknown)):
                if dp is None or dp.all_linked_kernel_count == 0:
                    continue
                lines.append(
                    f"| `{fam.family}` ({fam.backend}) | `{label}` "
                    f"| `{dp.op_total_gpu_us / 1e6:.2f}s` (`{dp.all_linked_kernel_count}` kernels) "
                    f"| `{dp.scalar_simt_kernel_count}` | `{dp.scalar_simt_total_us / 1e6:.2f}s` "
                    f"| `{dp.scalar_simt_share_of_op_gpu_pct:.1f}%` | `{dp.tensor_core_total_us / 1e6:.2f}s` |"
                )
        lines.append("")
        for fam in flagged_families[:4]:
            for label, dp in (("Forward", fam.forward), ("Backward", fam.backward), ("Unknown", fam.unknown)):
                if dp is None or not dp.scalar_simt_kernels:
                    continue
                lines.append(f"- **`{fam.family}` {label} Matched Scalar/SIMT Kernels**:")
                for k in dp.scalar_simt_kernels[:10]:
                    lines.append(
                        f"  - `{k.kernel_name}`: `{k.count}x`, total `{k.total_us / 1000:.2f} ms` (avg `{k.avg_us / 1000:.3f} ms`)"
                    )
        lines.append(
            "- *Note*: Kernel names identify the dispatched execution path (scalar/SIMT vs. Tensor Core); "
            "actual Tensor Core utilization must be measured with hardware counters (e.g., Nsight Compute / `ncu`)."
        )
        lines.append("")

    ckpt = ir.checkpoint_profile
    if ckpt.save_count > 0:
        step_note = (
            f" across `{ckpt.profiled_step_count}` profiled iteration(s) (`{ckpt.saves_per_step_ratio:.2f}` saves/iter)"
            if ckpt.profiled_step_count > 0
            else ""
        )
        lines.extend(
            [
                "### Checkpoint Save Overhead",
                "",
                f"- **Checkpoint Saves**: `{ckpt.save_count}` save(s){step_note}",
                f"- **Duration**: `{ckpt.min_save_us / 1e6:.2f}s` – `{ckpt.max_save_us / 1e6:.2f}s`/save "
                f"(median `{ckpt.median_save_us / 1e6:.2f}s`, total `{ckpt.total_save_us / 1e6:.2f}s`)",
                f"- **D2H Copy / File Write / GPU Idle**: D2H `{ckpt.total_d2h_us / 1000:.1f} ms` | "
                f"Write `{ckpt.total_io_write_us / 1000:.1f} ms` | GPU idle `{ckpt.total_gpu_idle_us / 1e6:.2f}s`",
                "",
            ]
        )

    dl = ir.dataloader_profile
    if dl.worker_batch_count > 0:
        slowest = dl.slowest_batch
        lines.extend(
            [
                "### DataLoader Main vs. Worker Breakdown",
                "",
                f"- **Main-Process Wait (deduped)**: `{dl.main_wait_count}` batch(es), `{dl.main_wait_us / 1000:.2f} ms`"
                + (
                    f" (actual GPU idle overlap: `{dl.main_gpu_idle_us / 1000:.2f} ms`)"
                    if dl.main_gpu_idle_us is not None
                    else ""
                ),
                f"- **Worker Batch Fetch ({len(dl.worker_pids)} worker(s), {dl.worker_batch_count} batch(es))**: "
                f"`{dl.worker_fetch_min_us / 1e6:.2f}s` – `{dl.worker_fetch_max_us / 1e6:.2f}s` "
                f"(median `{dl.worker_fetch_median_us / 1e6:.2f}s`)",
            ]
        )
        if dl.get_data_info_share_max_pct > 0:
            lines.append(
                f"- **`dataset/get_data_info` Share**: `{dl.get_data_info_share_min_pct:.1f}%` – `{dl.get_data_info_share_max_pct:.1f}%`"
            )
        if slowest is not None:
            bid_label = f"Batch {slowest.batch_id}" if slowest.batch_id is not None else "Slowest"
            detail = f"- **Slowest Worker Batch**: `{bid_label}` (`{slowest.worker_pid}`) = `{slowest.fetch_us / 1e6:.2f}s`"
            if slowest.get_data_info_us > 0:
                detail += f" | `get_data_info`: `{slowest.get_data_info_us / 1e6:.2f}s` ({slowest.get_data_info_pct:.1f}%)"
            if slowest.hotspot_chain:
                detail += f" | hotspot chain: `{slowest.hotspot_chain}` (`{slowest.top_inner_us / 1e6:.2f}s` self)"
            elif slowest.top_inner_op and slowest.top_inner_us > 0:
                detail += f" | top inner: `{slowest.top_inner_op}` (`{slowest.top_inner_us / 1e6:.2f}s` self)"
            lines.append(detail)
        lines.append("")

    lines.extend(["## 2. Prioritized Bottleneck Findings", ""])

    if not report.findings:
        lines.append("✅ No major performance bottlenecks crossed the alert thresholds for this trace.")
        lines.append("")
    else:
        lines.extend(
            [
                "| Priority | Category | Est. Step Gain | CP-Backed | Finding |",
                "| :--- | :--- | ---: | :---: | :--- |",
            ]
        )
        for f in report.findings:
            cp_flag = "✅" if f.critical_path_backed else "—"
            lines.append(
                f"| {_BADGE[f.severity]} | `{f.category}` | `~{f.estimated_step_gain_ms:.2f} ms` | {cp_flag} | {f.title} |"
            )
        lines.append("")

        for f in report.findings:
            lines.extend(_render_finding_detail(f))

    if ir.warnings or cp.notes:
        lines.extend(["## 3. Diagnostic Notes & Fallbacks", ""])
        for note in cp.notes + ir.warnings:
            lines.append(f"- {note}")
        lines.append("")

    return "\n".join(lines)


def _render_finding_detail(f: Finding) -> List[str]:
    lines = [
        f"### {_BADGE[f.severity]} {f.title}",
        "",
        f"- **Summary**: {f.summary}",
        f"- **Estimated Step-Time Gain**: `~{f.estimated_step_gain_ms:.2f} ms` "
        + ("*(weighted by HTA Critical Path)*" if f.critical_path_backed else "*(heuristic without full CP graph)*"),
        f"- **Root Cause**: {f.root_cause}",
        "- **Key Evidence**:",
    ]
    for k, v in f.evidence.items():
        lines.append(f"  - `{k}`: `{v}`")

    if f.recommendations:
        lines.append("- **Recommended Actions**:")
        for rec in f.recommendations:
            lines.append(f"  - {rec}")

    if f.anti_recommendations:
        lines.append("- **Pitfalls to Avoid**:")
        for anti in f.anti_recommendations:
            lines.append(f"  - ⚠️ {anti}")

    lines.append("")
    return lines


def render_comparison_markdown(comp: ComparisonReport) -> str:
    """Render an A/B before-vs-after trace comparison report."""
    lines: List[str] = [
        f"# TraceSieve A/B Comparison: {comp.baseline_label} vs. {comp.candidate_label}",
        "",
        "## 1. Metric Delta Summary",
        "",
        f"| Metric | {comp.baseline_label} | {comp.candidate_label} | Delta | Change (%) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for m in comp.metric_diffs:
        sign = "+" if m.delta > 0 else ""
        lines.append(
            f"| {m.metric} | `{m.baseline:.2f} {m.unit}` | `{m.candidate:.2f} {m.unit}` "
            f"| `{sign}{m.delta:.2f} {m.unit}` | `{sign}{m.delta_pct:.1f}%` |"
        )
    lines.extend(
        [
            "",
            "## 2. Bottleneck Status Transition",
            "",
            f"- **Resolved Bottlenecks**: `{comp.resolved_categories or ['None']}`",
            f"- **Remaining Bottlenecks**: `{comp.remaining_categories or ['None']}`",
            f"- **Newly Introduced Bottlenecks**: `{comp.new_categories or ['None']}`",
            "",
        ]
    )
    return "\n".join(lines)
