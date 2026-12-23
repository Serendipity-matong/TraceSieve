"""Markdown and JSON report generators for TraceSieve (English `en` & Chinese `zh`)."""

from __future__ import annotations

from typing import List

from .i18n import (
    CATEGORY_LABELS_ZH,
    DIRECTION_LABELS_ZH,
    METRIC_LABELS_ZH,
    localize_finding,
    normalize_lang,
)
from ..schema import ComparisonReport, DiagnosisReport, Finding, Severity

_BADGE = {
    Severity.P0: "🔴 P0",
    Severity.P1: "🟠 P1",
    Severity.P2: "🟡 P2",
}


def _fmt_us(us: float) -> str:
    if us >= 1_000_000.0:
        return f"{us / 1e6:.2f}s"
    return f"{us / 1000.0:.2f}ms"


def _md_cell(text: str) -> str:
    """Escape pipe characters and newlines so dynamic names/annotations never break Markdown tables."""
    return str(text).replace("|", r"\|").replace("\r\n", " ").replace("\n", " ")


def render_markdown_report(report: DiagnosisReport, lang: str = "en") -> str:
    """Render a stakeholder-ready Markdown diagnosis report in English (`en`) or Chinese (`zh`)."""
    code = normalize_lang(lang)
    is_zh = code == "zh"
    ir = report.ir
    s = ir.step_summary
    cp = ir.critical_path
    caps = ir.capabilities

    ov_comm_pct = (s.overlapped_comm_us / s.total_time_us * 100.0) if s.total_time_us > 0 else 0.0
    dl_wait_pct = (ir.dataloader_wait_us / s.total_time_us * 100.0) if s.total_time_us > 0 else 0.0

    if is_zh:
        lines: List[str] = [
            "# TraceSieve 性能诊断报告",
            "",
            "## 1. 总览",
            "",
            f"- **来源 Trace**：共 `{len(ir.source_paths)}` 个 rank（重点分析 rank `{ir.primary_rank}`）",
            f"- **分析引擎**：TraceSieve Native | 关键路径分析=`{cp.succeeded}`",
            f"- **Trace 特征**：输入形状=`{caps.has_input_shapes}` | Python 调用栈=`{caps.has_python_stacks}` | NCCL=`{caps.has_nccl_events}` | CUDA 同步=`{caps.has_cuda_sync_events}`",
            "",
            "| 指标 | 数值 | 占比 |",
            "| :--- | ---: | ---: |",
            f"| 总分析窗口 | `{s.total_time_ms:.2f} ms` | `100.0%` |",
            f"| GPU 计算耗时 | `{s.compute_us / 1000:.2f} ms` | `{s.compute_pct:.1f}%` |",
            f"| 暴露通信耗时 | `{s.exposed_comm_us / 1000:.2f} ms` | `{s.exposed_comm_pct:.1f}%` |",
            f"| 重叠通信耗时 | `{s.overlapped_comm_us / 1000:.2f} ms` | `{ov_comm_pct:.1f}%` |",
            f"| 真实 GPU 空闲耗时 | `{s.true_idle_us / 1000:.2f} ms` | `{s.idle_pct:.1f}%` |",
            f"| DataLoader 主线程等待 | `{ir.dataloader_wait_us / 1000:.2f} ms` | `{dl_wait_pct:.1f}%` |",
            "",
        ]
    else:
        lines = [
            "# TraceSieve Diagnosis Report",
            "",
            "## 1. Executive Summary",
            "",
            f"- **Source Trace(s)**: `{len(ir.source_paths)}` rank(s) (focus rank `{ir.primary_rank}`)",
            f"- **Analysis Engine**: TraceSieve Native | Critical Path=`{cp.succeeded}`",
            f"- **Trace Features**: Shapes=`{caps.has_input_shapes}` | Python Stacks=`{caps.has_python_stacks}` | NCCL=`{caps.has_nccl_events}` | CUDA Sync=`{caps.has_cuda_sync_events}`",
            "",
            "| Metric | Value | Share |",
            "| :--- | ---: | ---: |",
            f"| Total Analyzed Window | `{s.total_time_ms:.2f} ms` | `100.0%` |",
            f"| GPU Compute Time | `{s.compute_us / 1000:.2f} ms` | `{s.compute_pct:.1f}%` |",
            f"| Exposed Communication | `{s.exposed_comm_us / 1000:.2f} ms` | `{s.exposed_comm_pct:.1f}%` |",
            f"| Overlapped Communication | `{s.overlapped_comm_us / 1000:.2f} ms` | `{ov_comm_pct:.1f}%` |",
            f"| True GPU Idle Time | `{s.true_idle_us / 1000:.2f} ms` | `{s.idle_pct:.1f}%` |",
            f"| DataLoader Main-Thread Wait | `{ir.dataloader_wait_us / 1000:.2f} ms` | `{dl_wait_pct:.1f}%` |",
            "",
        ]

    if cp.succeeded and cp.bound_breakdown_pct:
        if is_zh:
            lines.extend(["### 关键路径瓶颈分布", "", "| 关键路径分量 | 占比 (%) |", "| :--- | ---: |"])
        else:
            lines.extend(["### Critical Path Boundedness", "", "| Critical Path Component | Share (%) |", "| :--- | ---: |"])
        for k, v in sorted(cp.bound_breakdown_pct.items(), key=lambda x: -x[1]):
            lines.append(f"| `{_md_cell(k)}` | `{v:.2f}%` |")
        lines.append("")

    if ir.straggler_info.analyzed and ir.straggler_info.potential_straggler_ranks:
        if is_zh:
            skew_str = (
                f"（最大 NCCL 偏移：`{ir.straggler_info.max_comm_skew_us / 1000:.2f} ms`）"
                if ir.straggler_info.max_comm_skew_us > 0
                else ""
            )
            lines.append(f"- **多卡慢卡候选（Straggler）**：`{ir.straggler_info.potential_straggler_ranks}`{skew_str}")
        else:
            skew_str = (
                f" (max NCCL skew: `{ir.straggler_info.max_comm_skew_us / 1000:.2f} ms`)"
                if ir.straggler_info.max_comm_skew_us > 0
                else ""
            )
            lines.append(f"- **Multi-Rank Straggler Candidates**: `{ir.straggler_info.potential_straggler_ranks}`{skew_str}")
        lines.append("")

    cp_prof = ir.compute_path_profile
    flagged_families = [fam for fam in cp_prof.families if fam.total_scalar_simt_kernel_count > 0]
    if flagged_families:
        rocm_backends = ("miopen", "rocblas", "ck")
        all_rocm = all(fam.backend in rocm_backends for fam in flagged_families)
        has_rocm = any(fam.backend in rocm_backends for fam in flagged_families)
        if all_rocm:
            hw_unit = "Matrix Core (MFMA)"
            hw_col = "Matrix Core"
            profiler_zh = "`rocprofv3`"
            profiler_en = "`rocprofv3`"
        elif has_rocm:
            hw_unit = "Tensor / Matrix Core"
            hw_col = "Tensor/Matrix Core"
            profiler_zh = "Nsight Compute / `ncu` 或 `rocprofv3`"
            profiler_en = "Nsight Compute / `ncu` or `rocprofv3`"
        else:
            hw_unit = "Tensor Core"
            hw_col = "Tensor Core"
            profiler_zh = "Nsight Compute / `ncu`"
            profiler_en = "Nsight Compute / `ncu`"

        if is_zh:
            lines.extend(
                [
                    "### 计算执行路径拆解（标量/SIMT vs. 算子关联总 GPU 耗时）",
                    "",
                    f"| 计算算子族 | 方向 | 算子关联总 GPU 耗时 | 命中标量/SIMT 次数 | 标量/SIMT GPU 耗时 | 标量占比 | {hw_col} GPU 耗时 |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
        else:
            lines.extend(
                [
                    "### Compute Execution Path Breakdown (Scalar/SIMT vs. Total Linked Op GPU Time)",
                    "",
                    f"| Compute Family | Direction | Total Linked Op GPU | Matched Scalar/SIMT Kernels | Scalar/SIMT GPU Time | Scalar Share | {hw_col} GPU Time |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
        for fam in flagged_families[:4]:
            for label, dp in (("Forward", fam.forward), ("Backward", fam.backward), ("Unknown", fam.unknown)):
                if dp is None or dp.all_linked_kernel_count == 0:
                    continue
                dir_lbl = DIRECTION_LABELS_ZH[label] if is_zh else label
                k_unit = "个 kernel" if is_zh else "kernels"
                lines.append(
                    f"| `{_md_cell(fam.family)}` ({_md_cell(fam.backend)}) | `{dir_lbl}` "
                    f"| `{_fmt_us(dp.op_total_gpu_us)}` (`{dp.all_linked_kernel_count}` {k_unit}) "
                    f"| `{dp.scalar_simt_kernel_count}` | `{_fmt_us(dp.scalar_simt_total_us)}` "
                    f"| `{dp.scalar_simt_share_of_op_gpu_pct:.1f}%` | `{_fmt_us(dp.tensor_core_total_us)}` |"
                )
        lines.append("")
        for fam in flagged_families[:4]:
            for label, dp in (("Forward", fam.forward), ("Backward", fam.backward), ("Unknown", fam.unknown)):
                if dp is None or not dp.scalar_simt_kernels:
                    continue
                if is_zh:
                    lines.append(f"- **`{fam.family}` {DIRECTION_LABELS_ZH[label]}命中的标量/SIMT Kernel 明细**：")
                    for k in dp.scalar_simt_kernels[:10]:
                        lines.append(
                            f"  - `{k.kernel_name}`：`{k.count}` 次，累计 `{k.total_us / 1000:.2f} ms`（均值 `{k.avg_us / 1000:.3f} ms`）"
                        )
                else:
                    lines.append(f"- **`{fam.family}` {label} Matched Scalar/SIMT Kernels**:")
                    for k in dp.scalar_simt_kernels[:10]:
                        lines.append(
                            f"  - `{k.kernel_name}`: `{k.count}x`, total `{k.total_us / 1000:.2f} ms` (avg `{k.avg_us / 1000:.3f} ms`)"
                        )
        if is_zh:
            lines.append(
                f"- *说明*：Kernel 名称仅用于识别派发执行路径（标量/SIMT vs. {hw_unit}）；"
                f"{hw_unit} 的实际利用率需通过硬件性能计数器（如 {profiler_zh}）实测。"
            )
        else:
            lines.append(
                f"- *Note*: Kernel names identify the dispatched execution path (scalar/SIMT vs. {hw_unit}); "
                f"actual {hw_unit} utilization must be measured with hardware counters (e.g., {profiler_en})."
            )
        lines.append("")

    ckpt = ir.checkpoint_profile
    if ckpt.save_count > 0:
        if is_zh:
            step_note = (
                f"（覆盖 `{ckpt.profiled_step_count}` 个已采集迭代，`{ckpt.saves_per_step_ratio:.2f}` 次/迭代）"
                if ckpt.profiled_step_count > 0
                else ""
            )
            lines.extend(
                [
                    "### Checkpoint 保存开销",
                    "",
                    f"- **保存次数**：`{ckpt.save_count}` 次{step_note}",
                    f"- **单次 / 总耗时**：`{ckpt.min_save_us / 1e6:.2f}s` – `{ckpt.max_save_us / 1e6:.2f}s`/次"
                    f"（中位数 `{ckpt.median_save_us / 1e6:.2f}s`，合计 `{ckpt.total_save_us / 1e6:.2f}s`）",
                    f"- **D2H 拷贝 / 写盘 / GPU 空闲**：D2H `{ckpt.total_d2h_us / 1000:.1f} ms` | "
                    f"写盘 `{ckpt.total_io_write_us / 1000:.1f} ms` | GPU 空闲 `{ckpt.total_gpu_idle_us / 1e6:.2f}s`",
                    "",
                ]
            )
        else:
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
        if is_zh:
            gpu_ov = (
                f"（实际 GPU 空闲重叠：`{dl.main_gpu_idle_us / 1000:.2f} ms`）"
                if dl.main_gpu_idle_us is not None
                else ""
            )
            lines.extend(
                [
                    "### DataLoader 主线程 vs. Worker 拆解",
                    "",
                    f"- **主线程等待（已去重）**：`{dl.main_wait_count}` 批，累计 `{dl.main_wait_us / 1000:.2f} ms`{gpu_ov}",
                    f"- **Worker 备料耗时（{len(dl.worker_pids)} 个 worker，共 {dl.worker_batch_count} 批）**："
                    f"`{dl.worker_fetch_min_us / 1e6:.2f}s` – `{dl.worker_fetch_max_us / 1e6:.2f}s`"
                    f"（中位数 `{dl.worker_fetch_median_us / 1e6:.2f}s`）",
                ]
            )
            if dl.get_data_info_share_max_pct > 0:
                lines.append(
                    f"- **`dataset/get_data_info` 占比**：`{dl.get_data_info_share_min_pct:.1f}%` – `{dl.get_data_info_share_max_pct:.1f}%`"
                )
            if slowest is not None:
                bid_label = f"Batch {slowest.batch_id}" if slowest.batch_id is not None else "最慢批次"
                detail = f"- **最慢 Worker 批次**：`{bid_label}`（`{slowest.worker_pid}`）= `{slowest.fetch_us / 1e6:.2f}s`"
                if slowest.get_data_info_us > 0:
                    detail += f" | `get_data_info`: `{slowest.get_data_info_us / 1e6:.2f}s`（{slowest.get_data_info_pct:.1f}%）"
                if slowest.hotspot_chain:
                    detail += f" | 热点调用链：`{slowest.hotspot_chain}`（自耗时 `{slowest.top_inner_us / 1e6:.2f}s`）"
                elif slowest.top_inner_op and slowest.top_inner_us > 0:
                    detail += f" | 热点函数：`{slowest.top_inner_op}`（自耗时 `{slowest.top_inner_us / 1e6:.2f}s`）"
                lines.append(detail)
        else:
            gpu_ov = (
                f" (actual GPU idle overlap: `{dl.main_gpu_idle_us / 1000:.2f} ms`)"
                if dl.main_gpu_idle_us is not None
                else ""
            )
            lines.extend(
                [
                    "### DataLoader Main vs. Worker Breakdown",
                    "",
                    f"- **Main-Process Wait (deduped)**: `{dl.main_wait_count}` batch(es), `{dl.main_wait_us / 1000:.2f} ms`{gpu_ov}",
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

    lines.extend(["## 2. 按优先级排序的瓶颈发现" if is_zh else "## 2. Prioritized Bottleneck Findings", ""])

    if not report.findings:
        lines.append(
            "✅ 本次 trace 未检测到超过告警阈值的主要性能瓶颈。"
            if is_zh
            else "✅ No major performance bottlenecks crossed the alert thresholds for this trace."
        )
        lines.append("")
    else:
        if is_zh:
            lines.extend(
                [
                    "| 优先级 | 类别 | 预估步长收益 | 关键路径支撑 | 瓶颈概述 |",
                    "| :--- | :--- | ---: | :---: | :--- |",
                ]
            )
        else:
            lines.extend(
                [
                    "| Priority | Category | Est. Step Gain | CP-Backed | Finding |",
                    "| :--- | :--- | ---: | :---: | :--- |",
                ]
            )
        for f in report.findings:
            cp_flag = "✅" if f.critical_path_backed else "—"
            title, _, _, _, _ = localize_finding(f, code)
            if is_zh and f.category == "LAUNCH_OVERHEAD" and f.evidence.get("is_coarse_host_stall"):
                cat_cell = f"`{f.category}` (主机 CPU 长阻塞)"
            elif is_zh and f.category in CATEGORY_LABELS_ZH:
                cat_cell = f"`{f.category}` ({CATEGORY_LABELS_ZH[f.category]})"
            else:
                cat_cell = f"`{f.category}`"
            lines.append(
                f"| {_BADGE[f.severity]} | {cat_cell} | `~{f.estimated_step_gain_ms:.2f} ms` | {cp_flag} | {_md_cell(title)} |"
            )
        lines.append("")

        for f in report.findings:
            lines.extend(_render_finding_detail(f, code))

    if ir.warnings or cp.notes:
        lines.extend(["## 3. 诊断说明与降级记录" if is_zh else "## 3. Diagnostic Notes & Fallbacks", ""])
        for note in cp.notes + ir.warnings:
            lines.append(f"- {note}")
        lines.append("")

    return "\n".join(lines)


def _render_finding_detail(f: Finding, lang: str = "en") -> List[str]:
    is_zh = lang == "zh"
    title, summary, root_cause, recs, anti_recs = localize_finding(f, lang)
    if is_zh:
        cp_note = "*（基于关键路径加权）*" if f.critical_path_backed else "*（无完整关键路径图，基于启发式估算）*"
        lines = [
            f"### {_BADGE[f.severity]} {title}",
            "",
            f"- **现象摘要**：{summary}",
            f"- **预估步长收益**：`~{f.estimated_step_gain_ms:.2f} ms` {cp_note}",
            f"- **根因分析**：{root_cause}",
            "- **关键证据**：",
        ]
    else:
        cp_note = "*(weighted by Critical Path)*" if f.critical_path_backed else "*(heuristic without full CP graph)*"
        lines = [
            f"### {_BADGE[f.severity]} {title}",
            "",
            f"- **Summary**: {summary}",
            f"- **Estimated Step-Time Gain**: `~{f.estimated_step_gain_ms:.2f} ms` {cp_note}",
            f"- **Root Cause**: {root_cause}",
            "- **Key Evidence**:",
        ]

    for k, v in f.evidence.items():
        lines.append(f"  - `{k}`: `{v}`")

    if recs:
        lines.append("- **优化建议**：" if is_zh else "- **Recommended Actions**:")
        for rec in recs:
            lines.append(f"  - {rec}")

    if anti_recs:
        lines.append("- **避坑提示**：" if is_zh else "- **Pitfalls to Avoid**:")
        for anti in anti_recs:
            lines.append(f"  - ⚠️ {anti}")

    lines.append("")
    return lines


def render_comparison_markdown(comp: ComparisonReport, lang: str = "en") -> str:
    """Render an A/B before-vs-after trace comparison report in English (`en`) or Chinese (`zh`)."""
    is_zh = normalize_lang(lang) == "zh"
    if is_zh:
        lines: List[str] = [
            f"# TraceSieve A/B 性能对比报告：{comp.baseline_label} vs. {comp.candidate_label}",
            "",
            "## 1. 核心指标变化",
            "",
            f"| 指标 | {_md_cell(comp.baseline_label)} | {_md_cell(comp.candidate_label)} | 变化量 | 变化率 (%) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    else:
        lines = [
            f"# TraceSieve A/B Comparison: {comp.baseline_label} vs. {comp.candidate_label}",
            "",
            "## 1. Metric Delta Summary",
            "",
            f"| Metric | {_md_cell(comp.baseline_label)} | {_md_cell(comp.candidate_label)} | Delta | Change (%) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    for m in comp.metric_diffs:
        sign = "+" if m.delta > 0 else ""
        metric_label = METRIC_LABELS_ZH.get(m.metric, m.metric) if is_zh else m.metric
        if m.unit == "count":
            unit_lbl = "次" if is_zh else "count"
            b_str = f"{int(round(m.baseline))} {unit_lbl}"
            c_str = f"{int(round(m.candidate))} {unit_lbl}"
            d_str = f"{sign}{int(round(m.delta))} {unit_lbl}"
        else:
            b_str = f"{m.baseline:.2f} {m.unit}"
            c_str = f"{m.candidate:.2f} {m.unit}"
            d_str = f"{sign}{m.delta:.2f} {m.unit}"
        pct_str = "N/A" if (m.baseline == 0 and m.delta != 0) else f"{sign}{m.delta_pct:.1f}%"
        lines.append(f"| {_md_cell(metric_label)} | `{b_str}` | `{c_str}` | `{d_str}` | `{pct_str}` |")

    if is_zh:
        def _fmt_cats_zh(cats: List[str]) -> str:
            if not cats:
                return "无"
            return "、".join(f"{CATEGORY_LABELS_ZH.get(c, c)} (`{c}`)" for c in cats)

        lines.extend(
            [
                "",
                "## 2. 瓶颈状态变化",
                "",
                f"- **已消除瓶颈**：{_fmt_cats_zh(comp.resolved_categories)}",
                f"- **仍存在瓶颈**：{_fmt_cats_zh(comp.remaining_categories)}",
                f"- **新引入瓶颈**：{_fmt_cats_zh(comp.new_categories)}",
                "",
            ]
        )
    else:
        def _fmt_cats_en(cats: List[str]) -> str:
            return ", ".join(f"`{c}`" for c in cats) if cats else "None"

        lines.extend(
            [
                "",
                "## 2. Bottleneck Status Transition",
                "",
                f"- **Resolved Bottlenecks**: {_fmt_cats_en(comp.resolved_categories)}",
                f"- **Remaining Bottlenecks**: {_fmt_cats_en(comp.remaining_categories)}",
                f"- **Newly Introduced Bottlenecks**: {_fmt_cats_en(comp.new_categories)}",
                "",
            ]
        )
    return "\n".join(lines)
