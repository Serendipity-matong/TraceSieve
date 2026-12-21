"""Tests for Chinese (`zh`) and English (`en`) Markdown report rendering and CLI `--lang` option."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tracesieve.cli import main as cli_main
from tracesieve.reporting import render_comparison_markdown, render_markdown_report
from tracesieve.schema import (
    CheckpointProfile,
    CheckpointSaveRecord,
    ComparisonMetricDiff,
    ComparisonReport,
    ComputeDirectionProfile,
    ComputeFamilyProfile,
    ComputePathProfile,
    DataLoaderProfile,
    DiagnosisReport,
    Finding,
    KernelMatchStat,
    Severity,
    StepSummary,
    UnifiedTraceIR,
    WorkerBatchRecord,
)


def test_render_chinese_report_covers_all_sections_and_findings() -> None:
    """Chinese report must localize headings, tables, breakdown subsections, and all finding prose."""
    ir = UnifiedTraceIR(
        source_paths=["rank0.json"],
        step_summary=StepSummary(
            total_time_us=10_000_000.0,
            compute_us=5_000_000.0,
            exposed_comm_us=1_500_000.0,
            true_idle_us=3_500_000.0,
        ),
        compute_path_profile=ComputePathProfile(
            families=[
                ComputeFamilyProfile(
                    family="spconv",
                    backend="spconv",
                    forward=ComputeDirectionProfile(
                        direction="forward",
                        op_total_gpu_us=2_000_000.0,
                        all_linked_kernel_count=40,
                        scalar_simt_kernel_count=20,
                        scalar_simt_total_us=1_500_000.0,
                        scalar_simt_kernels=[
                            KernelMatchStat(
                                kernel_name="cumm::conv::main::Simt_f32_fprop",
                                count=20,
                                total_us=1_500_000.0,
                                avg_us=75_000.0,
                                exec_path="scalar_simt",
                            )
                        ],
                    ),
                    backward=ComputeDirectionProfile(
                        direction="backward",
                        op_total_gpu_us=4_430_000.0,
                        all_linked_kernel_count=60,
                        scalar_simt_kernel_count=40,
                        scalar_simt_total_us=3_200_000.0,
                        scalar_simt_kernels=[
                            KernelMatchStat(
                                kernel_name="cumm::conv::main::Simt_f32_dgrad",
                                count=40,
                                total_us=3_200_000.0,
                                avg_us=80_000.0,
                                exec_path="scalar_simt",
                            )
                        ],
                    ),
                    total_scalar_simt_kernel_count=60,
                    total_scalar_simt_us=4_700_000.0,
                    total_family_gpu_us=6_430_000.0,
                )
            ],
            total_scalar_simt_kernel_count=60,
            total_scalar_simt_us=4_700_000.0,
        ),
        checkpoint_profile=CheckpointProfile(
            save_count=4,
            total_save_us=3_680_000.0,
            min_save_us=890_000.0,
            median_save_us=910_000.0,
            max_save_us=970_000.0,
            total_d2h_us=480_000.0,
            total_io_write_us=2_600_000.0,
            total_gpu_idle_us=3_200_000.0,
            profiled_step_count=4,
            saves_per_step_ratio=1.0,
            saves=[
                CheckpointSaveRecord(start_us=0.0, end_us=900_000.0, dur_us=900_000.0, call_site="save_checkpoint")
            ],
        ),
        dataloader_profile=DataLoaderProfile(
            main_wait_count=5,
            main_wait_us=14_110.0,
            main_gpu_idle_us=2_500.0,
            worker_pids=["2001", "2002"],
            worker_batch_count=5,
            worker_fetch_min_us=3_200_000.0,
            worker_fetch_median_us=4_100_000.0,
            worker_fetch_max_us=5_470_000.0,
            get_data_info_share_min_pct=70.0,
            get_data_info_share_max_pct=90.0,
            slowest_batch=WorkerBatchRecord(
                batch_id=50,
                worker_pid="2002",
                fetch_us=5_470_000.0,
                get_data_info_us=4_900_000.0,
                top_inner_op="BufferedReader.read",
                top_inner_us=4_200_000.0,
                hotspot_chain="dataset/get_data_info -> read_json -> BufferedReader.read",
            ),
        ),
    )

    findings = [
        Finding(
            id="SCALAR_COMPUTE_PATH_1",
            category="SCALAR_COMPUTE_PATH",
            title="en title",
            severity=Severity.P0,
            estimated_step_gain_ms=1880.0,
            summary="en summary",
            root_cause="en root",
            evidence={
                "compute_family": "spconv",
                "backend": "spconv",
                "total_scalar_simt_kernel_count": 60,
                "total_scalar_simt_ms": 4700.0,
                "total_family_gpu_ms": 6430.0,
                "scalar_simt_window_share_pct": 47.0,
                "forward": {
                    "scalar_simt_kernel_count": 20,
                    "scalar_simt_total_ms": 1500.0,
                    "op_total_gpu_ms": 2000.0,
                    "scalar_simt_share_of_op_gpu_pct": 75.0,
                },
                "backward": {
                    "scalar_simt_kernel_count": 40,
                    "scalar_simt_total_ms": 3200.0,
                    "op_total_gpu_ms": 4430.0,
                    "scalar_simt_share_of_op_gpu_pct": 72.2,
                },
            },
        ),
        Finding(
            id="CHECKPOINT_OVERHEAD_1",
            category="CHECKPOINT_OVERHEAD",
            title="en ckpt",
            severity=Severity.P0,
            estimated_step_gain_ms=3312.0,
            summary="en ckpt summary",
            root_cause="en ckpt root",
            evidence={
                "save_count": 4,
                "profiled_step_count": 4,
                "saves_per_step_ratio": 1.0,
                "per_save_min_s": 0.89,
                "per_save_median_s": 0.91,
                "per_save_max_s": 0.97,
                "total_save_s": 3.68,
                "window_share_pct": 36.8,
                "total_d2h_ms": 480.0,
                "total_io_write_ms": 2600.0,
                "total_gpu_idle_s": 3.2,
            },
        ),
        Finding(
            id="DATALOADER_WORKER_BOTTLENECK_1",
            category="DATALOADER_WORKER_BOTTLENECK",
            title="Slow DataLoader worker reads (3.20s–5.47s/batch; main-thread fetch fast in this window)",
            severity=Severity.P0,
            estimated_step_gain_ms=2050.0,
            summary="en worker summary",
            root_cause="en worker root",
            evidence={
                "main_wait_count": 5,
                "main_wait_ms": 14.11,
                "main_gpu_idle_ms": 2.5,
                "worker_count": 2,
                "worker_batch_count": 5,
                "worker_fetch_min_s": 3.2,
                "worker_fetch_median_s": 4.1,
                "worker_fetch_max_s": 5.47,
                "get_data_info_share_pct_range": [70.0, 90.0],
                "slowest_batch": {
                    "batch_id": 50,
                    "worker_pid": "2002",
                    "fetch_s": 5.47,
                    "get_data_info_s": 4.9,
                    "get_data_info_pct": 89.6,
                    "io_read_s": 4.2,
                    "top_inner_op": "BufferedReader.read",
                    "top_inner_self_s": 4.2,
                    "hotspot_chain": "dataset/get_data_info -> read_json -> BufferedReader.read",
                },
            },
        ),
        Finding(
            id="CUSTOM_DETECTOR_1",
            category="CUSTOM_USER_RULE",
            title="Custom fallback title",
            severity=Severity.P2,
            estimated_step_gain_ms=5.0,
            summary="Custom fallback summary",
            root_cause="Custom fallback root cause",
            recommendations=["Custom rec"],
        ),
    ]

    rep = DiagnosisReport(ir=ir, findings=findings)
    md_zh = render_markdown_report(rep, lang="zh")

    assert "# TraceSieve 性能诊断报告" in md_zh
    assert "## 1. 总览" in md_zh
    assert "### 计算执行路径拆解（标量/SIMT vs. 算子关联总 GPU 耗时）" in md_zh
    assert "实际利用率需通过硬件性能计数器" in md_zh
    assert "### Checkpoint 保存开销" in md_zh
    assert "### DataLoader 主线程 vs. Worker 拆解" in md_zh
    assert "前向与反向均命中非 Tensor Core 标量/SIMT kernel" in md_zh
    assert "SPCONV_ALLOW_TF32 = True" in md_zh
    assert "高频 Checkpoint 保存累计耗时 3.68s" in md_zh
    assert "DataLoader Worker 备料缓慢" in md_zh
    assert "本次窗口内主线程取数很快" in md_zh
    # Custom unknown category should gracefully preserve original text
    assert "Custom fallback title" in md_zh

    with pytest.raises(ValueError):
        render_markdown_report(rep, lang="fr")


def test_render_chinese_comparison_report() -> None:
    """Chinese A/B comparison report must localize headings, metric labels, and finding deltas."""
    base_rep = DiagnosisReport(
        ir=UnifiedTraceIR(
            source_paths=["baseline.json"],
            step_summary=StepSummary(
                total_time_us=40_000.0,
                compute_us=10_000.0,
                exposed_comm_us=5_000.0,
                true_idle_us=25_000.0,
            ),
        ),
        findings=[],
    )
    cand_rep = DiagnosisReport(
        ir=UnifiedTraceIR(
            source_paths=["optimized.json"],
            step_summary=StepSummary(
                total_time_us=20_000.0,
                compute_us=10_000.0,
                exposed_comm_us=0.0,
                true_idle_us=10_000.0,
            ),
        ),
        findings=[],
    )
    comp = ComparisonReport(
        baseline_label="baseline.json",
        candidate_label="optimized.json",
        baseline_report=base_rep,
        candidate_report=cand_rep,
        metric_diffs=[
            ComparisonMetricDiff(
                metric="Total Window Time",
                baseline=40.0,
                candidate=20.0,
                delta=-20.0,
                delta_pct=-50.0,
                unit="ms",
            ),
            ComparisonMetricDiff(
                metric="True GPU Idle Time",
                baseline=25.0,
                candidate=10.0,
                delta=-15.0,
                delta_pct=-60.0,
                unit="ms",
            ),
        ],
        resolved_categories=["DATALOADER_STARVATION"],
        remaining_categories=["LAUNCH_OVERHEAD"],
        new_categories=[],
    )
    md_zh = render_comparison_markdown(comp, lang="zh")
    assert "# TraceSieve A/B 性能对比报告" in md_zh
    assert "总分析窗口耗时" in md_zh
    assert "真实 GPU 空闲耗时" in md_zh
    assert "已消除瓶颈" in md_zh
    assert "DATALOADER_STARVATION" in md_zh
    assert "仍存在瓶颈" in md_zh
    assert "新引入瓶颈" in md_zh


def test_cli_lang_zh_analyze_and_diff(tmp_path: Path) -> None:
    """CLI `--lang zh` must write full Chinese diagnosis and A/B comparison Markdown reports."""
    events_a = [
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "enumerate(DataLoader)#_MultiProcessingDataLoaderIter.__next__",
            "pid": 100,
            "tid": 100,
            "ts": 1_000_000.0,
            "dur": 30_000.0,
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ampere_bf16_gemm_kernel",
            "pid": 0,
            "tid": 7,
            "ts": 1_030_050.0,
            "dur": 10_000.0,
            "args": {"correlation": 1, "stream": 7},
        },
    ]
    events_b = [
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ampere_bf16_gemm_kernel",
            "pid": 0,
            "tid": 7,
            "ts": 1_000_000.0,
            "dur": 10_000.0,
            "args": {"correlation": 1, "stream": 7},
        }
    ]
    fa = tmp_path / "base.json"
    fb = tmp_path / "opt.json"
    fa.write_text(json.dumps({"traceEvents": events_a}), encoding="utf-8")
    fb.write_text(json.dumps({"traceEvents": events_b}), encoding="utf-8")

    out_md = tmp_path / "report_zh.md"
    rc1 = cli_main(["analyze", str(fa), "--no-critical-path", "--lang", "zh", "-o", str(out_md)])
    assert rc1 == 0
    txt = out_md.read_text(encoding="utf-8")
    assert "# TraceSieve 性能诊断报告" in txt
    assert "DataLoader 主线程等待导致 GPU 饿死" in txt

    diff_md = tmp_path / "diff_zh.md"
    rc2 = cli_main(["diff", str(fa), str(fb), "--no-critical-path", "--lang", "zh", "-o", str(diff_md)])
    assert rc2 == 0
    diff_txt = diff_md.read_text(encoding="utf-8")
    assert "# TraceSieve A/B 性能对比报告" in diff_txt
    assert "总分析窗口耗时" in diff_txt
    assert "已消除瓶颈" in diff_txt


def test_batch5_i18n_safety_structured_evidence_and_comparison_formatting() -> None:
    """Verify Batch 5 fixes: safe .get() lookups, structured evidence, None preservation, and comparison N/A/count formatting."""
    from tracesieve.reporting.i18n import localize_finding

    # 1. Partial evidence dicts + None gdi_range must not raise KeyError/TypeError
    f_scalar = Finding(
        id="SCALAR_1",
        category="SCALAR_COMPUTE_PATH",
        title="partial",
        severity=Severity.P1,
        estimated_step_gain_ms=5.0,
        summary="s",
        evidence={"compute_family": "gemm", "forward": {"scalar_simt_kernel_count": 3}},
        root_cause="r",
    )
    t_s, sum_s, *_ = localize_finding(f_scalar, "zh")
    assert "`gemm`" in t_s and "3 次" in sum_s

    f_dl_worker = Finding(
        id="DLW_1",
        category="DATALOADER_WORKER_BOTTLENECK",
        title="自定义中文标题",  # deliberately lacks English "main-thread fetch fast"
        severity=Severity.P2,
        estimated_step_gain_ms=0.0,
        summary="s",
        evidence={
            "main_starved": False,
            "main_wait_count": 2,
            "main_wait_ms": 0.5,
            "main_gpu_idle_ms": None,
            "get_data_info_share_pct_range": None,
            "worker_count": 4,
            "worker_batch_count": 4,
            "worker_fetch_min_s": 1.0,
            "worker_fetch_median_s": 1.2,
            "worker_fetch_max_s": 1.5,
        },
        root_cause="r",
    )
    t_w, sum_w, *_ = localize_finding(f_dl_worker, "zh")
    assert "主线程取数很快" in t_w
    assert "实际 GPU 空闲重叠" not in sum_w

    # 2. DATALOADER_STARVATION with workers but no IO / low get_data_info must NOT recommend LMDB/NVMe
    f_dl_cpu = Finding(
        id="DL_1",
        category="DATALOADER_STARVATION",
        title="t",
        severity=Severity.P1,
        estimated_step_gain_ms=10.0,
        summary="s",
        evidence={
            "main_wait_count": 2,
            "main_wait_ms": 12.0,
            "gpu_starved_ms": 12.0,
            "window_share_pct": 15.0,
            "worker_count": 4,
            "has_io_read": False,
            "get_data_info_share_max_pct": 10.0,
        },
        root_cause="r",
    )
    _, _, _, recs_dl, _ = localize_finding(f_dl_cpu, "zh")
    assert not any("LMDB" in r or "NVMe" in r for r in recs_dl)

    # 3. STRAGGLER_COMM & ROOFLINE_OP read structured pct / overlap / launches / CP root cause
    f_comm = Finding(
        id="STRAGGLER_COMM_1",
        category="STRAGGLER_COMM",
        title="custom title",
        severity=Severity.P0,
        estimated_step_gain_ms=15.0,
        summary="s",
        evidence={
            "exposed_comm_ms": 30.0,
            "exposed_comm_pct": 25.0,
            "comm_comp_overlap_pct": 42.5,
            "top_comm_kernels": [{"kernel_name": "nccl_allreduce"}],
        },
        root_cause="r",
    )
    t_c, sum_c, *_ = localize_finding(f_comm, "zh")
    assert "25.0%" in t_c
    assert "42.5%" in sum_c
    assert "nccl_allreduce" in sum_c

    f_roof = Finding(
        id="ROOFLINE_OP_1",
        category="ROOFLINE_OP",
        title="custom title",
        severity=Severity.P1,
        estimated_step_gain_ms=8.0,
        critical_path_backed=True,
        summary="s",
        evidence={
            "op_name": "custom::op",
            "call_site": "m.py:1",
            "bound_type": "unknown",
            "call_count": 10,
            "total_kernel_launches": 12,
            "step_share_pct": 18.5,
            "total_gpu_ms": 40.0,
            "cp_gpu_ms": 40.0,
        },
        root_cause="r",
    )
    t_r, sum_r, rc_r, recs_r, _ = localize_finding(f_roof, "zh")
    assert "18.5%" in t_r
    assert "12 个 kernel" in sum_r
    assert "关键路径" in rc_r
    assert not any("FlashAttention" in r for r in recs_r)

    # 4. Comparison markdown: zero-baseline -> N/A, integer count + 次, localized categories without raw list repr
    dummy = DiagnosisReport(ir=UnifiedTraceIR(source_paths=["a.json"]), findings=[])
    comp = ComparisonReport(
        baseline_label="Base",
        candidate_label="Opt",
        baseline_report=dummy,
        candidate_report=dummy,
        metric_diffs=[
            ComparisonMetricDiff(metric="Sync Drain Events", baseline=0.0, candidate=5.0, delta=5.0, delta_pct=0.0, unit="count"),
        ],
        resolved_categories=["RAGGED_LOOP"],
        remaining_categories=[],
        new_categories=["SYNC_DRAIN"],
    )
    md_zh = render_comparison_markdown(comp, lang="zh")
    assert "`0 次`" in md_zh and "`5 次`" in md_zh and "`+5 次`" in md_zh
    assert "`N/A`" in md_zh and "+0.0%" not in md_zh
    assert "['RAGGED_LOOP']" not in md_zh and "动态形状串行循环 (`RAGGED_LOOP`)" in md_zh
    assert "- **仍存在瓶颈**：无" in md_zh

    # 5. Pipe characters in finding titles / comparison labels must be escaped inside Markdown tables
    pipe_finding = Finding(
        id="ROOFLINE_OP_1",
        category="ROOFLINE_OP",
        title="Hot compute operator `aten::mm` at `[param|alex_net|0|forward]` (50.0% of step)",
        severity=Severity.P0,
        estimated_step_gain_ms=10.0,
        summary="summary",
        evidence={"op_name": "aten::mm", "call_site": "[param|alex_net|0|forward]", "bound_type": "compute", "step_share_pct": 50.0},
        root_cause="rc",
    )
    pipe_md = render_markdown_report(DiagnosisReport(ir=UnifiedTraceIR(source_paths=["a.json"]), findings=[pipe_finding]), lang="en")
    table_rows = [ln for ln in pipe_md.splitlines() if ln.startswith("| 🔴 P0 |")]
    assert len(table_rows) == 1
    assert r"[param\|alex_net\|0\|forward]" in table_rows[0]

    comp_pipe = ComparisonReport(
        baseline_label="Run|A",
        candidate_label="Run|B",
        baseline_report=dummy,
        candidate_report=dummy,
        metric_diffs=[],
    )
    comp_pipe_md = render_comparison_markdown(comp_pipe, lang="en")
    assert r"| Metric | Run\|A | Run\|B | Delta | Change (%) |" in comp_pipe_md

    # 6. Chinese localization for ROCm scalar compute backends uses Matrix Core / rocprofv3 (not TF32 / ncu)
    rocm_f = Finding(
        id="SCALAR_COMPUTE_PATH_1",
        category="SCALAR_COMPUTE_PATH",
        title="`conv` forward hit non-Tensor-Core scalar/SIMT kernels (80.00ms)",
        severity=Severity.P0,
        estimated_step_gain_ms=32.0,
        summary="rocm scalar",
        evidence={
            "compute_family": "conv",
            "backend": "miopen",
            "total_scalar_simt_kernel_count": 4,
            "total_scalar_simt_ms": 80.0,
            "total_family_gpu_ms": 80.0,
            "scalar_simt_window_share_pct": 80.0,
            "forward": {
                "scalar_simt_kernel_count": 4,
                "scalar_simt_total_ms": 80.0,
                "op_total_gpu_ms": 80.0,
                "scalar_simt_share_of_op_gpu_pct": 100.0,
            },
        },
        root_cause="rc",
    )
    _, zh_sum, zh_rc, zh_recs, _ = localize_finding(rocm_f, "zh")
    assert "Matrix Core (MFMA)" in zh_sum and "rocprofv3" in zh_sum
    assert "TF32" not in zh_rc and "ncu" not in " ".join(zh_recs)
    assert "ROCm/`miopen`" in zh_recs[0]

    # 7. Chinese summary table uses "主机 CPU 长阻塞" for coarse host stalls instead of contradicting "发射/调度"
    coarse_f = Finding(
        id="LAUNCH_OVERHEAD_1",
        category="LAUNCH_OVERHEAD",
        title="Long host CPU blocking stalls leaving GPU idle (120.00ms across 1 stalls, 60.0% of step)",
        severity=Severity.P0,
        estimated_step_gain_ms=72.0,
        summary="coarse stall",
        evidence={
            "starved_idle_ms": 120.0,
            "starved_idle_pct": 60.0,
            "is_coarse_host_stall": True,
            "coarse_stall_count": 1,
            "coarse_stall_ms": 120.0,
        },
        root_cause="rc",
    )
    coarse_md_zh = render_markdown_report(DiagnosisReport(ir=UnifiedTraceIR(source_paths=["a.json"]), findings=[coarse_f]), lang="zh")
    assert "`LAUNCH_OVERHEAD` (主机 CPU 长阻塞)" in coarse_md_zh
