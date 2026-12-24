"""Compute execution-path (scalar/SIMT vs. Tensor Core), Roofline, and collective comm tests."""

from __future__ import annotations

import json
from pathlib import Path

from tracesieve import analyze_trace
from tracesieve.detectors.compute_path import ScalarComputePathDetector
from tracesieve.detectors.roofline_op import RooflineOpDetector
from tracesieve.reporting import render_markdown_report
from tracesieve.schema import (
    ComputeDirectionProfile,
    ComputeFamilyProfile,
    ComputePathProfile,
    KernelMatchStat,
    OpAggregateRecord,
    StepSummary,
    UnifiedTraceIR,
)


def test_detects_generic_scalar_compute_path_across_backends(tmp_path: Path) -> None:
    """Generic SCALAR_COMPUTE_PATH must detect & merge fwd+bwd scalar/SIMT kernels across both spconv AND cuBLAS."""
    events = []
    main_pid = 1000
    main_tid = 1000
    gpu_pid = 0
    stream = 7
    t = 80_000_000.0
    corr = 5000

    for _ in range(20):
        op_s = t
        events.append(
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "spconv::implicit_gemm",
                "pid": main_pid,
                "tid": main_tid,
                "ts": op_s,
                "dur": 200.0,
                "args": {"External id": corr},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "pid": main_pid,
                "tid": main_tid,
                "ts": op_s + 20.0,
                "dur": 20.0,
                "args": {"correlation": corr},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "cumm::conv::main::Simt_f32f32f32f32f32tnt_m64n64k8_fprop",
                "pid": gpu_pid,
                "tid": stream,
                "ts": t + 50.0,
                "dur": 75_000.0,
                "args": {"correlation": corr, "stream": stream},
            }
        )
        corr += 1
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "pid": main_pid,
                "tid": main_tid,
                "ts": op_s + 80.0,
                "dur": 20.0,
                "args": {"correlation": corr},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "spconv::get_indice_pairs_implicit_gemm_kernel",
                "pid": gpu_pid,
                "tid": stream,
                "ts": t + 75_100.0,
                "dur": 25_000.0,
                "args": {"correlation": corr, "stream": stream},
            }
        )
        corr += 1
        t += 101_000.0

    for _ in range(20):
        bwd_s = t
        events.append(
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "autograd::engine::evaluate_function: SparseConvolutionBackward",
                "pid": main_pid,
                "tid": main_tid,
                "ts": bwd_s,
                "dur": 400.0,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "spconv::implicit_gemm",
                "pid": main_pid,
                "tid": main_tid,
                "ts": bwd_s + 20.0,
                "dur": 300.0,
            }
        )
        for kname, kdur, offset, gpu_off in (
            ("cumm::conv::main::Simt_f32f32f32f32f32tnt_m64n64k8_dgrad", 90_000.0, 40.0, 50.0),
            ("cumm::conv::main::Simt_f32f32f32f32f32tnt_m64n64k8_wgrad", 70_000.0, 100.0, 90_100.0),
            ("spconv::gather_features_kernel", 61_500.0, 160.0, 160_200.0),
        ):
            events.append(
                {
                    "ph": "X",
                    "cat": "cuda_runtime",
                    "name": "cudaLaunchKernel",
                    "pid": main_pid,
                    "tid": main_tid,
                    "ts": bwd_s + offset,
                    "dur": 20.0,
                    "args": {"correlation": corr},
                }
            )
            events.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": kname,
                    "pid": gpu_pid,
                    "tid": stream,
                    "ts": t + gpu_off,
                    "dur": kdur,
                    "args": {"correlation": corr, "stream": stream},
                }
            )
            corr += 1
        t += 223_000.0

    for op_name, bwd_wrap in (("aten::addmm", False), ("aten::mm", True)):
        for _ in range(10):
            s0 = t
            if bwd_wrap:
                events.append(
                    {
                        "ph": "X",
                        "cat": "cpu_op",
                        "name": "autograd::engine::evaluate_function: AddmmBackward0",
                        "pid": main_pid,
                        "tid": main_tid,
                        "ts": s0,
                        "dur": 200.0,
                    }
                )
            events.append(
                {
                    "ph": "X",
                    "cat": "cpu_op",
                    "name": op_name,
                    "pid": main_pid,
                    "tid": main_tid,
                    "ts": s0 + 10.0,
                    "dur": 100.0,
                }
            )
            events.append(
                {
                    "ph": "X",
                    "cat": "cuda_runtime",
                    "name": "cudaLaunchKernel",
                    "pid": main_pid,
                    "tid": main_tid,
                    "ts": s0 + 30.0,
                    "dur": 20.0,
                    "args": {"correlation": corr},
                }
            )
            events.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": "ampere_sgemm_128x64_tn",
                    "pid": gpu_pid,
                    "tid": stream,
                    "ts": t + 60.0,
                    "dur": 40_000.0,
                    "args": {"correlation": corr, "stream": stream},
                }
            )
            corr += 1
            t += 42_000.0

    trace_file = tmp_path / "generic_scalar_compute_paths.json"
    trace_file.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    report = analyze_trace(trace_file, enable_critical_path=False)
    by_fam = {f.family: f for f in report.ir.compute_path_profile.families}
    assert "spconv" in by_fam and "gemm" in by_fam

    sp = by_fam["spconv"]
    assert sp.forward is not None and sp.backward is not None
    assert abs(sp.forward.op_total_gpu_us - 2_000_000.0) < 1e-3
    assert abs(sp.forward.scalar_simt_total_us - 1_500_000.0) < 1e-3
    assert sp.forward.scalar_simt_kernel_count == 20
    assert abs(sp.backward.op_total_gpu_us - 4_430_000.0) < 1e-3
    assert abs(sp.backward.scalar_simt_total_us - 3_200_000.0) < 1e-3
    assert sp.backward.scalar_simt_kernel_count == 40

    gm = by_fam["gemm"]
    assert gm.backend == "cublas"
    assert gm.forward is not None and gm.backward is not None
    assert abs(gm.forward.scalar_simt_total_us - 400_000.0) < 1e-3
    assert abs(gm.backward.scalar_simt_total_us - 400_000.0) < 1e-3

    sc_findings = [f for f in report.findings if f.category == "SCALAR_COMPUTE_PATH"]
    assert len(sc_findings) == 2
    sp_f = next(f for f in sc_findings if f.evidence["compute_family"] == "spconv")
    gm_f = next(f for f in sc_findings if f.evidence["compute_family"] == "gemm")
    assert sp_f.severity.value == "P0" and gm_f.severity.value == "P0"
    assert "forward & backward" in sp_f.title.lower()
    assert "forward & backward" in gm_f.title.lower()
    assert any("SPCONV_ALLOW_TF32 = True" in r for r in sp_f.recommendations)
    assert any("allow_tf32 = True" in r for r in gm_f.recommendations)
    assert "hardware" in sp_f.evidence["measurement_caveat"].lower()
    assert not any(f.category == "ROOFLINE_OP" for f in report.findings)

    md = render_markdown_report(report)
    assert "### Compute Execution Path Breakdown" in md
    assert "Simt_f32f32f32f32f32tnt_m64n64k8_fprop" in md
    assert "Simt_f32f32f32f32f32tnt_m64n64k8_dgrad" in md
    assert "ampere_sgemm_128x64_tn" in md


def test_scalar_compute_path_title_includes_unattributed_total() -> None:
    """When unattributed-direction scalar kernels coexist with forward/backward, title must show total duration."""
    ir = UnifiedTraceIR(
        source_paths=["dummy.json"],
        step_summary=StepSummary(total_time_us=22_000.0, compute_us=21_000.0),
        compute_path_profile=ComputePathProfile(
            families=[
                ComputeFamilyProfile(
                    family="gemm",
                    backend="cublas",
                    forward=ComputeDirectionProfile(
                        direction="forward",
                        op_total_gpu_us=11_080.0,
                        all_linked_kernel_count=6,
                        scalar_simt_kernel_count=6,
                        scalar_simt_total_us=11_080.0,
                        scalar_simt_kernels=[
                            KernelMatchStat(
                                kernel_name="ampere_sgemm_128x128_nn",
                                count=6,
                                total_us=11_080.0,
                                avg_us=1846.7,
                                exec_path="scalar_simt",
                            )
                        ],
                    ),
                    unknown=ComputeDirectionProfile(
                        direction="unknown",
                        op_total_gpu_us=2_380.0,
                        all_linked_kernel_count=2,
                        scalar_simt_kernel_count=2,
                        scalar_simt_total_us=2_380.0,
                        scalar_simt_kernels=[
                            KernelMatchStat(
                                kernel_name="ampere_sgemm_128x128_tn",
                                count=2,
                                total_us=2_380.0,
                                avg_us=1190.0,
                                exec_path="scalar_simt",
                            )
                        ],
                    ),
                    total_scalar_simt_kernel_count=8,
                    total_scalar_simt_us=13_460.0,
                    total_family_gpu_us=13_460.0,
                )
            ],
            total_scalar_simt_kernel_count=8,
            total_scalar_simt_us=13_460.0,
        ),
    )
    findings = ScalarComputePathDetector().detect(ir)
    assert len(findings) == 1
    assert "13.46ms total" in findings[0].title
    assert "11.08ms fwd" in findings[0].title
    assert "2.38ms unattributed" in findings[0].title


def test_roofline_op_skips_cuda_graph_launch_wrappers() -> None:
    """CUDA/HIP graph replay wrappers (cudaGraphLaunch) wrap whole graphs and must not emit ROOFLINE_OP."""
    ir = UnifiedTraceIR(
        source_paths=["dummy.json"],
        step_summary=StepSummary(total_time_us=500_000.0, compute_us=300_000.0),
        op_aggregates=[
            OpAggregateRecord(
                op_name="cudaGraphLaunch",
                call_site="<top-level>",
                call_count=82,
                total_gpu_us=284_370.0,
                mean_gpu_us=3467.9,
                total_kernel_launches=15000,
                bound_type="unknown",
            ),
            OpAggregateRecord(
                op_name="hipGraphLaunch",
                call_site="<top-level>",
                call_count=10,
                total_gpu_us=80_000.0,
                mean_gpu_us=8000.0,
                total_kernel_launches=200,
                bound_type="unknown",
            ),
            OpAggregateRecord(
                op_name="cuLaunchKernelEx",
                call_site="<top-level>",
                call_count=1900,
                total_gpu_us=180_000.0,
                mean_gpu_us=94.7,
                total_kernel_launches=1900,
                bound_type="unknown",
            ),
            OpAggregateRecord(
                op_name="hipExtModuleLaunchKernel",
                call_site="<top-level>",
                call_count=400,
                total_gpu_us=120_000.0,
                mean_gpu_us=300.0,
                total_kernel_launches=400,
                bound_type="unknown",
            ),
            OpAggregateRecord(
                op_name="humming::launch_kernel",
                call_site="<top-level>",
                call_count=100,
                total_gpu_us=50_000.0,
                mean_gpu_us=500.0,
                total_kernel_launches=100,
                bound_type="compute",
            ),
            OpAggregateRecord(
                op_name="aten::_softmax",
                call_site="model.py(42): forward",
                call_count=20,
                total_gpu_us=60_000.0,
                mean_gpu_us=3000.0,
                total_kernel_launches=20,
                bound_type="memory",
            ),
        ],
    )
    findings = RooflineOpDetector().detect(ir)
    assert [f.evidence["op_name"] for f in findings] == ["aten::_softmax", "humming::launch_kernel"]


def test_single_rank_exposed_comm_reports_collective_kernel_breakdown(tmp_path: Path) -> None:
    """Single-rank traces with high exposed NCCL must report top collective kernel count/total/avg latency."""
    events = []
    t = 1_000_000.0
    corr = 1
    for _ in range(150):
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "ampere_bf16_gemm_kernel",
                "pid": 0,
                "tid": 7,
                "ts": t,
                "dur": 100.0,
                "args": {"correlation": corr, "stream": 7},
            }
        )
        corr += 1
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)",
                "pid": 0,
                "tid": 7,
                "ts": t + 102.0,
                "dur": 45.0,
                "args": {"correlation": corr, "stream": 7},
            }
        )
        corr += 1
        t += 150.0

    trace_file = tmp_path / "single_rank_nccl_latency.json"
    trace_file.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    report = analyze_trace(trace_file, enable_critical_path=False)
    si = report.ir.straggler_info
    assert si.total_comm_kernel_count == 150
    assert len(si.top_comm_kernels) == 1
    assert "AllReduce_Sum_bf16_RING_LL" in si.top_comm_kernels[0].kernel_name
    assert abs(si.top_comm_kernels[0].avg_us - 45.0) < 1e-3

    cf = next(f for f in report.findings if f.category == "STRAGGLER_COMM")
    assert cf.evidence["total_comm_kernel_count"] == 150
    assert cf.evidence["top_comm_kernels"][0]["count"] == 150
    assert abs(cf.evidence["top_comm_kernels"][0]["avg_us"] - 45.0) < 0.2
    assert "AllReduce_Sum_bf16_RING_LL" in cf.summary
    assert "latency-bound" in cf.root_cause.lower()


def test_compute_path_labels_rocm_backends_and_handles_zero_dur_launch() -> None:
    """ROCm miopen/rocblas ops must not be mislabeled as cudnn/cublas, and dur==0 launches must still link."""
    from tracesieve.analyzers.compute_path import extract_compute_path_profile

    events = [
        {"ph": "X", "cat": "cpu_op", "name": "aten::miopen_convolution", "pid": 1, "tid": 1, "ts": 100.0, "dur": 50.0},
        {"ph": "X", "cat": "hip_runtime", "name": "hipLaunchKernel", "pid": 1, "tid": 1, "ts": 110.0, "dur": 0.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "miopenConv_sgemm_fp32", "pid": 0, "tid": 7, "ts": 120.0, "dur": 10_000.0, "args": {"correlation": 1, "stream": 7}},
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": 200.0, "dur": 50.0},
        {"ph": "X", "cat": "hip_runtime", "name": "hipLaunchKernel", "pid": 1, "tid": 1, "ts": 210.0, "dur": 0.0, "args": {"correlation": 2}},
        {"ph": "X", "cat": "kernel", "name": "Cijk_Ailk_Bljk_SB_MT64x64_sgemm", "pid": 0, "tid": 7, "ts": 10_200.0, "dur": 8_000.0, "args": {"correlation": 2, "stream": 7}},
    ]
    prof = extract_compute_path_profile(events)
    by_fam = {f.family: f for f in prof.families}
    assert by_fam["conv"].backend == "miopen"
    assert by_fam["conv"].forward is not None and by_fam["conv"].forward.scalar_simt_kernel_count == 1
    assert by_fam["gemm"].backend == "rocblas"
    assert by_fam["gemm"].forward is not None and by_fam["gemm"].forward.scalar_simt_kernel_count == 1

    # Dominant backend by GPU time must win over an earlier default-labeled kernel (e.g., CUTLASS after aten::mm)
    cutlass_events = [
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": 100.0, "dur": 50.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 110.0, "dur": 5.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "generic_bias_kernel", "pid": 0, "tid": 7, "ts": 120.0, "dur": 100.0, "args": {"correlation": 1, "stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "void cutlass::Kernel2<cutlass_80_simt_sgemm_64x64>", "pid": 0, "tid": 7, "ts": 300.0, "dur": 50_000.0, "args": {"stream": 7}},
    ]
    prof_cut = extract_compute_path_profile(cutlass_events)
    assert {f.family: f.backend for f in prof_cut.families}["gemm"] == "cutlass"

    # Trace-level ROCm detection + mangled CK (`_ZN2ck...xdl_cshuffle`) + `vllm::rocm_unquantized_gemm`
    rocm_mangled = [
        {"ph": "X", "cat": "cpu_op", "name": "vllm::rocm_unquantized_gemm", "pid": 1, "tid": 1, "ts": 10.0, "dur": 20.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "hipLaunchKernel", "pid": 1, "tid": 1, "ts": 15.0, "dur": 2.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "_gemm_a16_w16_kernel", "pid": 0, "tid": 7, "ts": 20.0, "dur": 5_000.0, "args": {"correlation": 1, "stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "_ZN2ck16tensor_operation6device49kernel_grouped_conv_fwd_xdl_cshuffle", "pid": 0, "tid": 7, "ts": 6_000.0, "dur": 4_000.0, "args": {"stream": 7}},
    ]
    prof_rm = extract_compute_path_profile(rocm_mangled)
    fams_rm = {f.family: f.backend for f in prof_rm.families}
    assert fams_rm["gemm"] == "rocblas"

    # End-to-end ROCm scalar compute-path report (EN & ZH) must use Matrix Core (MFMA) and rocprofv3
    from tracesieve.detectors.compute_path import ScalarComputePathDetector
    from tracesieve.reporting import render_markdown_report
    from tracesieve.schema import DiagnosisReport, StepSummary, UnifiedTraceIR

    rocm_ir = UnifiedTraceIR(
        source_paths=["rocm_scalar.json"],
        step_summary=StepSummary(total_time_us=25_000.0, compute_us=18_000.0, true_idle_us=7_000.0),
        compute_path_profile=prof,
    )
    rocm_findings = ScalarComputePathDetector().detect(rocm_ir)
    assert rocm_findings
    for f in rocm_findings:
        assert "Matrix Core (MFMA)" in f.title
        assert "Matrix Core (MFMA)" in f.summary
        assert "rocprofv3" in f.root_cause
        assert "Tensor Core" not in f.title
        assert "ncu" not in f.root_cause

    rocm_report = DiagnosisReport(ir=rocm_ir, findings=rocm_findings)
    md_en = render_markdown_report(rocm_report, lang="en")
    md_zh = render_markdown_report(rocm_report, lang="zh")
    assert "Matrix Core GPU Time" in md_en and "rocprofv3" in md_en and "Nsight Compute" not in md_en
    assert "Matrix Core GPU 耗时" in md_zh and "rocprofv3" in md_zh and "Nsight Compute" not in md_zh
    assert "非 Matrix Core (MFMA)" in md_zh


def test_rocm_matrix_core_mfma_xdlops_and_wrw_direction() -> None:
    """AMD Tensile MFMA, CK XDLops, and MIOpen iGEMM gtcx kernels must count as Matrix Core, and wrw as backward."""
    from tracesieve.analyzers.compute_path import extract_compute_path_profile
    from tracesieve.core.kineto import classify_compute_kernel_path

    assert classify_compute_kernel_path("Cijk_Ailk_Bljk_B_BS_MT64x288x64_MI16x16x1_SN") == "tensor_core"
    assert classify_compute_kernel_path("_ZN2ck16tensor_operation6device39kernel_grouped_conv_fwd_xdl_cshuffle_v3") == "tensor_core"
    assert classify_compute_kernel_path("_ZN2ck16tensor_operation6device37kernel_batched_gemm_xdlops_bwd_weight") == "tensor_core"
    assert classify_compute_kernel_path("igemm_wrw_gtcx3_nhwc_bf16_bx0_ex1") == "tensor_core"
    assert classify_compute_kernel_path("Cijk_Ailk_Bljk_SB_MT64x64_sgemm") == "scalar_simt"

    events = [
        {"ph": "X", "cat": "kernel", "name": "Cijk_Ailk_Bljk_B_BS_MT64x288x64_MI16x16x1_SN", "pid": 0, "tid": 7, "ts": 100.0, "dur": 2000.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "igemm_fwd_gtcx3_nhwc_bf16_bx0_ex1", "pid": 0, "tid": 7, "ts": 2200.0, "dur": 1500.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "igemm_wrw_gtcx3_nhwc_bf16_bx0_ex1", "pid": 0, "tid": 7, "ts": 3800.0, "dur": 1800.0, "args": {"stream": 7}},
    ]
    prof = extract_compute_path_profile(events)
    by_fam = {f.family: f for f in prof.families}
    assert by_fam["gemm"].backend == "rocblas"
    assert abs(by_fam["gemm"].total_tensor_core_us - 2000.0) < 1e-3
    assert by_fam["conv"].backend == "miopen"
    assert by_fam["conv"].forward is not None and abs(by_fam["conv"].forward.tensor_core_total_us - 1500.0) < 1e-3
    assert by_fam["conv"].backward is not None and abs(by_fam["conv"].backward.tensor_core_total_us - 1800.0) < 1e-3
