"""Core E2E tests: Ragged Loop, Sync Drain, Launch Overhead, Call-Site normalization, and A/B diff."""

from __future__ import annotations

import json
from pathlib import Path

from tracesieve import analyze_trace, compare_traces
from tracesieve.reporting import render_comparison_markdown, render_markdown_report


def _build_occ4d_baseline_trace(path: Path) -> Path:
    """Synthetic PyTorch Kineto trace mimicking Occ4D variable-length single_loss + sync + DataLoader wait."""
    events = []
    t = 1_000_000.0
    pid_cpu = 100
    tid_main = 100
    pid_gpu = 0
    stream = 7

    # 1. DataLoader wait (25 ms GPU starvation at start of step)
    events.append(
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "enumerate(DataLoader)#_MultiProcessingDataLoaderIter.__next__",
            "pid": pid_cpu,
            "tid": tid_main,
            "ts": t,
            "dur": 25_000.0,
        }
    )
    t += 25_000.0

    # 2. Variable-length sequential loop: single_loss called 24 times with distinct shapes
    loop_start = t
    corr = 100
    for i in range(24):
        n_pts = 17 + i * 13
        op_ts = t
        op_dur = 60.0
        events.append(
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "aten::cross_entropy_loss",
                "pid": pid_cpu,
                "tid": tid_main,
                "ts": op_ts,
                "dur": op_dur,
                "args": {"External id": corr, "Input Dims": [[n_pts, 16], [n_pts]]},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "pid": pid_cpu,
                "tid": tid_main,
                "ts": op_ts + 25.0,
                "dur": 12.0,
                "args": {"correlation": corr, "External id": corr},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "nll_loss_forward_reduce_cuda_kernel_2d",
                "pid": pid_gpu,
                "tid": stream,
                "ts": op_ts + 40.0,
                "dur": 15.0,
                "args": {"correlation": corr, "External id": corr, "stream": stream},
            }
        )
        t += 90.0
        corr += 1

    events.append(
        {
            "ph": "X",
            "cat": "python_function",
            "name": "occ4d/losses.py(88): compute_single_loss",
            "pid": pid_cpu,
            "tid": tid_main,
            "ts": loop_start - 5.0,
            "dur": (t - loop_start) + 10.0,
        }
    )

    # 3. Implicit host-device sync drain starting while GPU is still finishing
    sync_ts = t - 48.0
    events.append(
        {
            "ph": "X",
            "cat": "python_function",
            "name": "occ4d/refine.py(142): filter_valid_patches",
            "pid": pid_cpu,
            "tid": tid_main,
            "ts": sync_ts - 5.0,
            "dur": 8_050.0,
        }
    )
    events.append(
        {
            "ph": "X",
            "cat": "cuda_runtime",
            "name": "cudaStreamSynchronize",
            "pid": pid_cpu,
            "tid": tid_main,
            "ts": sync_ts,
            "dur": 8_000.0,
            "args": {"correlation": corr},
        }
    )
    corr += 1
    gemm_op_ts = sync_ts + 8_010.0
    events.append(
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "aten::mm",
            "pid": pid_cpu,
            "tid": tid_main,
            "ts": gemm_op_ts,
            "dur": 40.0,
            "args": {"External id": corr, "Input Dims": [[2048, 1024], [1024, 1024]]},
        }
    )
    events.append(
        {
            "ph": "X",
            "cat": "cuda_runtime",
            "name": "cudaLaunchKernel",
            "pid": pid_cpu,
            "tid": tid_main,
            "ts": gemm_op_ts + 10.0,
            "dur": 10.0,
            "args": {"correlation": corr, "External id": corr},
        }
    )
    events.append(
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ampere_bf16_gemm_kernel",
            "pid": pid_gpu,
            "tid": stream,
            "ts": gemm_op_ts + 30.0,
            "dur": 12_000.0,
            "args": {"correlation": corr, "External id": corr, "stream": stream},
        }
    )

    path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    return path


def _build_occ4d_optimized_trace(path: Path) -> Path:
    """Synthetic trace after Ragged Patch + Padding parallelization and removing sync."""
    events = []
    t = 1_000_000.0
    pid_cpu = 100
    tid_main = 100
    pid_gpu = 0
    stream = 7
    corr = 200

    events.append(
        {
            "ph": "X",
            "cat": "python_function",
            "name": "occ4d/losses.py(110): compute_ragged_padded_loss",
            "pid": pid_cpu,
            "tid": tid_main,
            "ts": t,
            "dur": 80.0,
        }
    )
    events.append(
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "aten::cross_entropy_loss",
            "pid": pid_cpu,
            "tid": tid_main,
            "ts": t + 5.0,
            "dur": 40.0,
            "args": {"External id": corr, "Input Dims": [[24, 320, 16], [24, 320]]},
        }
    )
    events.append(
        {
            "ph": "X",
            "cat": "cuda_runtime",
            "name": "cudaLaunchKernel",
            "pid": pid_cpu,
            "tid": tid_main,
            "ts": t + 20.0,
            "dur": 10.0,
            "args": {"correlation": corr, "External id": corr},
        }
    )
    events.append(
        {
            "ph": "X",
            "cat": "kernel",
            "name": "nll_loss_forward_reduce_cuda_kernel_2d",
            "pid": pid_gpu,
            "tid": stream,
            "ts": t + 40.0,
            "dur": 300.0,
            "args": {"correlation": corr, "External id": corr, "stream": stream},
        }
    )
    corr += 1
    events.append(
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "aten::mm",
            "pid": pid_cpu,
            "tid": tid_main,
            "ts": t + 90.0,
            "dur": 30.0,
            "args": {"External id": corr, "Input Dims": [[2048, 1024], [1024, 1024]]},
        }
    )
    events.append(
        {
            "ph": "X",
            "cat": "cuda_runtime",
            "name": "cudaLaunchKernel",
            "pid": pid_cpu,
            "tid": tid_main,
            "ts": t + 100.0,
            "dur": 10.0,
            "args": {"correlation": corr, "External id": corr},
        }
    )
    events.append(
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ampere_bf16_gemm_kernel",
            "pid": pid_gpu,
            "tid": stream,
            "ts": t + 345.0,
            "dur": 12_000.0,
            "args": {"correlation": corr, "External id": corr, "stream": stream},
        }
    )

    path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    return path


def test_detects_ragged_loop_sync_and_dataloader(tmp_path: Path) -> None:
    base_file = _build_occ4d_baseline_trace(tmp_path / "occ4d_baseline.json")
    report = analyze_trace(base_file, enable_critical_path=False)

    categories = {f.category for f in report.findings}
    assert "RAGGED_LOOP" in categories
    assert "SYNC_DRAIN" in categories
    assert "DATALOADER_STARVATION" in categories

    ragged = next(f for f in report.findings if f.category == "RAGGED_LOOP")
    assert ragged.evidence["total_op_calls"] == 24
    assert ragged.evidence["max_unique_shapes"] == 24
    assert any("CUDA Graphs" in a for a in ragged.anti_recommendations)

    md = render_markdown_report(report)
    assert "TraceSieve Diagnosis Report" in md
    assert "RAGGED_LOOP" in md


def test_ab_comparison_resolves_bottlenecks(tmp_path: Path) -> None:
    base_file = _build_occ4d_baseline_trace(tmp_path / "baseline.json")
    opt_file = _build_occ4d_optimized_trace(tmp_path / "optimized.json")

    comp = compare_traces(
        base_file,
        opt_file,
        baseline_label="Occ4D Single Loss",
        candidate_label="Occ4D Ragged Padding",
        enable_critical_path=False,
    )
    assert "RAGGED_LOOP" in comp.resolved_categories
    assert "SYNC_DRAIN" in comp.resolved_categories
    assert "DATALOADER_STARVATION" in comp.resolved_categories

    md = render_comparison_markdown(comp)
    assert "Occ4D Single Loss" in md
    assert "Occ4D Ragged Padding" in md


def test_detects_cpu_launch_overhead_starvation(tmp_path: Path) -> None:
    """Static-shape eager small-kernel workload should trigger LAUNCH_OVERHEAD with CUDA Graph advice."""
    events = []
    t = 2_000_000.0
    pid_cpu = 200
    tid_main = 200
    pid_gpu = 0
    stream = 7
    corr = 500

    for _ in range(40):
        events.append(
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "aten::add",
                "pid": pid_cpu,
                "tid": tid_main,
                "ts": t,
                "dur": 90.0,
                "args": {"External id": corr, "Input Dims": [[32, 256], [32, 256]]},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "pid": pid_cpu,
                "tid": tid_main,
                "ts": t + 75.0,
                "dur": 10.0,
                "args": {"correlation": corr, "External id": corr},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "vectorized_elementwise_kernel_add",
                "pid": pid_gpu,
                "tid": stream,
                "ts": t + 95.0,
                "dur": 12.0,
                "args": {"correlation": corr, "External id": corr, "stream": stream},
            }
        )
        t += 130.0
        corr += 1

    trace_file = tmp_path / "small_eager.json"
    trace_file.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    report = analyze_trace(trace_file, enable_critical_path=False)
    categories = {f.category for f in report.findings}
    assert "LAUNCH_OVERHEAD" in categories
    assert "RAGGED_LOOP" not in categories

    launch_finding = next(f for f in report.findings if f.category == "LAUNCH_OVERHEAD")
    assert launch_finding.evidence["static_shape_friendly"] is True
    assert launch_finding.evidence["starved_idle_pct"] >= 70.0
    assert any("CUDA Graph" in r or "reduce-overhead" in r for r in launch_finding.recommendations)


def test_call_site_strips_addresses_and_skips_builtins(tmp_path: Path) -> None:
    """Distinct `at 0x...` Tensor addresses on `<built-in method>` frames must collapse into one call site."""
    events = []
    t = 3_000_000.0
    pid_cpu = 300
    tid_main = 300
    pid_gpu = 0
    stream = 7
    corr = 800
    loop_start = t

    for i in range(16):
        n_pts = 32 + i * 11
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": f"<built-in method softmax of Tensor object at 0x7ce279d2{i:04x}>",
                "pid": pid_cpu,
                "tid": tid_main,
                "ts": t - 2.0,
                "dur": 58.0,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "aten::_softmax",
                "pid": pid_cpu,
                "tid": tid_main,
                "ts": t,
                "dur": 50.0,
                "args": {"External id": corr, "Input Dims": [[n_pts, 64]]},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "pid": pid_cpu,
                "tid": tid_main,
                "ts": t + 20.0,
                "dur": 10.0,
                "args": {"correlation": corr, "External id": corr},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "cunn_SoftMaxForward",
                "pid": pid_gpu,
                "tid": stream,
                "ts": t + 35.0,
                "dur": 14.0,
                "args": {"correlation": corr, "External id": corr, "stream": stream},
            }
        )
        t += 80.0
        corr += 1

    events.append(
        {
            "ph": "X",
            "cat": "python_function",
            "name": "occ4d/refine.py(64): refine_patches",
            "pid": pid_cpu,
            "tid": tid_main,
            "ts": loop_start - 10.0,
            "dur": (t - loop_start) + 20.0,
        }
    )

    trace_file = tmp_path / "builtin_addr_loop.json"
    trace_file.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    report = analyze_trace(trace_file, enable_critical_path=False)
    ragged = [f for f in report.findings if f.category == "RAGGED_LOOP"]
    assert len(ragged) == 1
    assert ragged[0].evidence["total_op_calls"] == 16
    assert "0x" not in ragged[0].evidence["call_site"]
    assert "<built-in" not in ragged[0].evidence["call_site"]
    assert "occ4d/refine.py(64): refine_patches" in ragged[0].evidence["call_site"]


def test_gpu_wait_detector_surfaces_queued_stream_wait_and_runtime_starvation() -> None:
    """High-share UNEXPLAINED_GPU_WAIT (StreamWaitEvent) must emit GPU_QUEUE_WAIT; non-sync RUNTIME_DOMINATED goes to LAUNCH_OVERHEAD."""
    from tracesieve.detectors.gpu_wait import GpuWaitDetector
    from tracesieve.detectors.launch_overhead import LaunchOverheadDetector
    from tracesieve.reporting import render_markdown_report
    from tracesieve.schema import DiagnosisReport, IdleGapRecord, StepSummary, UnifiedTraceIR

    # Case 1: Queued GPU stream wait behind a cross-stream event dependency
    ir_wait = UnifiedTraceIR(
        source_paths=["stream_wait_trace.json"],
        step_summary=StepSummary(total_time_us=500_000.0, compute_us=100_000.0, true_idle_us=400_000.0),
        idle_gaps=[
            IdleGapRecord(
                gap_id=0,
                start_us=0.0,
                end_us=380_000.0,
                dur_us=380_000.0,
                label="UNEXPLAINED_GPU_WAIT",
                sub_label="unqueued",
                drain_type="starved",
                top_runtime="cudaStreamWaitEvent",
                submit_latency_us=379_500.0,
                covering_cpu_op="aten::copy_",
                call_stack="trainer.py(120): step -> aten::copy_",
            )
        ],
    )
    wait_findings = GpuWaitDetector().detect(ir_wait)
    assert len(wait_findings) == 1
    wf = wait_findings[0]
    assert wf.category == "GPU_QUEUE_WAIT"
    assert wf.severity.value == "P0"
    assert wf.evidence["is_stream_wait"] is True
    assert wf.evidence["top_runtime"] == "cudaStreamWaitEvent"
    assert "cudaStreamWaitEvent" in wf.title
    assert LaunchOverheadDetector().detect(ir_wait) == []

    md_zh = render_markdown_report(DiagnosisReport(ir=ir_wait, findings=wait_findings), lang="zh")
    assert "GPU 队列/跨流事件挂起导致空闲" in md_zh
    assert "cudaStreamWaitEvent" in md_zh

    # Case 2: Non-sync RUNTIME_DOMINATED should be captured by LaunchOverheadDetector
    ir_rt = UnifiedTraceIR(
        source_paths=["runtime_overhead.json"],
        step_summary=StepSummary(total_time_us=100_000.0, compute_us=50_000.0, true_idle_us=50_000.0),
        idle_gaps=[
            IdleGapRecord(
                gap_id=1,
                start_us=0.0,
                end_us=40_000.0,
                dur_us=40_000.0,
                label="RUNTIME_DOMINATED",
                drain_type="starved",
                top_runtime="cudaGetDeviceProperties",
                covering_cpu_op="model.py(10): forward",
            )
        ],
    )
    lo_findings = LaunchOverheadDetector().detect(ir_rt)
    assert len(lo_findings) == 1
    assert lo_findings[0].category == "LAUNCH_OVERHEAD"
    assert GpuWaitDetector().detect(ir_rt) == []


def test_native_analyzers_scale_linearly_on_large_traces() -> None:
    """Native op_tree and timeline analyzers must correlate ops, Python stacks, and idle gaps in O(E log E)."""
    import time

    from tracesieve.analyzers.op_tree import build_op_tree
    from tracesieve.analyzers.timeline import analyze_timeline

    n = 8_000
    events = [
        # Long-lived outer Python frame spanning the entire trace (tests against worst-case interval scans)
        {"ph": "X", "cat": "python_function", "name": "train.py(1): main_loop", "pid": 1, "tid": 10, "ts": 0.0, "dur": n * 100.0 + 1000.0},
    ]
    for i in range(n):
        ts = 100.0 + i * 100.0
        corr = i + 1
        events.append({"ph": "X", "cat": "python_function", "name": "model.py(42): forward", "pid": 1, "tid": 10, "ts": ts, "dur": 40.0})
        events.append({"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 10, "ts": ts + 2.0, "dur": 25.0})
        events.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 10, "ts": ts + 10.0, "dur": 5.0, "args": {"correlation": corr}})
        events.append({"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm_kernel", "pid": 0, "tid": 7, "ts": ts + 20.0, "dur": 50.0, "args": {"correlation": corr, "stream": 7}})
    # One explicit sync drain gap at the end
    sync_ts = 100.0 + n * 100.0
    events.append({"ph": "X", "cat": "python_function", "name": "train.py(88): log_step", "pid": 1, "tid": 10, "ts": sync_ts, "dur": 200.0})
    events.append({"ph": "X", "cat": "cpu_op", "name": "aten::item", "pid": 1, "tid": 10, "ts": sync_ts + 5.0, "dur": 150.0})
    events.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamSynchronize", "pid": 1, "tid": 10, "ts": sync_ts + 10.0, "dur": 140.0})
    events.append({"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm_kernel", "pid": 0, "tid": 7, "ts": sync_ts + 250.0, "dur": 50.0, "args": {"correlation": n + 1, "stream": 7}})

    t0 = time.perf_counter()
    ot = build_op_tree(events)
    tl = analyze_timeline(events)
    elapsed = time.perf_counter() - t0

    assert elapsed < 3.0, f"Native analyzers too slow ({elapsed:.2f}s for {len(events)} events)"
    assert len(ot.op_aggregates) == 1
    op = ot.op_aggregates[0]
    assert op.op_name == "aten::mm"
    assert op.call_count == n
    assert op.total_kernel_launches == n
    assert "model.py(42): forward" in op.call_site
    sync_gaps = [g for g in tl.idle_gaps if g.sync_call_name == "cudaStreamSynchronize"]
    assert len(sync_gaps) == 1
    assert "train.py(88): log_step" in (sync_gaps[0].call_stack or "")


def test_multi_rank_pin_rank_and_straggler_capability_reprobe(tmp_path: Path, monkeypatch) -> None:
    """Explicit --rank must pin focus/CP rank; unpinned straggler switch must re-probe focus rank capabilities."""
    import tracesieve.engine as engine_mod
    from tracesieve.analyzers.critical_path import CriticalPathResult
    from tracesieve.analyzers.distributed import DistributedResult
    from tracesieve.schema import CriticalPathInfo, StragglerInfo

    # Rank 0 has NO python_function events; Rank 1 HAS python_function events
    r0_events = [
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 100, "tid": 100, "ts": 1000.0, "dur": 50.0, "args": {"External id": 1}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 100, "tid": 100, "ts": 1010.0, "dur": 10.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm_kernel", "pid": 0, "tid": 7, "ts": 1025.0, "dur": 500.0, "args": {"correlation": 1, "stream": 7}},
    ]
    r1_events = [
        {"ph": "X", "cat": "python_function", "name": "model.py(12): forward", "pid": 200, "tid": 200, "ts": 990.0, "dur": 100.0},
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 200, "tid": 200, "ts": 1000.0, "dur": 50.0, "args": {"External id": 2}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 200, "tid": 200, "ts": 1010.0, "dur": 10.0, "args": {"correlation": 2}},
        {"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm_kernel", "pid": 0, "tid": 7, "ts": 1025.0, "dur": 900.0, "args": {"correlation": 2, "stream": 7}},
    ]
    (tmp_path / "rank_0.json").write_text(json.dumps({"traceEvents": r0_events}), encoding="utf-8")
    (tmp_path / "rank_1.json").write_text(json.dumps({"traceEvents": r1_events}), encoding="utf-8")

    def fake_dist(rank_files, preloaded_events=None):
        return DistributedResult(
            straggler_info=StragglerInfo(analyzed=True, potential_straggler_ranks=[1]),
        )

    observed_cp_ranks = []

    def fake_cp(events, rank=0, annotation=None, instance_id=0, main_pid=None, step_id=None):
        observed_cp_ranks.append(rank)
        return CriticalPathResult(
            critical_path=CriticalPathInfo(
                succeeded=True,
                rank=rank,
                cp_intervals=[(1025.0, 1925.0)],
            ),
            cp_correlations={1 if rank == 0 else 2},
        )

    monkeypatch.setattr(engine_mod, "analyze_distributed", fake_dist)
    monkeypatch.setattr(engine_mod, "analyze_critical_path", fake_cp)

    # 1. Explicit rank=0 pins both micro-analysis and CP to rank 0 (has_python_stacks=False)
    rep_pinned = engine_mod.analyze_trace(tmp_path, rank=0, enable_critical_path=True)
    assert observed_cp_ranks[-1] == 0
    assert rep_pinned.ir.primary_rank == 0
    assert rep_pinned.ir.capabilities.has_python_stacks is False
    assert rep_pinned.ir.critical_path.rank == 0

    # 2. Unpinned rank=None switches to straggler rank 1 and re-probes rank 1 capabilities (has_python_stacks=True)
    rep_straggler = engine_mod.analyze_trace(tmp_path, rank=None, enable_critical_path=True)
    assert observed_cp_ranks[-1] == 1
    assert rep_straggler.ir.primary_rank == 1
    assert rep_straggler.ir.capabilities.has_python_stacks is True
    assert rep_straggler.ir.critical_path.rank == 1

    # 3. Defensive rank-mismatch guard skips misaligned CP alignment with a warning
    def fake_cp_mismatch(events, rank=0, annotation=None, instance_id=0, main_pid=None, step_id=None):
        return CriticalPathResult(
            critical_path=CriticalPathInfo(succeeded=True, rank=1, cp_intervals=[(1025.0, 1925.0)]),
            cp_correlations={2},
        )

    monkeypatch.setattr(engine_mod, "analyze_critical_path", fake_cp_mismatch)
    rep_guard = engine_mod.analyze_trace(tmp_path, rank=0, enable_critical_path=True)
    assert any("Skipped critical-path alignment" in w for w in rep_guard.ir.warnings)


def test_discover_trace_files_ignores_non_trace_sidecar_json(tmp_path: Path) -> None:
    """Directory discovery must ignore sidecar JSON files (metadata/config/custom non-trace JSON)."""
    import gzip

    from tracesieve.core.loader import discover_trace_files

    (tmp_path / "metadata.json").write_text(json.dumps({"steps": [0, 1]}), encoding="utf-8")
    (tmp_path / "execution_details.json").write_text(json.dumps({"graph_count": 4}), encoding="utf-8")
    (tmp_path / "custom_metrics.json").write_text(json.dumps({"throughput": 1234.5}), encoding="utf-8")
    (tmp_path / "arbitrary_list.json").write_text(json.dumps([{"name": "not_a_trace"}]), encoding="utf-8")
    (tmp_path / "broken.json.gz").write_bytes(b"not valid gzip")
    (tmp_path / "rank_0.json").write_text(json.dumps({"traceEvents": []}), encoding="utf-8")
    with gzip.open(tmp_path / "rank_1.json.gz", "wt", encoding="utf-8") as f:
        json.dump({"schemaVersion": 1, "traceEvents": []}, f)
    (tmp_path / "rank_2.json").write_text(
        json.dumps([{"ph": "X", "cat": "kernel", "name": "gemm", "ts": 0.0, "dur": 100.0}]),
        encoding="utf-8",
    )

    found = discover_trace_files(tmp_path)
    assert sorted(found.keys()) == [0, 1, 2]
    assert Path(found[0]).name == "rank_0.json"
    assert Path(found[1]).name == "rank_1.json.gz"
    assert Path(found[2]).name == "rank_2.json"


def test_rocm_hip_rccl_and_trailing_idle_in_native_analyzers_and_loader(tmp_path: Path) -> None:
    """ROCm HIP runtime / RCCL comm kernels and trailing idle gaps must work in loader and native analyzers."""
    from tracesieve.analyzers.op_tree import build_op_tree
    from tracesieve.analyzers.timeline import analyze_timeline
    from tracesieve.core.loader import probe_capabilities

    events = [
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 10, "tid": 10, "ts": 1000.0, "dur": 100.0},
        {"ph": "X", "cat": "hip_runtime", "name": "hipLaunchKernel", "pid": 10, "tid": 10, "ts": 1020.0, "dur": 10.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "Cijk_gemm_bf16", "pid": 0, "tid": 3, "ts": 1040.0, "dur": 1000.0, "args": {"correlation": 1, "stream": 3}},
        # Blocking hipMemcpyWithStream causing a 600us GPU idle gap
        {"ph": "X", "cat": "cpu_op", "name": "aten::copy_", "pid": 10, "tid": 10, "ts": 2040.0, "dur": 600.0},
        {"ph": "X", "cat": "hip_runtime", "name": "hipMemcpyWithStream", "pid": 10, "tid": 10, "ts": 2045.0, "dur": 590.0},
        # RCCL collective kernel
        {"ph": "X", "cat": "hip_runtime", "name": "hipLaunchKernel", "pid": 10, "tid": 10, "ts": 2640.0, "dur": 10.0, "args": {"correlation": 2}},
        {"ph": "X", "cat": "kernel", "name": "rcclKernel_AllReduce_Sum_bf16", "pid": 0, "tid": 4, "ts": 2640.0, "dur": 800.0, "args": {"correlation": 2, "stream": 4}},
        # Non-blocking tiny 5us cudaMemcpyAsync during a 200us gap must NOT be blamed as sync_drain
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaMemcpyAsync", "pid": 10, "tid": 10, "ts": 3450.0, "dur": 5.0},
        {"ph": "X", "cat": "kernel", "name": "Cijk_gemm_bf16", "pid": 0, "tid": 3, "ts": 3640.0, "dur": 500.0, "args": {"correlation": 3, "stream": 3}},
        {"ph": "X", "cat": "hip_runtime", "name": "hipStreamSynchronize", "pid": 10, "tid": 10, "ts": 4140.0, "dur": 20.0},
    ]
    tf = tmp_path / "rocm_trace.json"
    tf.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    caps, _ = probe_capabilities({0: str(tf)}, 0)
    assert caps.has_nccl_events is True
    assert caps.has_cuda_sync_events is True

    # Trailing DataLoader wait extending beyond the last GPU kernel (4140 -> 5200)
    tl = analyze_timeline(events, dataloader_intervals=[(4200.0, 5200.0)])
    ot = build_op_tree(events)

    assert abs(tl.step_summary.exposed_comm_us - 800.0) < 1e-3
    assert any(o.op_name == "aten::mm" and o.total_kernel_launches == 1 for o in ot.op_aggregates)
    sync_names = [g.sync_call_name for g in tl.idle_gaps if g.sync_call_name]
    assert "hipMemcpyWithStream" in sync_names
    assert "cudaMemcpyAsync" not in sync_names
    # Trailing gap [4140, 5200] must be captured
    assert any(g.start_us >= 4139.0 and g.end_us >= 5199.0 for g in tl.idle_gaps)


def test_unattributed_top_level_ops_do_not_trigger_ragged_loop_or_suppress_cuda_graph() -> None:
    """Without Python stacks, distinct static layers collapse to <top-level> and must not false-fire RAGGED_LOOP."""
    from tracesieve.detectors.launch_overhead import LaunchOverheadDetector
    from tracesieve.detectors.ragged_loop import RaggedLoopDetector
    from tracesieve.schema import IdleGapRecord, OpAggregateRecord, StepSummary, UnifiedTraceIR

    ir = UnifiedTraceIR(
        source_paths=["no_stack_trace.json"],
        step_summary=StepSummary(total_time_us=20_000.0, compute_us=10_000.0, true_idle_us=10_000.0),
        op_aggregates=[
            OpAggregateRecord(
                op_name="aten::mm",
                call_site="<top-level>",
                call_count=12,
                total_cpu_us=400.0,
                total_gpu_us=240.0,
                mean_gpu_us=20.0,
                total_kernel_launches=12,
                unique_shape_count=6,
                sample_shapes=["[32, 64]x[64, 128]", "[32, 128]x[128, 256]", "[32, 256]x[256, 64]"],
            )
        ],
        idle_gaps=[
            IdleGapRecord(
                gap_id=i,
                start_us=float(i * 1000),
                end_us=float(i * 1000 + 400),
                dur_us=400.0,
                label="CPU_OP_DOMINATED",
                covering_cpu_op="aten::mm",
            )
            for i in range(10)
        ],
    )

    assert RaggedLoopDetector().detect(ir) == []
    launch_findings = LaunchOverheadDetector().detect(ir)
    assert len(launch_findings) == 1
    assert launch_findings[0].evidence["static_shape_friendly"] is True


def test_cli_returns_clean_error_on_missing_or_corrupt_trace(tmp_path: Path, capsys) -> None:
    """CLI analyze/diff must report clean stderr errors and exit code 1 instead of raw tracebacks."""
    from tracesieve.cli import main

    # Missing file
    rc = main(["analyze", str(tmp_path / "does_not_exist.json")])
    err = capsys.readouterr().err
    assert rc == 1
    assert "Error analyzing trace:" in err

    # Corrupt JSON
    bad = tmp_path / "corrupt.json"
    bad.write_text("{not valid json", encoding="utf-8")
    rc = main(["analyze", str(bad)])
    err = capsys.readouterr().err
    assert rc == 1
    assert "Error analyzing trace:" in err

    # Missing baseline in diff
    rc = main(["diff", str(tmp_path / "a.json"), str(tmp_path / "b.json")])
    err = capsys.readouterr().err
    assert rc == 1
    assert "Error comparing traces:" in err

    # Unwritable output path (directory as output file)
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"traceEvents": []}), encoding="utf-8")
    rc = main(["analyze", str(good), "--no-critical-path", "-o", str(tmp_path)])
    err = capsys.readouterr().err
    assert rc == 1
    assert "Error writing output:" in err
