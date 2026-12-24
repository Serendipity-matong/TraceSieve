"""Unit tests for TraceSieve's native, dependency-free Kineto trace analyzers."""

from __future__ import annotations

import time

from tracesieve.analyzers.critical_path import analyze_critical_path
from tracesieve.analyzers.distributed import analyze_distributed
from tracesieve.analyzers.op_tree import build_op_tree
from tracesieve.analyzers.timeline import analyze_timeline


def test_native_op_tree_innermost_attribution_and_module_call_site() -> None:
    """Nested aten::linear -> aten::mm must attribute GPU kernel ONLY to innermost aten::mm (no double count)."""
    events = [
        {"ph": "X", "cat": "user_annotation", "name": "nn.Module: Linear_0", "pid": 1, "tid": 10, "ts": 90.0, "dur": 120.0},
        {"ph": "X", "cat": "python_function", "name": "model.py(42): forward", "pid": 1, "tid": 10, "ts": 95.0, "dur": 110.0},
        {"ph": "X", "cat": "python_function", "name": "<built-in method linear of type object at 0x7f123456>", "pid": 1, "tid": 10, "ts": 98.0, "dur": 100.0},
        {"ph": "X", "cat": "cpu_op", "name": "aten::linear", "pid": 1, "tid": 10, "ts": 100.0, "dur": 90.0, "args": {"Input Dims": [[32, 128], [64, 128]]}},
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 10, "ts": 110.0, "dur": 60.0, "args": {"Input Dims": [[32, 128], [128, 64]]}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 10, "ts": 125.0, "dur": 10.0, "args": {"correlation": 7}},
        {"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm_kernel", "pid": 0, "tid": 3, "ts": 150.0, "dur": 400.0, "args": {"correlation": 7, "stream": 3}},
        # Direct External-id link without cuda_runtime event
        {"ph": "X", "cat": "cpu_op", "name": "aten::softmax", "pid": 1, "tid": 10, "ts": 250.0, "dur": 40.0, "args": {"External id": 8, "Input Dims": [[32, 64]]}},
        {"ph": "X", "cat": "kernel", "name": "softmax_warp_forward", "pid": 0, "tid": 3, "ts": 560.0, "dur": 50.0, "args": {"External id": 8, "stream": 3}},
        # ROCm hip_runtime orphan launch with no cpu_op
        {"ph": "X", "cat": "hip_runtime", "name": "hipLaunchKernel", "pid": 1, "tid": 10, "ts": 310.0, "dur": 8.0, "args": {"correlation": 9}},
        {"ph": "X", "cat": "kernel", "name": "Cijk_gemm_bf16", "pid": 0, "tid": 3, "ts": 620.0, "dur": 120.0, "args": {"correlation": 9, "stream": 3}},
    ]

    res = build_op_tree(events)
    by_op = {o.op_name: o for o in res.op_aggregates}

    # Outer aten::linear must NOT double-count aten::mm's kernel
    assert "aten::linear" not in by_op
    assert "aten::mm" in by_op
    mm = by_op["aten::mm"]
    assert mm.call_count == 1
    assert mm.total_kernel_launches == 1
    assert abs(mm.total_gpu_us - 400.0) < 1e-6
    assert mm.call_site == "nn.Module: Linear -> model.py(42): forward"
    assert mm.bound_type == "compute"
    assert mm.kernel_breakdown[0].exec_path == "tensor_core"

    # External-id fallback works cleanly
    assert "aten::softmax" in by_op
    assert abs(by_op["aten::softmax"].total_gpu_us - 50.0) < 1e-6

    # Orphan hip_runtime launch preserved
    assert "hipLaunchKernel" in by_op
    assert abs(by_op["hipLaunchKernel"].total_gpu_us - 120.0) < 1e-6


def test_native_op_tree_scales_linearly() -> None:
    """Native op_tree must handle 10k ops + spanning outer frame in < 1.5s."""
    n = 10_000
    events = [
        {"ph": "X", "cat": "python_function", "name": "train.py(1): loop", "pid": 1, "tid": 1, "ts": 0.0, "dur": n * 100.0 + 1000.0},
    ]
    for i in range(n):
        ts = 50.0 + i * 100.0
        c = i + 1
        events.append({"ph": "X", "cat": "python_function", "name": "block.py(10): fwd", "pid": 1, "tid": 1, "ts": ts, "dur": 40.0})
        events.append({"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": ts + 2.0, "dur": 25.0})
        events.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": ts + 10.0, "dur": 5.0, "args": {"correlation": c}})
        events.append({"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm_kernel", "pid": 0, "tid": 7, "ts": ts + 20.0, "dur": 50.0, "args": {"correlation": c, "stream": 7}})

    t0 = time.perf_counter()
    res = build_op_tree(events)
    dt = time.perf_counter() - t0
    assert dt < 1.5, f"build_op_tree too slow: {dt:.2f}s"
    assert len(res.op_aggregates) == 1
    assert res.op_aggregates[0].call_count == n
    assert res.op_aggregates[0].call_site == "block.py(10): fwd"


def test_native_timeline_distinguishes_stream_wait_sync_and_starvation() -> None:
    """Native timeline must separate queued StreamWaitEvent waits, sync drains, and CPU starvation."""
    events = [
        # Kernel 1: [1000, 1100]
        {"ph": "X", "cat": "cuda_runtime", "name": "hipLaunchKernel", "pid": 1, "tid": 1, "ts": 990.0, "dur": 5.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "k1", "pid": 0, "tid": 2, "ts": 1000.0, "dur": 100.0, "args": {"correlation": 1, "stream": 2}},
        # Gap 1: [1100, 5100] (4000us) — host submits hipStreamWaitEvent + hipLaunchKernel immediately at 1110,
        # then a blocking hipMemcpyWithStream also gets stuck behind it; submit_latency=3985us -> UNEXPLAINED_GPU_WAIT
        {"ph": "X", "cat": "hip_runtime", "name": "hipStreamWaitEvent", "pid": 1, "tid": 1, "ts": 1105.0, "dur": 5.0},
        {"ph": "X", "cat": "hip_runtime", "name": "hipLaunchKernel", "pid": 1, "tid": 1, "ts": 1110.0, "dur": 5.0, "args": {"correlation": 2}},
        {"ph": "X", "cat": "hip_runtime", "name": "hipMemcpyWithStream", "pid": 1, "tid": 1, "ts": 1120.0, "dur": 3990.0},
        {"ph": "X", "cat": "kernel", "name": "k2", "pid": 0, "tid": 3, "ts": 5100.0, "dur": 100.0, "args": {"correlation": 2, "stream": 3}},
        # Gap 2: [5200, 6200] (1000us) — explicit hipFree sync drain before k3 launch
        {"ph": "X", "cat": "cpu_op", "name": "aten::conv2d", "pid": 1, "tid": 1, "ts": 5210.0, "dur": 950.0},
        {"ph": "X", "cat": "hip_runtime", "name": "hipFree", "pid": 1, "tid": 1, "ts": 5220.0, "dur": 920.0},
        {"ph": "X", "cat": "hip_runtime", "name": "hipLaunchKernel", "pid": 1, "tid": 1, "ts": 6180.0, "dur": 5.0, "args": {"correlation": 3}},
        {"ph": "X", "cat": "kernel", "name": "k3", "pid": 0, "tid": 3, "ts": 6200.0, "dur": 100.0, "args": {"correlation": 3, "stream": 3}},
        # Gap 3: [6300, 7300] (1000us) — CPU starvation (no sync, next kernel launched right before 7300)
        {"ph": "X", "cat": "python_function", "name": "model.py(99): prep", "pid": 1, "tid": 1, "ts": 6290.0, "dur": 1020.0},
        {"ph": "X", "cat": "hip_runtime", "name": "hipLaunchKernel", "pid": 1, "tid": 1, "ts": 7285.0, "dur": 5.0, "args": {"correlation": 4}},
        {"ph": "X", "cat": "kernel", "name": "rcclKernel_AllReduce_Sum_bf16", "pid": 0, "tid": 4, "ts": 7300.0, "dur": 200.0, "args": {"correlation": 4, "stream": 4}},
    ]

    tl = analyze_timeline(events)
    assert abs(tl.step_summary.total_time_us - 6500.0) < 1e-3
    assert abs(tl.step_summary.compute_us - 300.0) < 1e-3
    assert abs(tl.step_summary.exposed_comm_us - 200.0) < 1e-3
    assert abs(tl.step_summary.true_idle_us - 6000.0) < 1e-3
    assert len(tl.idle_gaps) == 3

    g0, g1, g2 = tl.idle_gaps
    assert g0.label == "UNEXPLAINED_GPU_WAIT"
    assert g0.top_runtime == "hipStreamWaitEvent"
    assert g0.submit_latency_us >= 3980.0
    assert g1.drain_type == "sync_drain"
    assert g1.sync_call_name == "hipFree"
    assert g2.drain_type == "starved"
    assert g2.label == "CPU_OP_DOMINATED"
    assert "model.py(99): prep" in (g2.call_stack or "")


def test_native_distributed_detects_straggler_overlap_and_comm_skew() -> None:
    """Multi-rank analyzer must detect slow-compute straggler rank and clock-offset-proof collective skew."""
    # 4 ranks: ranks 0,1,2 do 20ms compute + wait 12ms in AllReduce; rank 3 (straggler) does 30ms compute + 2ms AllReduce
    preloaded = {}
    for r in range(4):
        comp_dur = 30_000.0 if r == 3 else 20_000.0
        comm_dur = 2_000.0 if r == 3 else 12_000.0
        # Deliberately shift each rank's clock by different offsets to prove clock-offset immunity
        t0 = 1_000_000.0 + r * 77_000.0
        preloaded[r] = [
            {"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm", "pid": 0, "tid": 7, "ts": t0, "dur": comp_dur},
            # Overlapped small AllGather during compute
            {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllGather", "pid": 0, "tid": 8, "ts": t0 + 1000.0, "dur": 4_000.0},
            # Exposed barrier AllReduce after compute
            {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce_Sum_bf16", "pid": 0, "tid": 8, "ts": t0 + comp_dur, "dur": comm_dur},
        ]

    res = analyze_distributed({r: f"rank_{r}.json" for r in range(4)}, preloaded_events=preloaded)
    s = res.straggler_info
    assert s.analyzed is True
    assert s.potential_straggler_ranks == [3]
    assert abs(s.max_comm_skew_us - 10_000.0) < 1e-3
    assert s.worst_collective_name == "ncclDevKernel_AllReduce_Sum_bf16"
    # Rank 3 overlapped 4ms out of 6ms total comm -> 66.67%
    assert s.comm_comp_overlap_pct_by_rank[3] > 60.0
    # Fast rank 0 overlapped 4ms out of 16ms total comm -> 25.0%
    assert abs(s.comm_comp_overlap_pct_by_rank[0] - 25.0) < 0.5


def test_native_critical_path_filters_hidden_stream_attributes_dl_and_sync_jump() -> None:
    """Critical path must exclude hidden aux-stream kernels, attribute DataLoader wait, and follow sync jumps."""
    events = [
        # ProfilerStep#1 spans [0, 20000]
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "pid": 1, "tid": 1, "ts": 0.0, "dur": 20000.0},
        # DataLoader wait on host: [0, 8000]
        {"ph": "X", "cat": "user_annotation", "name": "enumerate(DataLoader)#_MultiProcessingDataLoaderIter.__next__", "pid": 1, "tid": 1, "ts": 0.0, "dur": 8000.0},
        # Host launches main-stream GEMM (corr=10) and hidden aux-stream kernel (corr=11) right after DataLoader
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 8010.0, "dur": 20.0, "args": {"correlation": 10}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 8040.0, "dur": 20.0, "args": {"correlation": 11}},
        # Main stream GEMM executes [8050, 14050] (6ms)
        {"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm", "pid": 0, "tid": 7, "ts": 8050.0, "dur": 6000.0, "args": {"correlation": 10, "stream": 7}},
        # Hidden aux-stream kernel executes [8100, 10100] (completely hidden behind GEMM!)
        {"ph": "X", "cat": "kernel", "name": "hidden_aux_kernel", "pid": 0, "tid": 8, "ts": 8100.0, "dur": 2000.0, "args": {"correlation": 11, "stream": 8}},
        # Host blocks in cudaStreamSynchronize waiting for GEMM to finish at 14050
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamSynchronize", "pid": 1, "tid": 1, "ts": 8100.0, "dur": 5960.0, "args": {"correlation": 12}},
        # After sync finishes (14060), host does 5.94ms of CPU work until 20000 (no final GPU kernel)
        {"ph": "X", "cat": "cpu_op", "name": "aten::item", "pid": 1, "tid": 1, "ts": 14060.0, "dur": 5940.0},
    ]

    res = analyze_critical_path(events, rank=0)
    cp = res.critical_path
    assert cp.succeeded is True
    assert abs(cp.total_cp_duration_us - 20000.0) < 1.0
    # Sync jump must put main GEMM (corr=10) on CP, while hidden aux kernel (corr=11) is NOT on CP
    assert 10 in res.cp_correlations
    assert 11 not in res.cp_correlations
    # DataLoader [0, 8000] = 40% of 20ms
    assert abs(res.cp_data_loading_us - 8000.0) < 100.0
    assert 35.0 <= cp.bound_breakdown_pct.get("data_loading", 0.0) <= 45.0
    # Main GEMM [8050, 14050] = 30% of 20ms
    assert 25.0 <= cp.bound_breakdown_pct.get("gpu_compute", 0.0) <= 35.0
    # Post-sync CPU work [14050, 20000] = ~30% of 20ms
    assert 25.0 <= cp.bound_breakdown_pct.get("cpu_bound", 0.0) <= 35.0


def test_trace_index_single_pass_bucketing_and_layer_dag() -> None:
    """TraceIndex must bucket Kineto events in one pass, and package imports must obey the 4-layer DAG."""
    import ast
    from pathlib import Path

    from tracesieve.core.trace_index import build_trace_index

    events = [
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#2", "pid": 42, "tid": 1, "ts": 0.0, "dur": 1000.0},
        {"ph": "X", "cat": "python_function", "name": "train.py(10): step", "pid": 42, "tid": 1, "ts": 10.0, "dur": 500.0},
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 42, "tid": 1, "ts": 20.0, "dur": 40.0, "args": {"Input Dims": [[16, 32], [32, 64]]}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 42, "tid": 1, "ts": 25.0, "dur": 5.0, "args": {"correlation": 9}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamSynchronize", "pid": 42, "tid": 1, "ts": 200.0, "dur": 50.0},
        {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "pid": 0, "tid": 8, "ts": 50.0, "dur": 100.0, "args": {"correlation": 9, "stream": 8}},
    ]
    idx = build_trace_index(events, num_ranks=2, rank_ids=[0, 1])
    assert idx.main_pid == "42"
    assert idx.capabilities.profiler_steps == [2]
    assert idx.capabilities.has_gpu_events is True
    assert idx.capabilities.has_input_shapes is True
    assert idx.capabilities.has_python_stacks is True
    assert idx.capabilities.has_nccl_events is True
    assert idx.capabilities.has_cuda_sync_events is True
    assert len(idx.gpu_events) == 1 and idx.gpu_events[0].is_comm is True
    assert 9 in idx.runtime_by_corr
    assert len(idx.cpu_ops) == 1 and idx.cpu_ops[0].shape_str == "[[16, 32], [32, 64]]"
    assert len(idx.host_spans) == 2

    # Verify strict 4-layer DAG across tracesieve/
    pkg_root = Path(__file__).resolve().parent.parent / "tracesieve"
    allowed = {
        "schema": set(),
        "core": {"core", "schema"},
        "analyzers": {"core", "schema"},
        "detectors": {"core", "schema", "detectors"},
        "reporting": {"schema", "reporting"},
        "engine": {"core", "analyzers", "detectors", "schema"},
        "cli": {"engine", "reporting"},
    }
    violations = []
    for path in sorted(pkg_root.rglob("*.py")):
        rel = path.relative_to(pkg_root)
        if rel.name == "__init__.py":
            continue
        layer = rel.parts[0] if len(rel.parts) > 1 else rel.stem
        if layer not in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 1:
                target = (
                    layer
                    if (node.level == 1 and len(rel.parts) > 1)
                    else (node.module or "").split(".")[0]
                )
                if target not in allowed[layer]:
                    violations.append(f"{rel} ({layer}) -> {target}")
    assert violations == [], f"Architecture layer violations: {violations}"


def test_batch1_trace_index_op_tree_loader_and_cp_alignment_regressions(tmp_path) -> None:
    """Verify Batch 1 fixes: corr/ext_id isolation, driver dedup, enclosing op, rank ordering, and CP alignment."""
    import json

    from tracesieve.core.loader import discover_trace_files, load_trace_index
    from tracesieve.core.trace_index import build_trace_index
    from tracesieve.engine import analyze_trace

    # 1. trace_index: malformed fields, null pid/stream, and correlation vs External id isolation
    noisy_events = [
        {"ph": "X", "cat": "kernel", "name": "bad_no_ts", "dur": 100.0},
        {"ph": "X", "cat": "cpu_op", "name": "zero_dur_op", "pid": None, "tid": None, "ts": 1000.0, "dur": 0.0, "args": "not_a_dict"},
        # Non-launch runtime with External id=1 (no correlation!) must NOT collide with GPU kernel correlation=1
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaGetDevice", "pid": 1, "tid": 1, "ts": 500.0, "dur": 5.0, "args": {"External id": 1}},
        # Adjacent short aten::empty ending 0.2us before launch must NOT steal kernel from enclosing aten::mm
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": 1000.0, "dur": 50.0},
        {"ph": "X", "cat": "cpu_op", "name": "aten::empty", "pid": 1, "tid": 1, "ts": 1005.0, "dur": 4.8},
        # cuda_runtime wrapping cuda_driver sharing correlation=1 must NOT double-count kernel
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 1010.0, "dur": 10.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "cuda_driver", "name": "cuLaunchKernel", "pid": 1, "tid": 1, "ts": 1012.0, "dur": 6.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm", "pid": 0, "tid": 7, "ts": 1050.0, "dur": 500.0, "args": {"correlation": 1, "stream": None}},
    ]
    idx = build_trace_index(noisy_events)
    assert idx.main_pid == "1"
    assert idx.runtime_by_corr[1] == (1010.0, 1020.0, "cudaLaunchKernel")
    assert len(idx.gpu_events) == 1
    assert idx.gpu_events[0].stream == "7"

    ot = build_op_tree(idx)
    by_op = {o.op_name: o for o in ot.op_aggregates}
    assert "aten::mm" in by_op
    assert "aten::empty" not in by_op
    assert by_op["aten::mm"].total_kernel_launches == 1
    assert abs(by_op["aten::mm"].total_gpu_us - 500.0) < 1e-6

    # 2. loader: explicit rank_0 must not be stolen by alphabetically earlier unranked file,
    #    and top-level array / null traceEvents must load cleanly
    dir_ranks = tmp_path / "ranks"
    dir_ranks.mkdir()
    (dir_ranks / "a_unranked.json").write_text(json.dumps({"traceEvents": []}), encoding="utf-8")
    (dir_ranks / "rank_0.json").write_text(json.dumps({"traceEvents": None}), encoding="utf-8")
    found = discover_trace_files(dir_ranks)
    assert found[0].endswith("rank_0.json")
    assert found[1].endswith("a_unranked.json")
    idx_null, _ = load_trace_index(found, 0)
    assert idx_null.gpu_events == []

    arr_file = tmp_path / "array_trace.json"
    arr_file.write_text(json.dumps([{"ph": "X", "cat": "kernel", "name": "k", "ts": 10.0, "dur": 5.0}]), encoding="utf-8")
    idx_arr, _ = load_trace_index({0: str(arr_file)}, 0)
    assert len(idx_arr.gpu_events) == 1

    # 3. engine CP alignment: hidden aux-stream kernel & GPU-hidden DataLoader wait must NOT get CP credit
    cp_events = [
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "pid": 1, "tid": 1, "ts": 0.0, "dur": 10000.0},
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": 10.0, "dur": 30.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 15.0, "dur": 10.0, "args": {"correlation": 10}},
        {"ph": "X", "cat": "cpu_op", "name": "aten::relu", "pid": 1, "tid": 1, "ts": 50.0, "dur": 30.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 55.0, "dur": 10.0, "args": {"correlation": 11}},
        # Main stream GEMM occupies [100, 10000] (entire step GPU-busy)
        {"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm", "pid": 0, "tid": 7, "ts": 100.0, "dur": 9900.0, "args": {"correlation": 10, "stream": 7}},
        # Aux stream relu completely hidden behind GEMM [200, 1200]
        {"ph": "X", "cat": "kernel", "name": "relu_kernel", "pid": 0, "tid": 8, "ts": 200.0, "dur": 1000.0, "args": {"correlation": 11, "stream": 8}},
        # DataLoader wait completely hidden behind GEMM [500, 4500]
        {"ph": "X", "cat": "user_annotation", "name": "enumerate(DataLoader)#_MultiProcessingDataLoaderIter.__next__", "pid": 1, "tid": 1, "ts": 500.0, "dur": 4000.0},
    ]
    cp_file = tmp_path / "cp_hidden.json"
    cp_file.write_text(json.dumps({"traceEvents": cp_events}), encoding="utf-8")
    rep = analyze_trace(cp_file, enable_critical_path=True)
    assert rep.ir.critical_path.succeeded is True
    ops = {o.op_name: o for o in rep.ir.op_aggregates}
    assert ops["aten::mm"].cp_gpu_us == 9900.0
    assert ops["aten::relu"].cp_gpu_us == 0.0
    assert rep.ir.dataloader_cp_us == 0.0


def test_batch2_critical_path_timeline_and_distributed_regressions() -> None:
    """Verify Batch 2 fixes: backward-thread CP, sync jump guard, timeline sync bleed / wait search, distributed skew."""
    # 1. critical_path: backward thread (tid=99) launches + post-sync short kernel must not hijack sync jump
    cp_events = [
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "pid": 1, "tid": 1, "ts": 0.0, "dur": 10000.0},
        # Forward GEMM on main thread tid=1: [1000, 3000]
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 990.0, "dur": 10.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "fwd_gemm", "pid": 0, "tid": 7, "ts": 1000.0, "dur": 2000.0, "args": {"correlation": 1, "stream": 7}},
        # Backward thread tid=99 syncs on fwd_gemm at [2500, 3010]
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamSynchronize", "pid": 1, "tid": 99, "ts": 2500.0, "dur": 510.0},
        # Tiny post-sync kernel starting AFTER s_end=3010 ([3015, 3025]) — must NOT be jumped onto by sync [2500, 3010]
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 99, "ts": 3012.0, "dur": 2.0, "args": {"correlation": 2}},
        {"ph": "X", "cat": "kernel", "name": "post_sync_tiny", "pid": 0, "tid": 8, "ts": 3015.0, "dur": 10.0, "args": {"correlation": 2, "stream": 8}},
        # Backward thread does CPU work then launches bwd_gemm [6000, 10000]
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 99, "ts": 5990.0, "dur": 10.0, "args": {"correlation": 3}},
        {"ph": "X", "cat": "kernel", "name": "bwd_gemm", "pid": 0, "tid": 7, "ts": 6000.0, "dur": 4000.0, "args": {"correlation": 3, "stream": 7}},
    ]
    cp_res = analyze_critical_path(cp_events, rank=0)
    assert cp_res.critical_path.succeeded is True
    # Backward GEMM (corr=3) jumped to tid=99 -> sync [2500, 3010] -> fwd_gemm (corr=1), skipping post_sync_tiny (corr=2)
    assert 3 in cp_res.cp_correlations
    assert 1 in cp_res.cp_correlations
    assert 2 not in cp_res.cp_correlations

    # 2. timeline: >200us ahead StreamWaitEvent preserved + sync cannot bleed across short kernel or zero-overlap end
    tl_events = [
        # Kernel 1: [1000, 3000]; host queues StreamWaitEvent + k2 at 1100 (1900us BEFORE gap start 3000!)
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 990.0, "dur": 5.0, "args": {"correlation": 10}},
        {"ph": "X", "cat": "kernel", "name": "k1", "pid": 0, "tid": 2, "ts": 1000.0, "dur": 2000.0, "args": {"correlation": 10, "stream": 2}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamWaitEvent", "pid": 1, "tid": 1, "ts": 1095.0, "dur": 5.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 1100.0, "dur": 5.0, "args": {"correlation": 11}},
        # Gap 1: [3000, 5000] waiting on k2 ([5000, 5040])
        {"ph": "X", "cat": "kernel", "name": "k2", "pid": 0, "tid": 3, "ts": 5000.0, "dur": 40.0, "args": {"correlation": 11, "stream": 3}},
        # Sync ends at 5070, THEN short kernel k3 runs [5080, 5095], THEN Gap 2 [5095, 5500] (CPU starved)
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamSynchronize", "pid": 1, "tid": 1, "ts": 5050.0, "dur": 20.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 5075.0, "dur": 3.0, "args": {"correlation": 12}},
        {"ph": "X", "cat": "kernel", "name": "k3", "pid": 0, "tid": 3, "ts": 5080.0, "dur": 15.0, "args": {"correlation": 12, "stream": 3}},
        # Sync starting exactly at 5500 (zero overlap with Gap 2 [5095, 5500]) must NOT blame Gap 2
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamSynchronize", "pid": 1, "tid": 1, "ts": 5500.0, "dur": 10.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 5495.0, "dur": 3.0, "args": {"correlation": 13}},
        {"ph": "X", "cat": "kernel", "name": "k4", "pid": 0, "tid": 3, "ts": 5500.0, "dur": 100.0, "args": {"correlation": 13, "stream": 3}},
    ]
    tl = analyze_timeline(tl_events)
    g_wait = next(g for g in tl.idle_gaps if abs(g.start_us - 3000.0) < 1.0)
    assert g_wait.label == "UNEXPLAINED_GPU_WAIT"
    assert g_wait.top_runtime == "cudaStreamWaitEvent"
    g_cpu = next(g for g in tl.idle_gaps if abs(g.start_us - 5095.0) < 1.0)
    assert g_cpu.drain_type != "sync_drain"
    assert g_cpu.sync_call_name is None

    # 3. distributed: CPU-idle straggler caught, high-overlap peer NOT falsely flagged, async leading call aligned
    preloaded = {}
    for r in range(4):
        evs = []
        t = 100_000.0
        if r == 0:
            # Extra leading collective from async profiler start (dur=9000us)
            evs.append({"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "pid": 0, "tid": 8, "ts": t - 10_000.0, "dur": 9_000.0})
        if r == 2:
            # CPU/DataLoader-stalled straggler: slightly less compute (19ms) + 12ms idle + tiny 2ms comm
            evs.append({"ph": "X", "cat": "kernel", "name": "gemm", "pid": 0, "tid": 7, "ts": t, "dur": 19_000.0})
            evs.append({"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "pid": 0, "tid": 8, "ts": t + 31_000.0, "dur": 2_000.0})
        elif r == 1:
            # Healthy peer with HIGH overlap: 20ms compute, 13ms total comm (8ms overlapped + 5ms exposed)
            evs.append({"ph": "X", "cat": "kernel", "name": "gemm", "pid": 0, "tid": 7, "ts": t, "dur": 20_000.0})
            evs.append({"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "pid": 0, "tid": 8, "ts": t + 12_000.0, "dur": 13_000.0})
        else:
            # Healthy peers (0, 3): 20ms compute + 13ms exposed comm
            evs.append({"ph": "X", "cat": "kernel", "name": "gemm", "pid": 0, "tid": 7, "ts": t, "dur": 20_000.0})
            evs.append({"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "pid": 0, "tid": 8, "ts": t + 20_000.0, "dur": 13_000.0})
        preloaded[r] = evs

    dist = analyze_distributed({r: f"r{r}.json" for r in range(4)}, preloaded_events=preloaded)
    assert dist.straggler_info.potential_straggler_ranks == [2]
    # Aligned collective skew should be 13000 - 2000 = 11000us (NOT inflated by rank 0's extra 9000us leading call!)
    assert abs(dist.straggler_info.max_comm_skew_us - 11_000.0) < 1e-3


def test_batch3_compute_path_checkpoint_and_dataloader_regressions() -> None:
    """Verify Batch 3 fixes: dense implicit_gemm, CUDA Graph replay, ext_id bwd, async ckpt, worker batch dedup."""
    from tracesieve.analyzers.checkpoint import extract_checkpoint_profile
    from tracesieve.analyzers.compute_path import extract_compute_path_profile
    from tracesieve.analyzers.dataloader import extract_dataloader_profile

    # 1. compute_path: dense implicit_gemm -> conv/cudnn (not spconv), skip comm/bn, skip graphlaunch, preserve ext_id bwd
    cp_events = [
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "pid": 1, "tid": 1, "ts": 0.0, "dur": 5000.0},
        # Dense cuDNN implicit_gemm conv kernel -> MUST be conv/cudnn, NOT spconv
        {"ph": "X", "cat": "kernel", "name": "sm80_xmma_fprop_implicit_gemm_indexed_tf32", "pid": 0, "tid": 7, "ts": 100.0, "dur": 300.0, "args": {"stream": 7}},
        # Non-conv cuDNN BatchNorm + NCCL comm -> must NOT pollute conv
        {"ph": "X", "cat": "kernel", "name": "cudnn_bn_fw_inf_1C11_kernel", "pid": 0, "tid": 7, "ts": 410.0, "dur": 200.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce_Sum_bf16", "pid": 0, "tid": 8, "ts": 410.0, "dur": 400.0, "args": {"stream": 8}},
        # CUDA Graph replay inside a conv2d python wrapper -> graphlaunch must NOT turn replayed gemm into conv
        {"ph": "X", "cat": "python_function", "name": "conv2d_graph_replay", "pid": 1, "tid": 1, "ts": 800.0, "dur": 100.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaGraphLaunch", "pid": 1, "tid": 1, "ts": 810.0, "dur": 20.0, "args": {"correlation": 50}},
        {"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm_kernel", "pid": 0, "tid": 7, "ts": 850.0, "dur": 500.0, "args": {"correlation": 50, "stream": 7}},
        # External-id fallback under AddmmBackward0 -> aten::mm must inherit backward direction
        {"ph": "X", "cat": "cpu_op", "name": "autograd::engine::evaluate_function: AddmmBackward0", "pid": 1, "tid": 2, "ts": 1500.0, "dur": 200.0},
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 2, "ts": 1510.0, "dur": 100.0, "args": {"External id": 77}},
        {"ph": "X", "cat": "kernel", "name": "ampere_sgemm_32x32_tn", "pid": 0, "tid": 7, "ts": 1600.0, "dur": 600.0, "args": {"External id": 77, "stream": 7}},
    ]
    prof = extract_compute_path_profile(cp_events)
    fams = {f.family: f for f in prof.families}
    assert "spconv" not in fams
    assert "conv" in fams and abs(fams["conv"].total_family_gpu_us - 300.0) < 1e-3
    assert "gemm" in fams
    assert fams["gemm"].backward is not None
    assert abs(fams["gemm"].backward.scalar_simt_total_us - 600.0) < 1e-3

    # 2. checkpoint: async background thread ignored; skewed overlapping spans on main_tid merged into 1 save
    ckpt_events = [
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "pid": 100, "tid": 100, "ts": 0.0, "dur": 500_000.0},
        # Async background thread tid=999 saving checkpoint -> must be ignored!
        {"ph": "X", "cat": "python_function", "name": "torch/serialization.py(618): save", "pid": 100, "tid": 999, "ts": 10_000.0, "dur": 200_000.0},
        # Main thread tid=100 has two slightly skewed overlapping save spans -> must merge to 1 save (dur=50_020)
        {"ph": "X", "cat": "python_function", "name": "checkpoint_hook.py(285): _save_checkpoint", "pid": 100, "tid": 100, "ts": 300_000.0, "dur": 50_000.0},
        {"ph": "X", "cat": "python_function", "name": "torch/serialization.py(618): save", "pid": 100, "tid": 100, "ts": 300_030.0, "dur": 49_990.0},
    ]
    ckpt = extract_checkpoint_profile(ckpt_events)
    assert ckpt.save_count == 1
    assert abs(ckpt.total_save_us - 50_020.0) < 1e-3

    # 3. dataloader: worker batched + unbatched + py_fn fetch dedups to 1 batch; main collate doesn't leak
    dl_events = [
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "pid": 10, "tid": 10, "ts": 0.0, "dur": 100_000.0},
        {"ph": "X", "cat": "python_function", "name": "default_collate", "pid": 10, "tid": 10, "ts": 5_000.0, "dur": 10_000.0},
        # Worker pid=20 emits batched + unbatched overlapping fetch + python_function worker_fetch
        {"ph": "X", "cat": "dataloader_timing", "name": "worker fetch/batch 1", "pid": 20, "tid": 20, "ts": 1_000.0, "dur": 40_000.0},
        {"ph": "X", "cat": "user_annotation", "name": "worker_fetch", "pid": 20, "tid": 20, "ts": 1_000.5, "dur": 39_999.0},
        {"ph": "X", "cat": "python_function", "name": "worker_fetch", "pid": 20, "tid": 20, "ts": 1_000.0, "dur": 40_000.0},
    ]
    dl_prof, _ = extract_dataloader_profile(dl_events)
    assert dl_prof.worker_batch_count == 1
    assert dl_prof.worker_pids == ["20"]
    assert dl_prof.collate_total_us == 0.0


def test_batch4_detector_thresholds_dedup_and_multistep_cp_regressions() -> None:
    """Verify Batch 4 fixes: severity share gating, geometric DL exclusion, Roofline/Comm dedup, multi-step CP."""
    from tracesieve.detectors.base import classify_severity, filter_non_sync_idle_gaps
    from tracesieve.detectors.dataloader import DataLoaderStarvationDetector
    from tracesieve.detectors.roofline_op import RooflineOpDetector
    from tracesieve.detectors.straggler_comm import StragglerCommDetector
    from tracesieve.schema import (
        ComputeDirectionProfile,
        ComputeFamilyProfile,
        ComputePathProfile,
        CriticalPathInfo,
        DataLoaderProfile,
        IdleGapRecord,
        KernelMatchStat,
        OpAggregateRecord,
        Severity,
        StepSummary,
        StragglerInfo,
        UnifiedTraceIR,
    )

    # 1. Long-window severity gating: 25ms on 10,000ms (0.25%) must NOT be P0
    assert classify_severity(25.0, 10_000.0) == Severity.P2
    assert classify_severity(25.0, 500.0) == Severity.P0

    # 2. Geometric DataLoader wait span exclusion (even when call_stack has no 'dataloader' substring)
    ir_dl = UnifiedTraceIR(
        source_paths=["t.json"],
        step_summary=StepSummary(total_time_us=100_000.0, true_idle_us=40_000.0),
        critical_path=CriticalPathInfo(succeeded=True, total_cp_duration_us=100_000.0),
        dataloader_profile=DataLoaderProfile(main_wait_us=30_000.0, main_gpu_idle_us=10_000.0, main_wait_spans=[(1000.0, 31_000.0)]),
        dataloader_wait_us=30_000.0,
        dataloader_cp_us=25_000.0,  # deliberately > main_gpu_idle_us
        idle_gaps=[
            IdleGapRecord(start_us=2000.0, end_us=12_000.0, dur_us=10_000.0, label="CPU_OP_DOMINATED", call_stack="queues.py(10): get -> threading.py(20): wait"),
        ],
    )
    matched_gaps, *_ = filter_non_sync_idle_gaps(ir_dl, {"CPU_OP_DOMINATED"})
    assert matched_gaps == []
    dl_findings = DataLoaderStarvationDetector().detect(ir_dl)
    assert len(dl_findings) == 1
    # Capped at 0.85 * 10ms = 8.5ms (NOT 0.85 * 25ms = 21.25ms)
    assert dl_findings[0].estimated_step_gain_ms <= 8.51

    # 3. RooflineOp: keeps TensorCore aten::mm when another site is scalar, skips c10d comm, neutral unknown, multi-step CP
    ir_roof = UnifiedTraceIR(
        source_paths=["t.json"],
        step_summary=StepSummary(total_time_us=500_000.0, compute_us=400_000.0),  # 5 steps x 100ms
        critical_path=CriticalPathInfo(succeeded=True, total_cp_duration_us=100_000.0),  # 1 step CP
        compute_path_profile=ComputePathProfile(
            total_scalar_simt_us=60_000.0,
            families=[
                ComputeFamilyProfile(
                    family="gemm",
                    backend="cublas",
                    total_scalar_simt_kernel_count=10,
                    total_scalar_simt_us=60_000.0,
                    total_family_gpu_us=200_000.0,
                    op_names=["aten::mm"],
                    forward=ComputeDirectionProfile(
                        direction="forward",
                        scalar_simt_kernel_count=10,
                        scalar_simt_total_us=60_000.0,
                        scalar_simt_kernels=[KernelMatchStat(kernel_name="sgemm_scalar", count=10, total_us=60_000.0, exec_path="scalar_simt")],
                    ),
                )
            ],
        ),
        op_aggregates=[
            # 100% TensorCore aten::mm (25ms on 1-step 100ms CP -> 25% of step, must NOT be suppressed or diluted to 5%!)
            OpAggregateRecord(
                op_name="aten::mm",
                call_site="transformer.py: mlp",
                call_count=50,
                total_gpu_us=125_000.0,
                cp_gpu_us=25_000.0,
                bound_type="compute",
                kernel_breakdown=[KernelMatchStat(kernel_name="ampere_bf16_gemm", count=50, total_us=125_000.0, exec_path="tensor_core")],
            ),
            # Collective op must be excluded from ROOFLINE_OP
            OpAggregateRecord(
                op_name="c10d::allreduce_",
                call_site="ddp.py: sync",
                call_count=10,
                total_gpu_us=150_000.0,
                cp_gpu_us=30_000.0,
                bound_type="unknown",
                kernel_breakdown=[KernelMatchStat(kernel_name="ncclDevKernel_AllReduce", count=10, total_us=150_000.0, exec_path="other")],
            ),
            # Unknown custom op -> neutral GPU recs (no FlashAttention / TensorCore advice)
            OpAggregateRecord(
                op_name="custom::scatter_nd",
                call_site="head.py: scatter",
                call_count=20,
                total_gpu_us=90_000.0,
                cp_gpu_us=18_000.0,
                bound_type="unknown",
                kernel_breakdown=[KernelMatchStat(kernel_name="scatter_nd_kernel", count=20, total_us=90_000.0, exec_path="other")],
            ),
        ],
    )
    roof_findings = RooflineOpDetector().detect(ir_roof)
    roof_ops = {f.evidence["op_name"]: f for f in roof_findings}
    assert "aten::mm" in roof_ops
    assert "c10d::allreduce_" not in roof_ops
    assert "custom::scatter_nd" in roof_ops
    assert "FlashAttention" not in " ".join(roof_ops["custom::scatter_nd"].recommendations)

    # 4. StragglerComm: sub-0.5ms floor + emits BOTH exposed comm AND skew when both apply
    ir_tiny_comm = UnifiedTraceIR(
        source_paths=["t.json"],
        step_summary=StepSummary(total_time_us=200.0, exposed_comm_us=50.0),
    )
    assert StragglerCommDetector().detect(ir_tiny_comm) == []

    ir_both_comm = UnifiedTraceIR(
        source_paths=["r0.json", "r1.json"],
        step_summary=StepSummary(total_time_us=100_000.0, exposed_comm_us=25_000.0),
        critical_path=CriticalPathInfo(succeeded=True, bound_breakdown_pct={"gpu_compute": 100.0}),
        straggler_info=StragglerInfo(analyzed=True, potential_straggler_ranks=[1], max_comm_skew_us=15_000.0),
    )
    comm_findings = StragglerCommDetector().detect(ir_both_comm)
    assert {f.id for f in comm_findings} == {"STRAGGLER_COMM_1", "STRAGGLER_COMM_SKEW"}
    f1 = next(f for f in comm_findings if f.id == "STRAGGLER_COMM_1")
    assert f1.critical_path_backed is False


def test_host_stall_attribution_sync_gate_and_coarse_launch_separation() -> None:
    """Brief syncs before long host stalls must not hijack gaps; dominant inner spans and coarse stalls surface cleanly."""
    from tracesieve.detectors.launch_overhead import LaunchOverheadDetector
    from tracesieve.detectors.sync_drain import SyncDrainDetector
    from tracesieve.reporting.i18n import localize_finding
    from tracesieve.schema import DataLoaderProfile, IdleGapRecord, StepSummary, UnifiedTraceIR

    # 1. Timeline: brief 10us cudaStreamSynchronize at gap start followed by 100ms inner GC/scipy stall
    #    plus a background thread `threading.py: wait` on another pid.
    events = [
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "pid": 100, "tid": 1, "ts": 0.0, "dur": 120_000.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 100, "tid": 1, "ts": 100.0, "dur": 10.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "k1", "pid": 0, "tid": 7, "ts": 120.0, "dur": 1_000.0, "args": {"correlation": 1, "stream": 7}},
        # Brief 10us sync right at end of k1 (1120)
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamSynchronize", "pid": 100, "tid": 1, "ts": 1_115.0, "dur": 10.0},
        # Dominant inner host stall inside [1120, 101120] (does NOT enclose gap start/end)
        {"ph": "X", "cat": "python_function", "name": "train.py(40): preprocess", "pid": 100, "tid": 1, "ts": 2_000.0, "dur": 95_000.0},
        {"ph": "X", "cat": "python_function", "name": "<built-in function collect>", "pid": 100, "tid": 1, "ts": 5_000.0, "dur": 85_000.0},
        # Tiny 5us cpu_op at edge of gap must not win over dominant host span
        {"ph": "X", "cat": "cpu_op", "name": "aten::to", "pid": 100, "tid": 1, "ts": 1_120.0, "dur": 5.0},
        # Background worker pid span must not override main_pid
        {"ph": "X", "cat": "python_function", "name": "threading.py(359): wait", "pid": 999, "tid": 2, "ts": 0.0, "dur": 120_000.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 100, "tid": 1, "ts": 101_100.0, "dur": 10.0, "args": {"correlation": 2}},
        {"ph": "X", "cat": "kernel", "name": "k2", "pid": 0, "tid": 7, "ts": 101_120.0, "dur": 1_000.0, "args": {"correlation": 2, "stream": 7}},
    ]
    tl = analyze_timeline(events)
    assert len(tl.idle_gaps) == 1
    g = tl.idle_gaps[0]
    assert g.drain_type == "starved"
    assert g.sync_call_name is None
    assert g.label == "CPU_OP_DOMINATED"
    assert "<built-in function collect>" in (g.call_stack or "")
    assert "threading.py" not in (g.call_stack or "")

    # 2. SyncDrainDetector must exclude gaps overlapping DataLoader wait spans
    ir_sync_dl = UnifiedTraceIR(
        source_paths=["dl_sync.json"],
        step_summary=StepSummary(total_time_us=200_000.0, true_idle_us=100_000.0),
        dataloader_profile=DataLoaderProfile(main_wait_spans=[(10_000.0, 110_000.0)]),
        idle_gaps=[
            IdleGapRecord(
                gap_id=0,
                start_us=10_000.0,
                end_us=110_000.0,
                dur_us=100_000.0,
                label="RUNTIME_DOMINATED",
                drain_type="sync_drain",
                sync_call_name="cudaDeviceSynchronize",
            )
        ],
    )
    assert SyncDrainDetector().detect(ir_sync_dl) == []

    # 3. LaunchOverheadDetector marks >=50ms coarse host stalls and warns against blind CUDA Graphs
    ir_coarse = UnifiedTraceIR(
        source_paths=["jit.json"],
        step_summary=StepSummary(total_time_us=200_000.0, true_idle_us=120_000.0),
        idle_gaps=[
            IdleGapRecord(
                gap_id=0,
                start_us=0.0,
                end_us=120_000.0,
                dur_us=120_000.0,
                label="CPU_OP_DOMINATED",
                drain_type="starved",
                covering_cpu_op="vllm::fp8_gemm_nt_op",
                call_stack="deep_gemm.py(197): fp8_gemm_nt",
            )
        ],
    )
    lo = LaunchOverheadDetector().detect(ir_coarse)
    assert len(lo) == 1
    assert lo[0].evidence["is_coarse_host_stall"] is True
    assert lo[0].anti_recommendations
    zh_title, _, _, _, zh_anti = localize_finding(lo[0], "zh")
    assert "主机 CPU 长时间阻塞" in zh_title
    assert zh_anti

    # 4. Trailing end-of-step Python GC inside the final ProfilerStep must be captured (not clipped)
    gc_tail_events = [
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "pid": 100, "tid": 1, "ts": 0.0, "dur": 100_000.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 100, "tid": 1, "ts": 100.0, "dur": 10.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm", "pid": 0, "tid": 7, "ts": 120.0, "dur": 20_000.0, "args": {"correlation": 1, "stream": 7}},
        {"ph": "X", "cat": "python_function", "name": "train.py(88): step_end", "pid": 100, "tid": 1, "ts": 22_000.0, "dur": 75_000.0},
        {"ph": "X", "cat": "python_function", "name": "<built-in function collect>", "pid": 100, "tid": 1, "ts": 23_000.0, "dur": 70_000.0},
    ]
    tl_gc = analyze_timeline(gc_tail_events)
    assert tl_gc.step_summary.total_time_us >= 95_000.0
    assert len(tl_gc.idle_gaps) == 1
    assert tl_gc.idle_gaps[0].dur_us >= 75_000.0
    assert "<built-in function collect>" in (tl_gc.idle_gaps[0].call_stack or "")

    # 5. Outer main()/train_loop() wrapper frame spanning past ProfilerStep must NOT create a phantom trailing gap
    outer_only_events = [
        {"ph": "X", "cat": "python_function", "name": "train.py(1): main", "pid": 100, "tid": 1, "ts": 0.0, "dur": 200_000.0},
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "pid": 100, "tid": 1, "ts": 10_000.0, "dur": 100_000.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 100, "tid": 1, "ts": 10_100.0, "dur": 10.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm", "pid": 0, "tid": 7, "ts": 10_120.0, "dur": 20_000.0, "args": {"correlation": 1, "stream": 7}},
    ]
    tl_outer = analyze_timeline(outer_only_events)
    assert abs(tl_outer.step_summary.total_time_us - 20_000.0) < 1.0
    assert tl_outer.idle_gaps == []


def test_op_tree_isolates_external_id_from_runtime_correlation_namespace() -> None:
    """Fallback External-id linking must not drop a kernel whose ext_id numerically matches another kernel's correlation."""
    events = [
        # Op 1 linked via runtime correlation=42
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": 100.0, "dur": 50.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 110.0, "dur": 10.0, "args": {"correlation": 42}},
        {"ph": "X", "cat": "kernel", "name": "gemm_k", "pid": 0, "tid": 7, "ts": 130.0, "dur": 200.0, "args": {"correlation": 42, "stream": 7}},
        # Op 2 linked ONLY via External id=42 (no runtime correlation!), colliding numerically with corr=42
        {"ph": "X", "cat": "cpu_op", "name": "aten::relu", "pid": 1, "tid": 1, "ts": 500.0, "dur": 30.0, "args": {"External id": 42}},
        {"ph": "X", "cat": "kernel", "name": "relu_k", "pid": 0, "tid": 7, "ts": 540.0, "dur": 80.0, "args": {"External id": 42, "stream": 7}},
    ]
    res = build_op_tree(events)
    by_op = {o.op_name: o for o in res.op_aggregates}
    assert "aten::mm" in by_op and by_op["aten::mm"].total_gpu_us == 200.0
    assert "aten::relu" in by_op and by_op["aten::relu"].total_gpu_us == 80.0
    # Op 2's gpu_event corr slot must be 0 (not ext_id=42) so CP alignment never confuses it with corr=42
    relu_evs = res.op_gpu_events[("aten::relu", "<top-level>")]
    assert relu_evs[0][2] == 0


def test_distributed_handles_malformed_floats_and_spaced_profiler_steps() -> None:
    """Raw non-primary rank dicts with NaN/bad ts/dur or spaced `ProfilerStep #N` must not crash or miscount steps."""
    preloaded = {
        0: [
            {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep #1", "ts": 0.0, "dur": 20_000.0},
            {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep #2", "ts": 20_000.0, "dur": 20_000.0},
            {"ph": "X", "cat": "kernel", "name": "gemm", "ts": 0.0, "dur": 10_000.0},
            {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "ts": 10_000.0, "dur": 10_000.0},
            {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "ts": 30_000.0, "dur": 10_000.0},
        ],
        1: [
            {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep #1", "ts": 0.0, "dur": 20_000.0},
            {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep #2", "ts": 20_000.0, "dur": 20_000.0},
            # Malformed events that previously crashed raw float() parsing
            {"ph": "X", "cat": "kernel", "name": "bad_str", "ts": "oops", "dur": 100.0},
            {"ph": "X", "cat": "kernel", "name": "bad_nan", "ts": 100.0, "dur": float("nan")},
            {"ph": "X", "cat": "kernel", "name": "bad_bool", "ts": True, "dur": 100.0},
            {"ph": "X", "cat": "kernel", "name": "gemm", "ts": 0.0, "dur": 18_000.0},
            {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "ts": 18_000.0, "dur": 2_000.0},
            {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "ts": 38_000.0, "dur": 2_000.0},
        ],
    }
    res = analyze_distributed({0: "r0.json", 1: "r1.json"}, preloaded_events=preloaded)
    assert res.straggler_info.analyzed is True
    # 2 steps each with 8ms skew -> per-step skew must normalize to 8ms (not 16ms)
    assert abs(res.straggler_info.max_comm_skew_us - 8_000.0) < 1.0


def test_critical_path_tracks_prequeued_cross_stream_launches_beyond_10ms() -> None:
    """A kernel queued >10ms before win_start must retain its launch correlation without pulling in prior-step kernels."""
    events = [
        # Prior step kernel that finished well before step 2 -> must NOT appear on step 2 CP
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 1_000.0, "dur": 10.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "prior_step_k", "pid": 0, "tid": 7, "ts": 1_050.0, "dur": 2_000.0, "args": {"correlation": 1, "stream": 7}},
        # Target step 2 spans [50_000, 70_000]
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#2", "pid": 1, "tid": 1, "ts": 50_000.0, "dur": 20_000.0},
        # Both stream-8 AllReduce (corr=10) and dependent stream-7 GEMM (corr=11) were pre-queued 25ms before win_start!
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 25_000.0, "dur": 10.0, "args": {"correlation": 10}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 25_020.0, "dur": 10.0, "args": {"correlation": 11}},
        # Stream-8 AllReduce executes [50_000, 60_000], then stream-7 GEMM runs [60_000, 70_000]
        {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "pid": 0, "tid": 8, "ts": 50_000.0, "dur": 10_000.0, "args": {"correlation": 10, "stream": 8}},
        {"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm", "pid": 0, "tid": 7, "ts": 60_000.0, "dur": 10_000.0, "args": {"correlation": 11, "stream": 7}},
    ]
    res = analyze_critical_path(events, rank=0)
    assert res.critical_path.succeeded is True
    assert 1 not in res.cp_correlations
    assert 10 in res.cp_correlations and 11 in res.cp_correlations
    assert res.critical_path.bound_breakdown_pct.get("gpu_communication", 0.0) >= 45.0
    assert res.critical_path.bound_breakdown_pct.get("gpu_compute", 0.0) >= 45.0


def test_engine_warns_when_requested_step_not_found(tmp_path) -> None:
    """Requesting a nonexistent `--step` must record a fallback warning matching `--rank` behavior."""
    import json
    from tracesieve import analyze_trace

    events = [
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "pid": 1, "tid": 1, "ts": 0.0, "dur": 10_000.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 100.0, "dur": 10.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "ampere_bf16_gemm", "pid": 0, "tid": 7, "ts": 120.0, "dur": 5_000.0, "args": {"correlation": 1, "stream": 7}},
    ]
    p = tmp_path / "step_fallback.json"
    p.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    rep = analyze_trace(p, step=99, enable_critical_path=True)
    assert rep.ir.step_summary.step_id == 1
    assert any("Requested step 99 not found" in w for w in rep.ir.warnings)

    # Exact step_id selection must not be shifted by an earlier unnumbered `ProfilerStep` annotation
    shifted_events = [
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep", "pid": 1, "tid": 1, "ts": 0.0, "dur": 5_000.0},
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "pid": 1, "tid": 1, "ts": 10_000.0, "dur": 10_000.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 10_100.0, "dur": 10.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "step1_k", "pid": 0, "tid": 7, "ts": 10_120.0, "dur": 5_000.0, "args": {"correlation": 1, "stream": 7}},
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#2", "pid": 1, "tid": 1, "ts": 30_000.0, "dur": 12_000.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 30_100.0, "dur": 10.0, "args": {"correlation": 2}},
        {"ph": "X", "cat": "kernel", "name": "step2_k", "pid": 0, "tid": 7, "ts": 30_120.0, "dur": 11_900.0, "args": {"correlation": 2, "stream": 7}},
    ]
    p2 = tmp_path / "step_shifted.json"
    p2.write_text(json.dumps({"traceEvents": shifted_events}), encoding="utf-8")
    rep2 = analyze_trace(p2, step=2, enable_critical_path=True)
    assert rep2.ir.critical_path.succeeded is True
    assert abs(rep2.ir.critical_path.total_cp_duration_us - 12_020.0) < 50.0
    assert rep2.ir.critical_path.step_instance_id == 2


def test_interval_overlap_us_binary_search_edges_and_speed() -> None:
    """`interval_overlap_us` must handle all boundary cases accurately in O(log N + k)."""
    from tracesieve.core.intervals import interval_overlap_us, overlaps_any_span

    spans = [(0.0, 10.0), (20.0, 30.0), (40.0, 50.0)]
    assert interval_overlap_us(-10.0, -5.0, spans) == 0.0
    assert interval_overlap_us(10.0, 20.0, spans) == 0.0
    assert interval_overlap_us(5.0, 8.0, spans) == 3.0
    assert interval_overlap_us(25.0, 45.0, spans) == 10.0
    assert interval_overlap_us(-5.0, 60.0, spans) == 30.0
    assert overlaps_any_span(22.0, 28.0, spans, is_merged=True) is True
    assert overlaps_any_span(12.0, 18.0, spans, is_merged=True) is False

    big = [(i * 10.0, i * 10.0 + 4.0) for i in range(20_000)]
    assert interval_overlap_us(199_991.0, 199_993.0, big) == 2.0


def test_timeline_isolates_ext_id_scans_concurrent_starts_and_unsorted_dl_intervals() -> None:
    """Timeline must not mix External id with correlation, must scan concurrent launches at gap end, and accept unsorted DL spans."""
    from tracesieve.analyzers.timeline import analyze_timeline

    # Case 1: GPU kernel lacks correlation and only has External id=1 which collides with an early runtime corr=1
    events_ext = [
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 100.0, "dur": 10.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "k1", "pid": 0, "tid": 7, "ts": 120.0, "dur": 200.0, "args": {"correlation": 1, "stream": 7}},
        # Gap [320, 2320] (2000us) followed by k2 with NO correlation, only External id=1
        {"ph": "X", "cat": "kernel", "name": "k2", "pid": 0, "tid": 7, "ts": 2320.0, "dur": 200.0, "args": {"External id": 1, "stream": 7}},
    ]
    tl1 = analyze_timeline(events_ext, dataloader_intervals=[(3000.0, 3500.0), (0.0, 50.0)])
    # Unsorted dataloader_intervals must still extend win_start to 0 and win_end to 3500
    assert abs(tl1.step_summary.total_time_us - 3500.0) < 1e-3
    mid_gap = next(g for g in tl1.idle_gaps if abs(g.start_us - 320.0) < 1.0)
    # Must NOT collide with early corr=1 and mislabel as UNEXPLAINED_GPU_WAIT
    assert mid_gap.label != "UNEXPLAINED_GPU_WAIT"
    assert mid_gap.submit_latency_us == 0.0

    # Case 2: Two concurrent GPU events start at exact gap end (2320): first has unlinked corr=999, second has queued corr=2
    events_conc = [
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 100.0, "dur": 10.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "k1", "pid": 0, "tid": 7, "ts": 120.0, "dur": 200.0, "args": {"correlation": 1, "stream": 7}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamWaitEvent", "pid": 1, "tid": 1, "ts": 200.0, "dur": 5.0, "args": {"correlation": 0}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 210.0, "dur": 10.0, "args": {"correlation": 2}},
        # Unlinked event at 2320 first, then queued k2 at 2320
        {"ph": "X", "cat": "gpu_memset", "name": "memset", "pid": 0, "tid": 8, "ts": 2320.0, "dur": 10.0, "args": {"correlation": 999, "stream": 8}},
        {"ph": "X", "cat": "kernel", "name": "k2", "pid": 0, "tid": 7, "ts": 2320.0, "dur": 200.0, "args": {"correlation": 2, "stream": 7}},
    ]
    tl2 = analyze_timeline(events_conc)
    gap2 = next(g for g in tl2.idle_gaps if abs(g.start_us - 320.0) < 1.0)
    assert gap2.label == "UNEXPLAINED_GPU_WAIT"
    assert gap2.top_runtime == "cudaStreamWaitEvent"
    assert gap2.submit_latency_us >= 2000.0
