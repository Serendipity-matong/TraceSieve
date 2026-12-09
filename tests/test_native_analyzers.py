"""Unit tests for TraceSieve's native, dependency-free Kineto trace analyzers."""

from __future__ import annotations

import time

from tracesieve.analyzers.op_tree import build_op_tree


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
