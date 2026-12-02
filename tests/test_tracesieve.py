"""Unit and integration tests for TraceSieve."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tracesieve import analyze_trace, compare_traces
from tracesieve.reporter import render_comparison_markdown, render_markdown_report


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
        n_pts = 17 + i * 13  # variable-length ragged shapes!
        op_ts = t
        op_dur = 60.0  # CPU dispatch overhead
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
        # Tiny 15 us GPU kernel followed by a 45 us GPU idle bubble!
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

    # 3. Implicit host-device sync drain (e.g., torch.nonzero / .item()) starting while GPU is still finishing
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

    # Parallelized padded batch loss: single batched launch instead of 24 ragged launches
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
    report = analyze_trace(base_file, use_hta=False)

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
        use_hta=False,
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

    # 40 fixed-shape tiny ops: 120 us CPU dispatch gap vs 12 us GPU kernel (~90% GPU idle!)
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

    report = analyze_trace(trace_file, use_hta=False)
    categories = {f.category for f in report.findings}
    assert "LAUNCH_OVERHEAD" in categories
    assert "RAGGED_LOOP" not in categories  # static shapes must NOT trigger ragged loop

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
        # Simulate CPython built-in wrapper with unique Tensor memory address per iteration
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

    report = analyze_trace(trace_file, use_hta=False)
    ragged = [f for f in report.findings if f.category == "RAGGED_LOOP"]
    assert len(ragged) == 1
    assert ragged[0].evidence["total_op_calls"] == 16
    assert "0x" not in ragged[0].evidence["call_site"]
    assert "<built-in" not in ragged[0].evidence["call_site"]
    assert "occ4d/refine.py(64): refine_patches" in ragged[0].evidence["call_site"]


def test_merged_main_and_worker_dataloader_trace(tmp_path: Path) -> None:
    """Merged main+5-worker trace reproducing exact production edge cases:
    - 6 explicit `main dataloader wait/batch N` (0.77ms) wrapped by 5 wider `enumerate(DataLoader)#...__next__`
      -> must count 6 batches / 0.77ms, NOT 11 batches / 3.42ms!
    - Main wait overlapped with GPU busy time must report ~0ms actual GPU idle overlap.
    - Worker `threading._bootstrap` covering the entire fetch must NOT outrank leaf `BufferedReader.read`.
    - Slowest batch 50 must surface chain `dataset/get_data_info -> read_json -> BufferedReader.read`.
    """
    events = []
    main_pid = 1000
    main_tid = 1000
    gpu_pid = 0
    stream = 7
    t0 = 10_000_000.0

    # Main process: 6 explicit waits totaling 0.77ms, with 5 outer wider `__next__` wrappers (total 2.65ms)
    main_waits = [
        (45, 120.0, True),
        (46, 130.0, True),
        (47, 110.0, True),
        (48, 140.0, True),
        (49, 130.0, True),
        (50, 140.0, False),
    ]  # sum of explicit waits = 770 us = 0.77 ms
    t = t0
    corr = 900
    for bid, dur, has_outer_next in main_waits:
        if has_outer_next:
            # Outer wider __next__ wrapper (530 us) wrapping the explicit 120-140 us wait
            events.append(
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": "enumerate(DataLoader)#_MultiProcessingDataLoaderIter.__next__",
                    "pid": main_pid,
                    "tid": main_tid,
                    "ts": t - 200.0,
                    "dur": 530.0,
                }
            )
        for cat in ("user_annotation", "dataloader_timing"):
            events.append(
                {
                    "ph": "X",
                    "cat": cat,
                    "name": f"main dataloader wait/batch {bid}",
                    "pid": main_pid,
                    "tid": main_tid,
                    "ts": t,
                    "dur": dur,
                }
            )
        # GPU compute step (200 ms) that starts BEFORE the next main wait to test GPU busy overlap
        events.append(
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "aten::mm",
                "pid": main_pid,
                "tid": main_tid,
                "ts": t + dur + 10.0,
                "dur": 50.0,
                "args": {"External id": corr, "Input Dims": [[4096, 1024], [1024, 1024]]},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "pid": main_pid,
                "tid": main_tid,
                "ts": t + dur + 20.0,
                "dur": 10.0,
                "args": {"correlation": corr, "External id": corr},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "ampere_bf16_gemm_kernel",
                "pid": gpu_pid,
                "tid": stream,
                "ts": t + dur + 35.0,
                # Overlaps the next batch's main wait so only batch 45 (120us) incurs real GPU idle
                "dur": 200_750.0,
                "args": {"correlation": corr, "External id": corr, "stream": stream},
            }
        )
        t += 200_600.0
        corr += 1

    # 5 Worker processes with threading._bootstrap wrapping entire fetch, and get_data_info -> read_json -> BufferedReader.read
    worker_specs = [
        (2001, 46, 3_180_000.0, 2_580_000.0, 45_000.0, 2_100_000.0),
        (2002, 47, 4_500_000.0, 3_920_000.0, 50_000.0, 3_300_000.0),
        (2003, 48, 5_600_000.0, 4_950_000.0, 55_000.0, 4_100_000.0),
        (2004, 49, 7_200_000.0, 6_550_000.0, 60_000.0, 5_500_000.0),
        (2005, 50, 10_740_000.0, 10_130_000.0, 80_000.0, 8_740_000.0),
    ]
    for wpid, bid, fetch_us, gdi_us, col_us, read_us in worker_specs:
        ws = t0 - fetch_us
        # Unrelated background logging thread on the SAME worker PID waiting on a queue `read`
        # (must NOT be misattributed as a dataset file-read hotspot!)
        log_tid = wpid + 9000
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "logging/handlers.py(1530): QueueListener._monitor",
                "pid": wpid,
                "tid": log_tid,
                "ts": ws,
                "dur": fetch_us,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "multiprocessing/connection.py(414): _recv_bytes",
                "pid": wpid,
                "tid": log_tid,
                "ts": ws + 100.0,
                "dur": fetch_us - 200.0,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "<built-in method read of posix module>",
                "pid": wpid,
                "tid": log_tid,
                "ts": ws + 200.0,
                "dur": fetch_us - 400.0,
            }
        )
        # Thread entrypoint boilerplate wrapping the entire fetch
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "threading.py(1030): _bootstrap",
                "pid": wpid,
                "tid": wpid,
                "ts": ws - 50_000.0,
                "dur": fetch_us + 100_000.0,
            }
        )
        for cat in ("user_annotation", "dataloader_timing"):
            events.append(
                {
                    "ph": "X",
                    "cat": cat,
                    "name": f"worker fetch/batch {bid}",
                    "pid": wpid,
                    "tid": wpid,
                    "ts": ws,
                    "dur": fetch_us,
                }
            )
        events.append(
            {
                "ph": "X",
                "cat": "dataloader_timing",
                "name": "dataset/get_data_info",
                "pid": wpid,
                "tid": wpid,
                "ts": ws + 10_000.0,
                "dur": gdi_us,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "occ4d/dataset.py(210): read_json",
                "pid": wpid,
                "tid": wpid,
                "ts": ws + 15_000.0,
                "dur": read_us + 200_000.0,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "<built-in method read of _io.BufferedReader object at 0x7f1234567890>",
                "pid": wpid,
                "tid": wpid,
                "ts": ws + 20_000.0,
                "dur": read_us,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "dataloader_timing",
                "name": "dataloader collate",
                "pid": wpid,
                "tid": wpid,
                "ts": ws + fetch_us - col_us - 5_000.0,
                "dur": col_us,
            }
        )

    trace_file = tmp_path / "merged_main_5workers.json"
    trace_file.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    report = analyze_trace(trace_file, use_hta=False)
    dl = report.ir.dataloader_profile

    # 1. Exactly 6 explicit waits totaling 0.77ms (outer __next__ must NOT double-count to 11!)
    #    And actual GPU idle overlap is only 0.12ms (batch 45), NOT 0.77ms, since batches 46-50
    #    occurred while the GPU kernel from the previous step was still running!
    assert dl.main_wait_count == 6
    assert dl.main_wait_batch_ids == [45, 46, 47, 48, 49, 50]
    assert abs(dl.main_wait_us - 770.0) < 1e-3
    assert dl.main_gpu_idle_us is not None
    assert abs(dl.main_gpu_idle_us - 120.0) < 1e-3

    # 2. Worker breakdown & self-time hotspot ranking (threading._bootstrap must NOT be #1!)
    assert len(dl.worker_pids) == 5
    assert dl.worker_batch_count == 5
    assert dl.slowest_batch is not None
    assert dl.slowest_batch.batch_id == 50
    assert abs(dl.slowest_batch.io_read_us - 8_740_000.0) < 1e-3
    assert dl.slowest_batch.top_inner_op is not None
    assert "BufferedReader" in dl.slowest_batch.top_inner_op
    assert "_bootstrap" not in dl.slowest_batch.top_inner_op
    assert dl.slowest_batch.hotspot_chain is not None
    assert "dataset/get_data_info" in dl.slowest_batch.hotspot_chain
    assert "read_json" in dl.slowest_batch.hotspot_chain
    assert "BufferedReader" in dl.slowest_batch.hotspot_chain
    assert dl.top_worker_inner_ops and "BufferedReader" in dl.top_worker_inner_ops[0]["name"]

    # 3. Findings: NO false DATALOADER_STARVATION; YES P0 DATALOADER_WORKER_BOTTLENECK
    categories = {f.category for f in report.findings}
    assert "DATALOADER_STARVATION" not in categories
    assert "DATALOADER_WORKER_BOTTLENECK" in categories
    wb = next(f for f in report.findings if f.category == "DATALOADER_WORKER_BOTTLENECK")
    assert wb.severity.value == "P0"
    assert "read_json" in wb.summary

    md = render_markdown_report(report)
    assert "DataLoader Main vs. Worker Breakdown" in md
    assert "Batch 50" in md
    assert "read_json" in md
    assert "QueueListener" not in md
    assert "posix" not in md


def test_worker_logging_thread_queue_read_not_misattributed(tmp_path: Path) -> None:
    """Logging/IPC queue `read()` on a worker thread must NOT be ranked as dataset file I/O."""
    t0 = 10_000_000.0
    events = [
        {
            "ph": "X",
            "cat": "dataloader_timing",
            "name": "main dataloader wait/batch 1",
            "pid": 1000,
            "tid": 1000,
            "ts": t0,
            "dur": 2_000.0,
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ampere_bf16_gemm_kernel",
            "pid": 0,
            "tid": 7,
            "ts": t0 + 2_100.0,
            "dur": 100_000.0,
            "args": {"correlation": 1, "stream": 7},
        },
        # Worker fetch on tid=2001 (5.47s), with get_data_info taking 4.5s and no Python file-read leaf
        {
            "ph": "X",
            "cat": "dataloader_timing",
            "name": "worker fetch/batch 1",
            "pid": 2001,
            "tid": 2001,
            "ts": t0 - 5_470_000.0,
            "dur": 5_470_000.0,
        },
        {
            "ph": "X",
            "cat": "dataloader_timing",
            "name": "dataset/get_data_info",
            "pid": 2001,
            "tid": 2001,
            "ts": t0 - 5_460_000.0,
            "dur": 4_500_000.0,
        },
        # Background logging thread on SAME worker PID (tid=2099) blocked on queue message read
        {
            "ph": "X",
            "cat": "python_function",
            "name": "logging/handlers.py(1530): QueueListener._monitor",
            "pid": 2001,
            "tid": 2099,
            "ts": t0 - 5_470_000.0,
            "dur": 5_470_000.0,
        },
        {
            "ph": "X",
            "cat": "python_function",
            "name": "queue.py(171): get",
            "pid": 2001,
            "tid": 2099,
            "ts": t0 - 5_469_000.0,
            "dur": 5_468_000.0,
        },
        {
            "ph": "X",
            "cat": "python_function",
            "name": "<built-in method read of _io.BufferedReader object at 0x7f0011223344>",
            "pid": 2001,
            "tid": 2099,
            "ts": t0 - 5_468_000.0,
            "dur": 5_466_000.0,
        },
    ]
    trace_file = tmp_path / "worker_logging_read.json"
    trace_file.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    report = analyze_trace(trace_file, use_hta=False)
    dl = report.ir.dataloader_profile
    assert dl.slowest_batch is not None
    assert dl.slowest_batch.io_read_us == 0.0
    assert dl.slowest_batch.top_inner_op is None
    assert dl.top_worker_inner_ops == []
    wb = next(f for f in report.findings if f.category == "DATALOADER_WORKER_BOTTLENECK")
    assert "BufferedReader" not in wb.root_cause
    assert "no direct file-read leaf frames were verified" in wb.root_cause


def test_detects_periodic_checkpoint_saves_separately(tmp_path: Path) -> None:
    """4 profiled steps saving a checkpoint every iter (0.89-0.97s, total 3.68s) must emit CHECKPOINT_OVERHEAD separately."""
    events = []
    main_pid = 1000
    main_tid = 1000
    gpu_pid = 0
    stream = 7
    t = 50_000_000.0
    corr = 100
    save_durs = [890_000.0, 920_000.0, 900_000.0, 970_000.0]  # total = 3.68s

    for idx, ckpt_dur in enumerate(save_durs, start=1):
        step_start = t
        # Step compute (1.5s GPU kernel)
        events.append(
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "aten::mm",
                "pid": main_pid,
                "tid": main_tid,
                "ts": t + 1_000.0,
                "dur": 200.0,
                "args": {"External id": corr, "Input Dims": [[2048, 2048], [2048, 2048]]},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "pid": main_pid,
                "tid": main_tid,
                "ts": t + 1_050.0,
                "dur": 30.0,
                "args": {"correlation": corr, "External id": corr},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "ampere_bf16_gemm_kernel",
                "pid": gpu_pid,
                "tid": stream,
                "ts": t + 1_100.0,
                "dur": 1_500_000.0,
                "args": {"correlation": corr, "External id": corr, "stream": stream},
            }
        )
        corr += 1

        # Nested checkpoint save frames (must dedup to 1 save per iter, NOT 3!)
        cs = t + 1_510_000.0
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "mmengine/hooks/checkpoint_hook.py(285): _save_checkpoint",
                "pid": main_pid,
                "tid": main_tid,
                "ts": cs,
                "dur": ckpt_dur,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "torch/serialization.py(618): save",
                "pid": main_pid,
                "tid": main_tid,
                "ts": cs + 5_000.0,
                "dur": ckpt_dur - 10_000.0,
            }
        )
        # D2H sync + memcpy + file write inside checkpoint save
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaStreamSynchronize",
                "pid": main_pid,
                "tid": main_tid,
                "ts": cs + 8_000.0,
                "dur": 40_000.0,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "gpu_memcpy",
                "name": "Memcpy DtoH (Device -> Pinned)",
                "pid": gpu_pid,
                "tid": stream,
                "ts": cs + 50_000.0,
                "dur": 120_000.0,
                "args": {"correlation": corr, "stream": stream},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "<built-in method write of _io.BufferedWriter object at 0x7f112233>",
                "pid": main_pid,
                "tid": main_tid,
                "ts": cs + 200_000.0,
                "dur": ckpt_dur - 250_000.0,
            }
        )
        corr += 1

        # Enclosing ProfilerStep
        step_end = cs + ckpt_dur + 5_000.0
        events.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": f"ProfilerStep#{idx}",
                "pid": main_pid,
                "tid": main_tid,
                "ts": step_start,
                "dur": step_end - step_start,
            }
        )
        # Also add an activation checkpointing frame (must NOT be miscounted as model checkpoint save!)
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "torch/utils/checkpoint.py(313): checkpoint",
                "pid": main_pid,
                "tid": main_tid,
                "ts": step_start + 500.0,
                "dur": 100_000.0,
            }
        )
        t = step_end + 10_000.0

    trace_file = tmp_path / "periodic_ckpt.json"
    trace_file.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    report = analyze_trace(trace_file, use_hta=False)
    ckpt = report.ir.checkpoint_profile
    assert ckpt.save_count == 4
    assert ckpt.profiled_step_count == 4
    assert ckpt.saves_per_step_ratio == 1.0
    assert abs(ckpt.total_save_us - 3_680_000.0) < 1e-3
    assert abs(ckpt.min_save_us - 890_000.0) < 1e-3
    assert abs(ckpt.max_save_us - 970_000.0) < 1e-3
    assert ckpt.total_d2h_us >= 400_000.0
    assert ckpt.total_io_write_us >= 2_500_000.0

    categories = {f.category for f in report.findings}
    assert "CHECKPOINT_OVERHEAD" in categories
    assert "SYNC_DRAIN" not in categories
    assert "DATALOADER_STARVATION" not in categories

    cf = next(f for f in report.findings if f.category == "CHECKPOINT_OVERHEAD")
    assert cf.severity.value == "P0"
    assert "3.68s" in cf.title
    assert "0.89s" in cf.title and "0.97s" in cf.title

    md = render_markdown_report(report)
    assert "### Checkpoint Save Overhead" in md
    assert "SPCONV_ALLOW_TF32" in md or "checkpoint" in md.lower()


def test_detects_generic_scalar_compute_path_across_backends(tmp_path: Path) -> None:
    """Generic SCALAR_COMPUTE_PATH must detect & merge fwd+bwd scalar/SIMT kernels across both spconv AND standard cuBLAS/cuDNN ops."""
    events = []
    main_pid = 1000
    main_tid = 1000
    gpu_pid = 0
    stream = 7
    t = 80_000_000.0
    corr = 5000

    # --- Family 1: spconv fwd (2.00s total, 1.50s SIMT) + bwd (4.43s total, 3.20s SIMT) ---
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

    # --- Family 2: standard PyTorch cuBLAS GEMM fwd + bwd hitting FP32 SGEMM ---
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

    report = analyze_trace(trace_file, use_hta=False)
    by_fam = {f.family: f for f in report.ir.compute_path_profile.families}
    assert "spconv" in by_fam and "gemm" in by_fam

    # Verify spconv family: fwd 2.00s total / 1.50s scalar_simt; bwd 4.43s total / 3.20s scalar_simt
    sp = by_fam["spconv"]
    assert sp.forward is not None and sp.backward is not None
    assert abs(sp.forward.op_total_gpu_us - 2_000_000.0) < 1e-3
    assert abs(sp.forward.scalar_simt_total_us - 1_500_000.0) < 1e-3
    assert sp.forward.scalar_simt_kernel_count == 20
    assert abs(sp.backward.op_total_gpu_us - 4_430_000.0) < 1e-3
    assert abs(sp.backward.scalar_simt_total_us - 3_200_000.0) < 1e-3
    assert sp.backward.scalar_simt_kernel_count == 40

    # Verify cuBLAS gemm family: fwd 0.40s + bwd 0.40s SGEMM merged under one `gemm` family!
    gm = by_fam["gemm"]
    assert gm.backend == "cublas"
    assert gm.forward is not None and gm.backward is not None
    assert abs(gm.forward.scalar_simt_total_us - 400_000.0) < 1e-3
    assert abs(gm.backward.scalar_simt_total_us - 400_000.0) < 1e-3

    # Findings: ONE merged P0 for spconv + ONE merged P0 for gemm; NO duplicate ROOFLINE_OP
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


def test_dataloader_partial_cp_window_guard() -> None:
    """Partial-window HTA CP must not drastically undercount full-window DataLoader starvation."""
    from tracesieve.detectors.dataloader import DataLoaderStarvationDetector
    from tracesieve.schema import CriticalPathInfo, StepSummary, UnifiedTraceIR

    ir = UnifiedTraceIR(
        source_paths=["dummy.json"],
        step_summary=StepSummary(total_time_us=1_000_000.0, true_idle_us=500_000.0),
        critical_path=CriticalPathInfo(succeeded=True),
        dataloader_wait_us=600_000.0,
        dataloader_cp_us=9_000.0,  # e.g., partial CP window only captured 9ms out of 500ms
        dataloader_call_count=5,
    )
    findings = DataLoaderStarvationDetector().detect(ir)
    assert len(findings) == 1
    # Should fall back to full measured 500ms starvation (~425ms gain), NOT 9ms (~7.6ms gain)
    assert findings[0].estimated_step_gain_ms >= 400.0


def test_roofline_op_skips_cuda_graph_launch_wrappers() -> None:
    """CUDA/HIP graph replay wrappers (cudaGraphLaunch) wrap whole graphs and must not emit ROOFLINE_OP."""
    from tracesieve.detectors.roofline_op import RooflineOpDetector
    from tracesieve.schema import OpAggregateRecord, StepSummary, UnifiedTraceIR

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
    assert len(findings) == 1
    assert findings[0].evidence["op_name"] == "aten::_softmax"


def test_single_rank_exposed_comm_reports_collective_kernel_breakdown(tmp_path: Path) -> None:
    """Single-rank traces with high exposed NCCL must report top collective kernel count/total/avg latency."""
    events = []
    t = 1_000_000.0
    corr = 1
    # 150 small 45us Ring AllReduce calls (6.75ms) interleaved with 100us compute kernels (15ms) => ~30% exposed comm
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

    report = analyze_trace(trace_file, use_hta=False)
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


def test_scalar_compute_path_title_includes_unattributed_total() -> None:
    """When unattributed-direction scalar kernels coexist with forward/backward, title must show total duration."""
    from tracesieve.detectors.compute_path import ScalarComputePathDetector
    from tracesieve.schema import (
        ComputeDirectionProfile,
        ComputeFamilyProfile,
        ComputePathProfile,
        KernelMatchStat,
        StepSummary,
        UnifiedTraceIR,
    )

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


def test_real_bundled_tracelens_and_hta_traces() -> None:
    project_root = Path(__file__).resolve().parent.parent.parent
    qwen_trace = (
        project_root
        / "TraceLens/tests/traces/h100/Qwen_Qwen1.5-0.5B-Chat__1016005.json.gz"
    )
    bert_trace = (
        project_root
        / "TraceLens/tests/traces/h100/gaunernst_bert-small-uncased__1016001.json.gz"
    )
    owlv2_trace = (
        project_root
        / "TraceLens/tests/traces/h100/google_owlv2-large-patch14-ensemble__1016001.json.gz"
    )
    hta_simple_add = project_root / "HolisticTraceAnalysis/tests/data/critical_path/simple_add"

    if qwen_trace.exists():
        rep = analyze_trace(qwen_trace, use_hta=True)
        assert rep.ir.step_summary.total_time_ms > 0
        assert len(rep.ir.op_aggregates) > 0

    if bert_trace.exists():
        rep_bert = analyze_trace(bert_trace, use_hta=True)
        assert "LAUNCH_OVERHEAD" in {f.category for f in rep_bert.findings}

    if owlv2_trace.exists():
        rep_owl = analyze_trace(owlv2_trace, use_hta=True)
        assert rep_owl.ir.critical_path.succeeded is True
        assert rep_owl.ir.critical_path.bound_breakdown_pct.get("data_loading", 0.0) > 50.0
        dl_finding = next(f for f in rep_owl.findings if f.category == "DATALOADER_STARVATION")
        assert dl_finding.severity.value == "P0"
        assert dl_finding.critical_path_backed is True
        assert dl_finding.estimated_step_gain_ms >= 400.0

    if hta_simple_add.exists():
        rep_cp = analyze_trace(
            hta_simple_add,
            annotation="[param|pytorch.model.alex_net|0|0|0|measure|forward]",
            use_hta=True,
        )
        assert rep_cp.ir.critical_path.succeeded is True
        assert len(rep_cp.ir.critical_path.bound_breakdown_pct) > 0
